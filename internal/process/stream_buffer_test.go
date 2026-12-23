package process

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/swaputil"
)

type streamRecordWriter struct {
	header http.Header

	mu      sync.Mutex
	status  int
	writes  []string
	flushes int
	changed chan struct{}
}

func newStreamRecordWriter() *streamRecordWriter {
	return &streamRecordWriter{
		header:  make(http.Header),
		changed: make(chan struct{}, 1),
	}
}

func (w *streamRecordWriter) Header() http.Header { return w.header }

func (w *streamRecordWriter) WriteHeader(statusCode int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.status == 0 {
		w.status = statusCode
	}
}

func (w *streamRecordWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.status == 0 {
		w.status = http.StatusOK
	}
	w.writes = append(w.writes, string(p))
	w.notifyLocked()
	return len(p), nil
}

func (w *streamRecordWriter) Flush() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.status == 0 {
		w.status = http.StatusOK
	}
	w.flushes++
	w.notifyLocked()
}

func (w *streamRecordWriter) notifyLocked() {
	select {
	case w.changed <- struct{}{}:
	default:
	}
}

func (w *streamRecordWriter) snapshot() (writes []string, flushes int, status int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]string(nil), w.writes...), w.flushes, w.status
}

func (w *streamRecordWriter) waitForWrites(t *testing.T, count int) {
	t.Helper()
	timer := time.NewTimer(2 * time.Second)
	defer timer.Stop()
	for {
		writes, _, _ := w.snapshot()
		if len(writes) >= count {
			return
		}
		select {
		case <-w.changed:
		case <-timer.C:
			t.Fatalf("timed out waiting for %d writes; got %d", count, len(writes))
		}
	}
}

func writeStreamTestData(t *testing.T, w http.ResponseWriter, value string) {
	t.Helper()
	if _, err := io.WriteString(w, value); err != nil {
		t.Fatalf("Write(%q): %v", value, err)
	}
}

func TestStreamBufferWriter_BatchesSSE(t *testing.T) {
	recorder := newStreamRecordWriter()
	recorder.header.Set("Content-Type", "text/event-stream; charset=utf-8")
	writer := newStreamBufferWriter(recorder, 200*time.Millisecond)
	t.Cleanup(writer.Abort)

	writer.WriteHeader(http.StatusOK)
	writeStreamTestData(t, writer, "data: one\n\n")
	writer.Flush()
	writeStreamTestData(t, writer, "data: two\n\n")
	writer.Flush()

	if writes, _, _ := recorder.snapshot(); len(writes) != 0 {
		t.Fatalf("SSE writes reached the client before the interval: %q", writes)
	}
	recorder.waitForWrites(t, 1)
	writes, _, _ := recorder.snapshot()
	if got, want := strings.Join(writes, ""), "data: one\n\ndata: two\n\n"; got != want {
		t.Fatalf("buffered body = %q, want %q", got, want)
	}
	if len(writes) != 1 {
		t.Fatalf("writes = %d, want one coalesced write", len(writes))
	}
	writer.Finish()
}

func TestStreamBufferWriter_FinishFlushesPending(t *testing.T) {
	recorder := newStreamRecordWriter()
	recorder.header.Set("Content-Type", "text/event-stream")
	writer := newStreamBufferWriter(recorder, time.Hour)
	t.Cleanup(writer.Abort)

	writer.WriteHeader(http.StatusOK)
	writeStreamTestData(t, writer, "data: one\n\n")
	writeStreamTestData(t, writer, "data: two\n\n")
	writer.Flush()
	if writes, _, _ := recorder.snapshot(); len(writes) != 0 {
		t.Fatalf("writes reached the client before Finish: %q", writes)
	}

	writer.Finish()
	writes, flushes, _ := recorder.snapshot()
	if got, want := strings.Join(writes, ""), "data: one\n\ndata: two\n\n"; got != want {
		t.Fatalf("final body = %q, want %q", got, want)
	}
	if len(writes) != 1 || flushes != 2 {
		t.Fatalf("final writes/flushes = %d/%d, want one body write and two flushes (headers and body)", len(writes), flushes)
	}

	writer.Finish()
	if _, err := writer.Write([]byte("late")); !errors.Is(err, io.ErrClosedPipe) {
		t.Fatalf("Write after Finish error = %v, want io.ErrClosedPipe", err)
	}
}

func TestStreamBufferWriter_DisabledAndNonSSEPassThrough(t *testing.T) {
	tests := []struct {
		name        string
		contentType string
		interval    time.Duration
	}{
		{name: "disabled SSE", contentType: "text/event-stream", interval: 0},
		{name: "non-SSE", contentType: "application/json", interval: time.Hour},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			recorder := newStreamRecordWriter()
			recorder.header.Set("Content-Type", tt.contentType)
			writer := newStreamBufferWriter(recorder, tt.interval)
			t.Cleanup(writer.Abort)

			writer.WriteHeader(http.StatusOK)
			writeStreamTestData(t, writer, "payload")
			writer.Flush()
			writes, flushes, _ := recorder.snapshot()
			if got, want := strings.Join(writes, ""), "payload"; got != want {
				t.Fatalf("body = %q, want %q", got, want)
			}
			if len(writes) != 1 || flushes != 1 {
				t.Fatalf("writes/flushes = %d/%d, want immediate 1/1", len(writes), flushes)
			}
			writer.Finish()
		})
	}
}

func TestStreamBufferWriter_ForwardsStatusMarker(t *testing.T) {
	recorder := newMarkerRecorder()
	writer := newStreamBufferWriter(recorder, time.Hour)
	t.Cleanup(writer.Abort)

	writer.WriteHeader(http.StatusOK)
	if !swaputil.ResponseStarted(writer) {
		t.Error("ResponseStarted = false after the wrapped writer received a status")
	}
	writer.MarkStatus(swaputil.StatusClientClosedRequest)
	if recorder.marked != swaputil.StatusClientClosedRequest {
		t.Errorf("marked status = %d, want %d", recorder.marked, swaputil.StatusClientClosedRequest)
	}
}

func TestStreamBufferWriter_AbortDiscardsPending(t *testing.T) {
	recorder := newStreamRecordWriter()
	recorder.header.Set("Content-Type", "text/event-stream")
	writer := newStreamBufferWriter(recorder, time.Hour)

	writer.WriteHeader(http.StatusOK)
	writeStreamTestData(t, writer, "data: pending\n\n")
	writer.Abort()
	writer.Finish()

	if writes, _, _ := recorder.snapshot(); len(writes) != 0 {
		t.Fatalf("aborted writes reached the client: %q", writes)
	}
}

func TestProcessCommand_StreamBuffer(t *testing.T) {
	skipIfNoSimpleResponder(t)

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"object":"list","data":[]}`)
		default:
			w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			_, _ = io.WriteString(w, "data: one\n\n")
			flusher.Flush()
			_, _ = io.WriteString(w, "data: two\n\n")
			flusher.Flush()
		}
	}))
	defer upstream.Close()

	cmd, _ := simpleResponderCmd(t, "-silent")
	p := newProcessCommand(t, config.ModelConfig{
		Cmd:                cmd,
		Proxy:              upstream.URL,
		CheckEndpoint:      "/health",
		HealthCheckTimeout: 10,
		StreamBufferMs:     60000,
	})
	runErr := runAsync(t, p)
	defer func() {
		if err := p.Stop(testStopTimeout); err != nil {
			t.Errorf("Stop: %v", err)
		}
		select {
		case err := <-runErr:
			if err != nil {
				t.Errorf("Run: %v", err)
			}
		case <-time.After(testReturnTimeout):
			t.Error("Run did not return after Stop")
		}
	}()

	recorder := newStreamRecordWriter()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`))
	p.ServeHTTP(recorder, req)

	writes, _, status := recorder.snapshot()
	if status != http.StatusOK {
		t.Fatalf("status = %d, want 200", status)
	}
	if got, want := strings.Join(writes, ""), "data: one\n\ndata: two\n\n"; got != want {
		t.Fatalf("body = %q, want %q", got, want)
	}
	if len(writes) != 1 {
		t.Fatalf("proxied writes = %d, want one final buffered write: %q", len(writes), writes)
	}
}
