package process

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"sync"
	"time"

	"github.com/mostlygeek/llama-swap/internal/swaputil"
)

// streamBufferWriter coalesces SSE writes for a fixed interval and merges
// compatible reasoning deltas when flushing. It wraps the other response
// writers so their status, metrics, and logging behavior still see every byte.
type streamBufferWriter struct {
	http.ResponseWriter
	interval time.Duration
	enabled  bool

	mu             sync.Mutex
	streaming      bool
	headerWritten  bool
	headersFlushed bool
	finished       bool
	buffer         []byte
	timer          *time.Timer
	err            error
}

func newStreamBufferWriter(w http.ResponseWriter, interval time.Duration) *streamBufferWriter {
	return &streamBufferWriter{
		ResponseWriter: w,
		interval:       interval,
		enabled:        interval > 0,
	}
}

func (w *streamBufferWriter) WriteHeader(statusCode int) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.finished {
		return
	}
	if statusCode >= http.StatusOK && !w.headerWritten {
		w.headerWritten = true
		w.streaming = w.enabled && isEventStream(w.Header())
	}
	w.ResponseWriter.WriteHeader(statusCode)
	if w.streaming {
		// Send headers immediately; only body bytes are buffered.
		w.flushHeadersLocked()
	}
}

func (w *streamBufferWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.finished {
		return 0, io.ErrClosedPipe
	}
	if w.err != nil {
		return 0, w.err
	}
	if !w.headerWritten {
		w.headerWritten = true
		w.streaming = w.enabled && isEventStream(w.Header())
		if w.streaming {
			w.flushHeadersLocked()
		}
	}
	if !w.streaming {
		return w.ResponseWriter.Write(p)
	}
	if len(p) == 0 {
		return 0, nil
	}

	w.buffer = append(w.buffer, p...)
	w.scheduleLocked()
	return len(p), nil
}

// Flush schedules a flush for buffered SSE data instead of forwarding the
// immediate flush requested by httputil.ReverseProxy. Non-SSE responses retain
// the original immediate behavior.
func (w *streamBufferWriter) Flush() {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.finished {
		return
	}
	if !w.streaming {
		w.flushUnderlyingLocked()
		return
	}
	w.flushHeadersLocked()
	if len(w.buffer) == 0 {
		return
	}
	w.scheduleLocked()
}

// Finish flushes the final SSE batch when the proxy finishes normally.
func (w *streamBufferWriter) Finish() {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.finished {
		return
	}
	w.finished = true
	w.stopTimerLocked()
	if !w.streaming || w.err != nil {
		return
	}
	w.flushLocked(true)
}

// Abort stops a pending flush and discards bytes that have not reached the
// client. It is used when the proxy panics or the request is cancelled.
func (w *streamBufferWriter) Abort() {
	w.mu.Lock()
	defer w.mu.Unlock()

	w.finished = true
	w.stopTimerLocked()
	w.buffer = nil
}

func (w *streamBufferWriter) scheduleLocked() {
	if w.timer != nil || len(w.buffer) == 0 || w.finished || w.err != nil {
		return
	}
	w.timer = time.AfterFunc(w.interval, w.flushPending)
}

func (w *streamBufferWriter) flushPending() {
	w.mu.Lock()
	defer w.mu.Unlock()

	w.timer = nil
	if w.finished || !w.streaming || len(w.buffer) == 0 || w.err != nil {
		return
	}
	w.flushLocked(false)
}

func (w *streamBufferWriter) flushLocked(final bool) {
	// Keep an incomplete trailing event buffered until more bytes arrive; the
	// final flush must emit it unchanged rather than dropping it.
	events, rest := splitSSEEvents(w.buffer)
	output := mergeReasoningEvents(events)
	if final && len(rest) > 0 {
		output = append(output, rest...)
		rest = nil
	}
	if len(output) > 0 {
		n, err := w.ResponseWriter.Write(output)
		if err != nil {
			w.err = err
			return
		}
		if n != len(output) {
			w.err = io.ErrShortWrite
			return
		}
	}
	w.buffer = append([]byte(nil), rest...)
	if len(output) > 0 || !w.headersFlushed {
		w.flushUnderlyingLocked()
		w.headersFlushed = true
	}
}

func (w *streamBufferWriter) flushHeadersLocked() {
	if w.headersFlushed {
		return
	}
	w.flushUnderlyingLocked()
	w.headersFlushed = true
}

func (w *streamBufferWriter) flushUnderlyingLocked() {
	if err := http.NewResponseController(w.ResponseWriter).Flush(); err != nil && !errors.Is(err, http.ErrNotSupported) {
		w.err = err
	}
}

func (w *streamBufferWriter) stopTimerLocked() {
	if w.timer != nil {
		w.timer.Stop()
		w.timer = nil
	}
}

func (w *streamBufferWriter) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	hijacker, ok := w.ResponseWriter.(http.Hijacker)
	if !ok {
		return nil, nil, fmt.Errorf("underlying ResponseWriter does not support hijacking")
	}
	conn, readWriter, err := hijacker.Hijack()
	if err == nil {
		w.finished = true
		w.stopTimerLocked()
		w.buffer = nil
	}
	return conn, readWriter, err
}

func (w *streamBufferWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func (w *streamBufferWriter) MarkStatus(code int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if marker, ok := w.ResponseWriter.(swaputil.StatusMarker); ok {
		marker.MarkStatus(code)
	}
}

func (w *streamBufferWriter) WroteHeader() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	if marker, ok := w.ResponseWriter.(swaputil.StatusMarker); ok {
		return marker.WroteHeader()
	}
	return w.headerWritten
}

func isEventStream(header http.Header) bool {
	mediaType, _, err := mime.ParseMediaType(header.Get("Content-Type"))
	return err == nil && mediaType == "text/event-stream"
}

var _ http.Flusher = (*streamBufferWriter)(nil)
var _ http.Hijacker = (*streamBufferWriter)(nil)
var _ swaputil.StatusMarker = (*streamBufferWriter)(nil)
