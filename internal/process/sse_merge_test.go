package process

import (
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func reasoningSSE(t *testing.T, reasoning string) string {
	t.Helper()
	payload, err := json.Marshal(map[string]any{
		"object": "chat.completion.chunk",
		"choices": []any{map[string]any{
			"index": 0,
			"delta": map[string]any{"reasoning_content": reasoning},
		}},
	})
	if err != nil {
		t.Fatalf("marshal reasoning event: %v", err)
	}
	return "data: " + string(payload) + "\n\n"
}

func recordedStreamBody(w *streamRecordWriter) string {
	writes, _, _ := w.snapshot()
	return strings.Join(writes, "")
}

func TestMergeReasoningEvents_CombinesCompatibleDeltas(t *testing.T) {
	normal := "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer\"}}]}\n\n"
	done := "data: [DONE]\n\n"
	input := reasoningSSE(t, "think") + reasoningSSE(t, "ing") + reasoningSSE(t, " more") + normal + done
	events, rest := splitSSEEvents([]byte(input))
	if len(rest) != 0 {
		t.Fatalf("unexpected partial event: %q", rest)
	}

	got := string(mergeReasoningEvents(events))
	want := reasoningSSE(t, "thinking more") + normal + done
	if got != want {
		t.Fatalf("merged stream = %q, want %q", got, want)
	}
}

func TestMergeReasoningEvents_CRLF(t *testing.T) {
	first := strings.ReplaceAll(reasoningSSE(t, "a"), "\n", "\r\n")
	second := strings.ReplaceAll(reasoningSSE(t, "b"), "\n", "\r\n")
	events, rest := splitSSEEvents([]byte(first + second))
	if len(rest) != 0 {
		t.Fatalf("unexpected partial event: %q", rest)
	}

	got := string(mergeReasoningEvents(events))
	want := strings.ReplaceAll(reasoningSSE(t, "ab"), "\n", "\r\n")
	if got != want {
		t.Fatalf("CRLF merged stream = %q, want %q", got, want)
	}
}

func TestMergeReasoningEvents_PreservesIncompatibleEvents(t *testing.T) {
	first := reasoningSSE(t, "a")
	second := strings.Replace(reasoningSSE(t, "b"), `"object":"chat.completion.chunk"`, `"object":"other"`, 1)
	input := first + second
	events, rest := splitSSEEvents([]byte(input))
	if len(rest) != 0 {
		t.Fatalf("unexpected partial event: %q", rest)
	}

	if got := string(mergeReasoningEvents(events)); got != input {
		t.Fatalf("incompatible events changed = %q, want original %q", got, input)
	}
}

func TestStreamBufferWriter_MergesPartialReasoningEvents(t *testing.T) {
	recorder := newStreamRecordWriter()
	recorder.header.Set("Content-Type", "text/event-stream")
	writer := newStreamBufferWriter(recorder, time.Hour)
	t.Cleanup(writer.Abort)
	writer.WriteHeader(200)

	first := reasoningSSE(t, "think")
	second := reasoningSSE(t, "ing")
	cut := len(first) / 2
	writeStreamTestData(t, writer, first[:cut])
	writer.Flush()
	if got := recordedStreamBody(recorder); got != "" {
		t.Fatalf("partial event reached client: %q", got)
	}

	writeStreamTestData(t, writer, first[cut:]+second)
	writer.Finish()
	if got, want := recordedStreamBody(recorder), reasoningSSE(t, "thinking"); got != want {
		t.Fatalf("merged partial stream = %q, want %q", got, want)
	}
}

func TestStreamBufferWriter_FinalFlushPreservesPartialEvent(t *testing.T) {
	recorder := newStreamRecordWriter()
	recorder.header.Set("Content-Type", "text/event-stream")
	writer := newStreamBufferWriter(recorder, time.Hour)
	t.Cleanup(writer.Abort)
	writer.WriteHeader(200)

	partial := `data: {"choices":[`
	writeStreamTestData(t, writer, partial)
	writer.Finish()
	if got := recordedStreamBody(recorder); got != partial {
		t.Fatalf("final partial body = %q, want %q", got, partial)
	}
}

func TestStreamBufferWriter_DisabledDoesNotMergeReasoning(t *testing.T) {
	recorder := newStreamRecordWriter()
	recorder.header.Set("Content-Type", "text/event-stream")
	writer := newStreamBufferWriter(recorder, 0)
	t.Cleanup(writer.Abort)
	writer.WriteHeader(200)

	input := reasoningSSE(t, "a") + reasoningSSE(t, "b")
	writeStreamTestData(t, writer, input)
	writer.Flush()
	writer.Finish()
	if got := recordedStreamBody(recorder); got != input {
		t.Fatalf("disabled stream = %q, want original %q", got, input)
	}
}
