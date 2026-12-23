package process

import (
	"bytes"
	"encoding/json"
	"io"
	"reflect"
)

type sseEvent struct {
	raw      []byte
	data     [][]byte
	hasOther bool
}

type reasoningEvent struct {
	root       map[string]any
	delta      map[string]any
	rootBase   map[string]any
	choiceBase map[string]any
	reasoning  string
	hasRole    bool
	raw        []byte
	count      int
}

func splitSSEEvents(buf []byte) ([]sseEvent, []byte) {
	var events []sseEvent
	for len(buf) > 0 {
		raw, rest, ok := nextSSEEvent(buf)
		if !ok {
			return events, buf
		}
		events = append(events, parseSSEEvent(raw))
		buf = rest
	}
	return events, nil
}

func nextSSEEvent(buf []byte) (raw, rest []byte, ok bool) {
	for pos := 0; pos < len(buf); {
		end, next, complete := nextSSELine(buf, pos)
		if !complete {
			return nil, buf, false
		}
		if end == pos {
			return buf[:next], buf[next:], true
		}
		pos = next
	}
	return nil, buf, false
}

func nextSSELine(buf []byte, start int) (end, next int, complete bool) {
	for i := start; i < len(buf); i++ {
		switch buf[i] {
		case '\n':
			return i, i + 1, true
		case '\r':
			if i+1 == len(buf) {
				return 0, 0, false
			}
			if buf[i+1] == '\n' {
				return i, i + 2, true
			}
			return i, i + 1, true
		}
	}
	return 0, 0, false
}

func parseSSEEvent(raw []byte) sseEvent {
	event := sseEvent{raw: raw}
	for pos := 0; pos < len(raw); {
		end, next, complete := nextSSELine(raw, pos)
		if !complete || end == pos {
			break
		}
		line := raw[pos:end]
		if bytes.HasPrefix(line, []byte("data:")) {
			value := line[len("data:"):]
			if len(value) > 0 && value[0] == ' ' {
				value = value[1:]
			}
			event.data = append(event.data, value)
		} else {
			event.hasOther = true
		}
		pos = next
	}
	return event
}

func parseReasoningEvent(event sseEvent) (*reasoningEvent, bool) {
	if event.hasOther || len(event.data) == 0 {
		return nil, false
	}

	decoder := json.NewDecoder(bytes.NewReader(bytes.Join(event.data, []byte("\n"))))
	decoder.UseNumber()
	var root map[string]any
	if err := decoder.Decode(&root); err != nil || root == nil {
		return nil, false
	}
	var extra any
	if err := decoder.Decode(&extra); err != io.EOF {
		return nil, false
	}

	choices, ok := root["choices"].([]any)
	if !ok || len(choices) != 1 {
		return nil, false
	}
	choice, ok := choices[0].(map[string]any)
	if !ok {
		return nil, false
	}
	if finish, exists := choice["finish_reason"]; exists && finish != nil {
		return nil, false
	}
	for key := range choice {
		switch key {
		case "index", "delta", "finish_reason":
		default:
			return nil, false
		}
	}
	if _, exists := root["usage"]; exists {
		return nil, false
	}

	delta, ok := choice["delta"].(map[string]any)
	if !ok {
		return nil, false
	}
	reasoning, ok := delta["reasoning_content"].(string)
	if !ok {
		return nil, false
	}
	hasRole := false
	for key, value := range delta {
		switch key {
		case "reasoning_content":
		case "role":
			if _, ok := value.(string); !ok {
				return nil, false
			}
			hasRole = true
		default:
			return nil, false
		}
	}

	return &reasoningEvent{
		root:       root,
		delta:      delta,
		rootBase:   withoutKeys(root, "choices"),
		choiceBase: withoutKeys(choice, "delta", "finish_reason"),
		reasoning:  reasoning,
		hasRole:    hasRole,
		raw:        event.raw,
		count:      1,
	}, true
}

func withoutKeys(values map[string]any, keys ...string) map[string]any {
	out := make(map[string]any, len(values))
	for key, value := range values {
		omit := false
		for _, keyToOmit := range keys {
			if key == keyToOmit {
				omit = true
				break
			}
		}
		if !omit {
			out[key] = value
		}
	}
	return out
}

// compatible keeps metadata identical and leaves a role-bearing next event
// separate so merging never discards role information.
func (e *reasoningEvent) compatible(next *reasoningEvent) bool {
	if next.hasRole {
		return false
	}
	return reflect.DeepEqual(e.rootBase, next.rootBase) &&
		reflect.DeepEqual(e.choiceBase, next.choiceBase)
}

func (e *reasoningEvent) append(next *reasoningEvent) {
	e.reasoning += next.reasoning
	e.delta["reasoning_content"] = e.reasoning
	e.count++
}

func (e *reasoningEvent) marshal() ([]byte, error) {
	payload, err := json.Marshal(e.root)
	if err != nil {
		return nil, err
	}
	ending := []byte("\n\n")
	if bytes.Contains(e.raw, []byte("\r\n")) {
		ending = []byte("\r\n\r\n")
	} else if bytes.Contains(e.raw, []byte("\r")) {
		ending = []byte("\r\r")
	}
	out := make([]byte, 0, len("data: ")+len(payload)+len(ending))
	out = append(out, "data: "...)
	out = append(out, payload...)
	out = append(out, ending...)
	return out, nil
}

func mergeReasoningEvents(events []sseEvent) []byte {
	var out bytes.Buffer
	for i := 0; i < len(events); {
		current, ok := parseReasoningEvent(events[i])
		if !ok {
			_, _ = out.Write(events[i].raw)
			i++
			continue
		}

		j := i + 1
		for j < len(events) {
			next, ok := parseReasoningEvent(events[j])
			if !ok || !current.compatible(next) {
				break
			}
			current.append(next)
			j++
		}

		if current.count == 1 {
			_, _ = out.Write(events[i].raw)
		} else if merged, err := current.marshal(); err == nil {
			_, _ = out.Write(merged)
		} else {
			for k := i; k < j; k++ {
				_, _ = out.Write(events[k].raw)
			}
		}
		i = j
	}
	return out.Bytes()
}
