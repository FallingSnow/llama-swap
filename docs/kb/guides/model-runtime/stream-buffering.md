---
title: Buffer upstream SSE responses
summary: Configure per-model buffering of upstream SSE responses without changing other streams.
category: guides
tags: [stream, sse, buffering, proxy, latency]
config_keys: [models.*.streamBufferMs]
updated: 2026-12-23
---

# Buffer upstream SSE responses

`models.*.streamBufferMs` coalesces writes from a local model's upstream SSE
response before flushing them to the client. It is disabled by default (`0`),
which preserves immediate delivery. A positive value sets the maximum buffering
interval in milliseconds; pending bytes are also flushed when the response ends.
When enabled, compatible `choices[].delta.reasoning_content` events in each
batch are merged into one reasoning delta. Other SSE events, including role,
usage, finish, and `[DONE]`, are preserved; incomplete events are held until
complete.

```yaml
models:
  local-chat:
    cmd: llama-server --port ${PORT} -m model.gguf
    streamBufferMs: 250
```

This setting applies only to upstream response SSE from local models. It does
not buffer peer proxies, loading-progress messages, log streams, websockets, or
non-SSE responses. Larger intervals reduce flush frequency but add delivery
latency, so use the smallest value that helps your client or network.
