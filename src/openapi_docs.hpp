#pragma once
// ============================================================================
// Helios OpenAPI 3.1 Specification (/openapi.json) & Interactive Docs (/docs)
// Self-contained zero-CDN specification and explorer HTML page.
// ============================================================================

#include <string>

namespace halo {

inline std::string build_openapi_31_json() {
    return R"JSON({
  "openapi": "3.1.0",
  "info": {
    "title": "Helios Inference Server & Hub API",
    "version": "2.1.0",
    "description": "Local-first OpenAI, Anthropic, Ollama, Realtime WebSocket, Batch, and Control-Plane inference server for AMD Strix Halo & Intel Arc/NPU."
  },
  "servers": [{ "url": "/" }],
  "components": {
    "securitySchemes": {
      "BearerAuth": { "type": "http", "scheme": "bearer" },
      "ApiKeyHeader": { "type": "apiKey", "in": "header", "name": "x-api-key" }
    }
  },
  "paths": {
    "/health": { "get": { "tags": ["System"], "summary": "Server, NPU & Mirage health check", "responses": { "200": { "description": "OK" } } } },
    "/metrics": { "get": { "tags": ["System"], "summary": "Prometheus metrics (TTFT/TPOT/E2E histograms, paged KV, grammar cache, NPU)", "responses": { "200": { "description": "Prometheus text exposition" } } } },
    "/v1/models": { "get": { "tags": ["OpenAI"], "summary": "List available models & virtual routes", "responses": { "200": { "description": "Model list" } } } },
    "/v1/models/{id}": { "get": { "tags": ["OpenAI"], "summary": "Retrieve model or route metadata", "responses": { "200": { "description": "Model object" } } } },
    "/v1/chat/completions": { "post": { "tags": ["OpenAI"], "summary": "Chat completions (streaming SSE, tool calling, JSON Schema, regex, vision, reasoning, priority, X-Helios-Cache)", "responses": { "200": { "description": "Chat completion or SSE stream" } } } },
    "/v1/completions": { "post": { "tags": ["OpenAI"], "summary": "Legacy text completions", "responses": { "200": { "description": "Completion" } } } },
    "/v1/responses": { "post": { "tags": ["OpenAI"], "summary": "Stateful Responses API (previous_response_id, background, SSE)", "responses": { "200": { "description": "Response object" } } } },
    "/v1/responses/{id}": { "get": { "tags": ["OpenAI"], "summary": "Retrieve stored response", "responses": { "200": { "description": "Response object" } } }, "delete": { "tags": ["OpenAI"], "summary": "Delete stored response", "responses": { "200": { "description": "Deleted" } } } },
    "/v1/responses/{id}/cancel": { "post": { "tags": ["OpenAI"], "summary": "Cancel background response", "responses": { "200": { "description": "Cancelled" } } } },
    "/v1/embeddings": { "post": { "tags": ["OpenAI"], "summary": "Text embeddings (NPU / GPU)", "responses": { "200": { "description": "Embedding vectors" } } } },
    "/v1/rerank": { "post": { "tags": ["OpenAI"], "summary": "Document reranking", "responses": { "200": { "description": "Ranked results" } } } },
    "/v1/tokenize": { "post": { "tags": ["OpenAI"], "summary": "Zero-VRAM GGUF tokenization", "responses": { "200": { "description": "Token IDs and count" } } } },
    "/v1/detokenize": { "post": { "tags": ["OpenAI"], "summary": "Zero-VRAM GGUF detokenization", "responses": { "200": { "description": "Decoded text" } } } },
    "/v1/images/generations": { "post": { "tags": ["Multimodal"], "summary": "Image generation (Flux2 / sd-server)", "responses": { "200": { "description": "Generated image(s)" } } } },
    "/v1/audio/transcriptions": { "post": { "tags": ["Multimodal"], "summary": "Speech-to-text transcription (ASR)", "responses": { "200": { "description": "Transcript" } } } },
    "/v1/audio/speech": { "post": { "tags": ["Multimodal"], "summary": "Text-to-speech synthesis (TTS)", "responses": { "200": { "description": "Audio WAV/PCM" } } } },
    "/v1/realtime": { "get": { "tags": ["Realtime"], "summary": "RFC 6455 WebSocket full-duplex voice (Server VAD + barge-in)", "responses": { "101": { "description": "Switching Protocols" } } } },
    "/v1/files": { "get": { "tags": ["Batch"], "summary": "List uploaded batch files", "responses": { "200": { "description": "File list" } } }, "post": { "tags": ["Batch"], "summary": "Upload JSONL file for batch inference", "responses": { "200": { "description": "Stored file" } } } },
    "/v1/files/{id}/content": { "get": { "tags": ["Batch"], "summary": "Download file or batch output JSONL", "responses": { "200": { "description": "NDJSON content" } } } },
    "/v1/batches": { "get": { "tags": ["Batch"], "summary": "List batch jobs", "responses": { "200": { "description": "Batch list" } } }, "post": { "tags": ["Batch"], "summary": "Create idle-priority background batch job", "responses": { "200": { "description": "Batch job" } } } },
    "/v1/batches/{id}/cancel": { "post": { "tags": ["Batch"], "summary": "Cancel an in-progress batch job", "responses": { "200": { "description": "Batch job" } } } },
    "/v1/messages": { "post": { "tags": ["Anthropic"], "summary": "Anthropic Messages API (Claude Code compatible, streaming SSE + tool_use)", "responses": { "200": { "description": "Message or SSE stream" } } } },
    "/v1/messages/count_tokens": { "post": { "tags": ["Anthropic"], "summary": "Anthropic token count estimation", "responses": { "200": { "description": "input_tokens" } } } },
    "/api/tags": { "get": { "tags": ["Ollama"], "summary": "Ollama-compatible model list", "responses": { "200": { "description": "Models" } } } },
    "/api/chat": { "post": { "tags": ["Ollama"], "summary": "Ollama-compatible chat endpoint", "responses": { "200": { "description": "Chat response" } } } },
    "/api/generate": { "post": { "tags": ["Ollama"], "summary": "Ollama-compatible generate endpoint", "responses": { "200": { "description": "Generate response" } } } },
    "/api/models/hf/search": { "get": { "tags": ["Admin"], "summary": "Search Hugging Face GGUF repos", "responses": { "200": { "description": "Search results" } } } },
    "/api/models/pull": { "post": { "tags": ["Admin"], "summary": "Start resumable GGUF pull from Hugging Face", "responses": { "200": { "description": "Pull job" } } } },
    "/api/alerts/config": { "get": { "tags": ["Admin"], "summary": "Get ntfy/webhook/OTLP alert configuration", "responses": { "200": { "description": "Config" } } }, "put": { "tags": ["Admin"], "summary": "Update alert configuration", "responses": { "200": { "description": "Updated config" } } } },
    "/api/traces": { "get": { "tags": ["Admin"], "summary": "Inspect recent W3C / OTLP request trace spans", "responses": { "200": { "description": "Spans" } } } },
    "/api/bench/runs": { "get": { "tags": ["Admin"], "summary": "List saved benchmark runs", "responses": { "200": { "description": "Runs" } } } },
    "/api/bench/run": { "post": { "tags": ["Admin"], "summary": "Launch throughput, JSON Schema & tool-call benchmark suite", "responses": { "200": { "description": "Started run" } } } },
    "/api/cache/entries": { "get": { "tags": ["Admin"], "summary": "Inspect exact deterministic response cache stats & entries", "responses": { "200": { "description": "Cache state" } } } },
    "/api/ops/backup": { "get": { "tags": ["Admin"], "summary": "Export Hub config, routes, alerts, cache & benchmark backup JSON", "responses": { "200": { "description": "Backup bundle" } } } },
    "/api/ops/restore": { "post": { "tags": ["Admin"], "summary": "Restore Hub config bundle", "responses": { "200": { "description": "Restore summary" } } } }
  }
})JSON";
}

inline std::string build_interactive_docs_html() {
    return R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Helios API Docs — OpenAPI 3.1</title>
<style>
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:#0d0e11; color:#e6e8ec; line-height:1.5; }
  header { padding:20px 28px; border-bottom:1px solid #24262d; display:flex; align-items:center; justify-content:space-between; background:#12141a; }
  h1 { margin:0; font-size:18px; letter-spacing:-0.01em; }
  .badge { font-size:11px; padding:3px 8px; border-radius:99px; background:#232836; color:#93c5fd; font-family:monospace; }
  main { max-width:1040px; margin:24px auto; padding:0 24px 48px; }
  .card { background:#151820; border:1px solid #242731; border-radius:10px; padding:16px 20px; margin-bottom:16px; }
  .ep { display:flex; gap:12px; align-items:baseline; padding:8px 0; border-bottom:1px solid #1f222b; font-size:13px; }
  .ep:last-child { border-bottom:none; }
  .m { font-family:monospace; font-weight:700; width:64px; flex-shrink:0; text-transform:uppercase; font-size:11px; padding:2px 6px; border-radius:4px; text-align:center; }
  .get { background:#103224; color:#34d399; }
  .post { background:#172554; color:#60a5fa; }
  .put { background:#3b270b; color:#fbbf24; }
  .delete { background:#3f1219; color:#f87171; }
  .p { font-family:monospace; color:#f3f4f6; min-width:240px; }
  .d { color:#9ca3af; }
  pre { background:#0b0c10; border:1px solid #22252f; border-radius:8px; padding:12px; overflow:auto; font-size:12px; color:#cbd5e1; }
  a { color:#60a5fa; text-decoration:none; }
  a:hover { text-decoration:underline; }
  h2 { font-size:14px; text-transform:uppercase; letter-spacing:0.06em; color:#9ca3af; margin:20px 0 10px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Helios Inference Server &amp; Hub API</h1>
    <div style="font-size:12px;color:#9ca3af">OpenAI · Anthropic · Ollama · Realtime WebSocket · Batch · Control Plane</div>
  </div>
  <div style="display:flex;gap:10px;align-items:center">
    <a class="badge" href="/openapi.json">openapi.json</a>
    <a class="badge" href="/">Control Plane UI →</a>
  </div>
</header>
<main>
  <h2>Quickstart Snippets</h2>
  <div class="card">
    <div style="font-size:12px;color:#9ca3af;margin-bottom:6px">Python (OpenAI SDK) · Claude Code (Anthropic) · curl</div>
    <pre id="snippets"></pre>
  </div>
  <h2>Endpoints (loaded live from /openapi.json)</h2>
  <div id="groups">Loading OpenAPI 3.1 schema…</div>
</main>
<script>
const origin = window.location.origin;
document.getElementById('snippets').textContent =
`# Python (OpenAI SDK)
from openai import OpenAI
client = OpenAI(base_url="${origin}/v1", api_key="YOUR_HELIOS_KEY")
resp = client.chat.completions.create(model="default", messages=[{"role":"user","content":"Hello Helios!"}])

# Claude Code (Anthropic Messages API)
ANTHROPIC_BASE_URL="${origin}" ANTHROPIC_API_KEY="YOUR_HELIOS_KEY" claude

# curl
curl ${origin}/v1/chat/completions -H "Authorization: Bearer YOUR_HELIOS_KEY" -H "Content-Type: application/json" \\
  -d '{"model":"default","messages":[{"role":"user","content":"Hi"}]}'`;

fetch('/openapi.json').then(r => r.json()).then(spec => {
  const byTag = {};
  for (const [path, ops] of Object.entries(spec.paths || {})) {
    for (const [method, info] of Object.entries(ops)) {
      const tag = (info.tags && info.tags[0]) || 'General';
      (byTag[tag] = byTag[tag] || []).push({ method, path, summary: info.summary || '' });
    }
  }
  const el = document.getElementById('groups');
  el.innerHTML = '';
  for (const [tag, list] of Object.entries(byTag)) {
    const h = document.createElement('h2'); h.textContent = tag; el.appendChild(h);
    const card = document.createElement('div'); card.className = 'card';
    for (const item of list) {
      const row = document.createElement('div'); row.className = 'ep';
      row.innerHTML = `<span class="m ${item.method}">${item.method}</span><span class="p">${item.path}</span><span class="d">${item.summary}</span>`;
      card.appendChild(row);
    }
    el.appendChild(card);
  }
}).catch(e => { document.getElementById('groups').textContent = 'Failed to load /openapi.json: ' + e; });
</script>
</body>
</html>)HTML";
}

} // namespace halo
