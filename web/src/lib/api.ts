import type { DiscoveredBundle, HubConfig, LogEntry, ManagedModel, SystemTelemetry } from '../types/helios';

async function jsonReq<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  const text = await res.text();
  let parsed: unknown = {};
  try {
    parsed = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
  }
  if (!res.ok) {
    const errObj = parsed as { error?: { message?: string } };
    throw new Error(errObj?.error?.message || `HTTP ${res.status}`);
  }
  return parsed as T;
}

export const heliosApi = {
  getSystem: () => jsonReq<SystemTelemetry>('/api/system'),
  getModels: () => jsonReq<{ models: ManagedModel[] }>('/api/models'),
  loadModel: (id: string, sync = false) =>
    jsonReq<{ ok: boolean; id: string; state: string }>(`/api/models/${encodeURIComponent(id)}/load`, {
      method: 'POST',
      body: JSON.stringify({ sync }),
    }),
  unloadModel: (id: string, force = false) =>
    jsonReq<{ ok: boolean; id: string }>(`/api/models/${encodeURIComponent(id)}/unload`, {
      method: 'POST',
      body: JSON.stringify({ force }),
    }),
  pinModel: (id: string, opts: { pinned?: boolean; ttl_seconds?: number }) =>
    jsonReq<{ ok: boolean; id: string }>(`/api/models/${encodeURIComponent(id)}/pin`, {
      method: 'POST',
      body: JSON.stringify(opts),
    }),
  unloadAll: (include_pinned = false) =>
    jsonReq<{ ok: boolean; unloaded: number }>('/api/models/unload-all', {
      method: 'POST',
      body: JSON.stringify({ include_pinned }),
    }),
  compactMemory: () =>
    jsonReq<{ ok: boolean }>('/api/system/compact', { method: 'POST', body: '{}' }),
  getLogs: (source = '', limit = 300) => {
    const q = new URLSearchParams();
    if (source && source !== 'all') q.set('source', source);
    q.set('limit', String(limit));
    return jsonReq<{ sources: string[]; entries: LogEntry[] }>(`/api/logs?${q.toString()}`);
  },
  getConfig: () =>
    jsonReq<{ hub_mode: boolean; config_path?: string; config: HubConfig }>('/api/config'),
  saveConfig: (config: HubConfig) =>
    jsonReq<{ ok: boolean; config: HubConfig }>('/api/config', {
      method: 'PUT',
      body: JSON.stringify({ config }),
    }),
  importLlamaSwap: (yaml: string, apply = false, merge = true) =>
    jsonReq<{ ok: boolean; imported_count: number; config: HubConfig }>('/api/config/import-llama-swap', {
      method: 'POST',
      body: JSON.stringify({ yaml, apply, merge }),
    }),
  scanModels: (dir?: string) => {
    const q = dir ? `?dir=${encodeURIComponent(dir)}` : '';
    return jsonReq<{ dir: string; discovered: DiscoveredBundle[] }>(`/api/files/scan${q}`);
  },
  getLoras: () => jsonReq<{ object: string; data: { id: string; scale?: number }[] }>('/v1/loras'),
  getVoices: () => jsonReq<{ voices?: string[]; data?: { id: string; name?: string }[] }>('/v1/audio/voices'),
  embeddings: (model: string, input: string[]) =>
    jsonReq<{ data: { index: number; embedding: number[] }[]; usage?: Record<string, number> }>('/v1/embeddings', {
      method: 'POST',
      body: JSON.stringify({ model, input }),
    }),
  rerank: (model: string, query: string, documents: string[]) =>
    jsonReq<{ results: { index: number; relevance_score: number; document?: { text: string } }[] }>('/v1/rerank', {
      method: 'POST',
      body: JSON.stringify({ model, query, documents }),
    }),
  systemOne: (payload: Record<string, unknown>) =>
    jsonReq<Record<string, unknown>>('/v1/systemone', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  generateImage: (payload: {
    model: string;
    prompt: string;
    size?: string;
    steps?: number;
    seed?: number;
    response_format?: string;
  }) =>
    jsonReq<{ data: { b64_json?: string; url?: string }[]; timings?: Record<string, number> }>(
      '/v1/images/generations',
      {
        method: 'POST',
        body: JSON.stringify({ response_format: 'b64_json', ...payload }),
      }
    ),
  textToSpeech: async (payload: { model: string; input: string; voice: string; response_format?: string }) => {
    const res = await fetch('/v1/audio/speech', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ response_format: 'wav', ...payload }),
    });
    if (!res.ok) throw new Error(await res.text());
    return await res.blob();
  },
  transcribeAudio: async (file: File | Blob, model = 'qwen3-asr-0.6b', language = '') => {
    const fd = new FormData();
    fd.append('file', file, file instanceof File ? file.name : 'recording.wav');
    fd.append('model', model);
    if (language) fd.append('language', language);
    const res = await fetch('/v1/audio/transcriptions', { method: 'POST', body: fd });
    const txt = await res.text();
    if (!res.ok) throw new Error(txt);
    return JSON.parse(txt) as { text: string; language?: string; duration?: number };
  },
  mirageInfer: (payload: Record<string, unknown>) =>
    jsonReq<Record<string, unknown>>('/v1/vision/infer', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
