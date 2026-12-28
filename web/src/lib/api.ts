import type {
  ApiTokenRecord,
  AuditLogEntryDetail,
  AuditLogsResponse,
  AuthStatus,
  DiscoveredBundle,
  HubConfig,
  LogEntry,
  ManagedModel,
  ModelRoute,
  NodeProbeResult,
  ReviewStatus,
  RoutesSnapshot,
  SystemTelemetry,
  UserQuota,
  UserRecord,
} from '../types/helios';

const SESSION_KEY = 'helios_session_token';
const ACTIVE_API_KEY = 'helios_active_api_token';

export function getStoredSessionToken(): string {
  try {
    return localStorage.getItem(SESSION_KEY) || '';
  } catch {
    return '';
  }
}

export function setStoredSessionToken(tok: string): void {
  try {
    if (tok) localStorage.setItem(SESSION_KEY, tok);
    else localStorage.removeItem(SESSION_KEY);
  } catch {
    // ignore storage errors
  }
}

export function getActiveApiToken(): string {
  try {
    return localStorage.getItem(ACTIVE_API_KEY) || '';
  } catch {
    return '';
  }
}

export function setActiveApiToken(tok: string): void {
  try {
    if (tok) localStorage.setItem(ACTIVE_API_KEY, tok);
    else localStorage.removeItem(ACTIVE_API_KEY);
  } catch {
    // ignore storage errors
  }
}

/**
 * Auth headers for /v1/* inference calls (prefers explicit user API token if
 * configured in Access settings, otherwise falls back to signed-in UI session).
 */
export function getInferenceAuthHeaders(): Record<string, string> {
  const apiTok = getActiveApiToken();
  if (apiTok) return { Authorization: `Bearer ${apiTok}` };
  const sess = getStoredSessionToken();
  if (sess) return { Authorization: `Bearer ${sess}` };
  return {};
}

function getAdminAuthHeaders(): Record<string, string> {
  const sess = getStoredSessionToken();
  if (sess) return { Authorization: `Bearer ${sess}` };
  return {};
}

async function jsonReq<T>(url: string, init?: RequestInit): Promise<T> {
  const isV1 = url.startsWith('/v1/');
  const authHeaders = isV1 ? getInferenceAuthHeaders() : getAdminAuthHeaders();
  const res = await fetch(url, {
    credentials: 'same-origin',
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...authHeaders,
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
  getRoutes: () => jsonReq<RoutesSnapshot>('/api/routes'),
  saveRoutes: (routes: ModelRoute[]) =>
    jsonReq<RoutesSnapshot>('/api/routes', {
      method: 'PUT',
      body: JSON.stringify({ routes }),
    }),
  probeRemoteNodes: (model_id?: string) =>
    jsonReq<{ ok: boolean; results: NodeProbeResult[]; snapshot: RoutesSnapshot }>('/api/routes/probe', {
      method: 'POST',
      body: JSON.stringify(model_id ? { model_id } : {}),
    }),
  // Hugging Face GGUF Puller
  searchHfModels: (q: string, limit = 15) =>
    jsonReq<{ ok: boolean; error?: string; results: { id: string; downloads: number; likes: number; last_modified: string }[] }>(
      `/api/models/hf/search?q=${encodeURIComponent(q)}&limit=${limit}`
    ),
  listHfFiles: (repo: string) =>
    jsonReq<{
      ok: boolean;
      error?: string;
      repo_id?: string;
      files: { path: string; size_bytes: number; size_gb: number; is_mmproj: boolean; url: string }[];
    }>(`/api/models/hf/files?repo=${encodeURIComponent(repo)}`),
  getPullJobs: () =>
    jsonReq<{
      disk: { dir: string; total_gb: number; free_gb: number; available_gb: number };
      jobs: {
        id: string;
        repo_id: string;
        filename: string;
        dest_path: string;
        status: string;
        error: string;
        bytes_downloaded: number;
        total_bytes: number;
        speed_mbps: number;
        pct: number;
        auto_register: boolean;
      }[];
    }>('/api/models/pulls'),
  startPull: (payload: {
    repo_id: string;
    filename: string;
    size_bytes?: number;
    auto_register?: boolean;
    hf_token?: string;
  }) =>
    jsonReq<{ ok: boolean; job_id: string }>('/api/models/pull', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  cancelPull: (jobId: string) =>
    jsonReq<{ ok: boolean }>(`/api/models/pulls/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
      body: '{}',
    }),
  // Alerting (ntfy / webhook) & W3C OTLP Tracing
  getAlertConfig: () =>
    jsonReq<{
      enabled: boolean;
      ntfy_url: string;
      webhook_url: string;
      otlp_endpoint: string;
      gpu_temp_threshold_c: number;
      ram_used_pct_threshold: number;
      alert_on_worker_crash: boolean;
      alert_on_npu_circuit: boolean;
      alert_on_failover: boolean;
      cooldown_seconds: number;
    }>('/api/alerts/config'),
  saveAlertConfig: (cfg: Record<string, unknown>) =>
    jsonReq<Record<string, unknown>>('/api/alerts/config', {
      method: 'PUT',
      body: JSON.stringify(cfg),
    }),
  getAlertHistory: (limit = 50) =>
    jsonReq<{
      alerts: {
        id: number;
        ts_ms: number;
        kind: string;
        severity: string;
        title: string;
        message: string;
        delivered: boolean;
        target: string;
        error: string;
      }[];
    }>(`/api/alerts/history?limit=${limit}`),
  sendTestAlert: () =>
    jsonReq<{ ok: boolean; target: string; error: string }>('/api/alerts/test', {
      method: 'POST',
      body: '{}',
    }),
  getTraces: (limit = 100) =>
    jsonReq<{
      otlp_endpoint: string;
      spans: {
        trace_id: string;
        span_id: string;
        parent_span_id: string;
        name: string;
        endpoint: string;
        model: string;
        user: string;
        remote_node: string;
        http_status: number;
        fallback_used: boolean;
        start_ms: number;
        duration_ms: number;
        ttft_ms: number;
        prompt_tokens: number;
        completion_tokens: number;
      }[];
    }>(`/api/traces?limit=${limit}`),
  // OpenAI /v1/files & /v1/batches
  uploadBatchFile: (filename: string, content: string) =>
    jsonReq<{ id: string; filename: string; bytes: number; purpose: string }>('/v1/files', {
      method: 'POST',
      body: JSON.stringify({ filename, purpose: 'batch', content }),
    }),
  getFileContent: async (fileId: string) => {
    const res = await fetch(`/v1/files/${encodeURIComponent(fileId)}/content`, {
      headers: getStoredSessionToken() ? { 'X-Helios-Session': getStoredSessionToken() } : {},
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.text();
  },
  listBatches: () =>
    jsonReq<{
      data: {
        id: string;
        endpoint: string;
        input_file_id: string;
        output_file_id: string | null;
        error_file_id: string | null;
        status: string;
        created_at: number;
        completed_at?: number;
        request_counts: { total: number; completed: number; failed: number };
      }[];
    }>('/v1/batches'),
  createBatch: (input_file_id: string, endpoint = '/v1/chat/completions') =>
    jsonReq<{ id: string; status: string }>('/v1/batches', {
      method: 'POST',
      body: JSON.stringify({ input_file_id, endpoint, completion_window: '24h' }),
    }),
  cancelBatch: (batchId: string) =>
    jsonReq<{ id: string; status: string }>(`/v1/batches/${encodeURIComponent(batchId)}/cancel`, {
      method: 'POST',
      body: '{}',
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
  getMetricsSummary: () =>
    jsonReq<{
      requests_total: number;
      requests_completed: number;
      requests_cancelled: number;
      ttft: { count: number; avg_ms: number; p50_ms: number; p95_ms: number; p99_ms: number };
      tpot: { count: number; avg_ms: number; p50_ms: number; p95_ms: number; p99_ms: number };
      e2e: { count: number; avg_ms: number; p50_ms: number; p95_ms: number; p99_ms: number };
      by_model: { model: string; requests: number; prompt_tokens: number; completion_tokens: number }[];
    }>('/api/metrics/summary'),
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
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', ...getInferenceAuthHeaders() },
      body: JSON.stringify({ response_format: 'wav', ...payload }),
    });
    if (!res.ok) throw new Error(await res.text());
    return await res.blob();
  },
  transcribeAudio: async (
    file: File | Blob,
    model = 'cohere-transcribe-2-nano',
    options?: { language?: string; diarize?: boolean; numSpeakers?: number }
  ) => {
    const fd = new FormData();
    fd.append('file', file, file instanceof File ? file.name : 'recording.wav');
    fd.append('model', model);
    if (options?.language) fd.append('language', options.language);
    if (options?.diarize) {
      fd.append('diarize', 'true');
      fd.append('response_format', 'diarized_json');
      if (options.numSpeakers && options.numSpeakers > 0) {
        fd.append('num_speakers', String(options.numSpeakers));
      }
    }
    const res = await fetch('/v1/audio/transcriptions', {
      method: 'POST',
      credentials: 'same-origin',
      headers: getInferenceAuthHeaders(),
      body: fd,
    });
    const txt = await res.text();
    if (!res.ok) throw new Error(txt);
    return JSON.parse(txt) as {
      text: string;
      model?: string;
      language?: string;
      duration?: number;
      diarized?: boolean;
      diarizer?: string;
      speakers?: string[];
      segments?: { id: number; speaker: string; start: number; end: number; text: string }[];
      timings?: { diarize_ms?: number; enc_ms?: number; prefill_ms?: number; decode_ms?: number };
    };
  },
  mirageInfer: (payload: Record<string, unknown>) =>
    jsonReq<Record<string, unknown>>('/v1/vision/infer', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // ---- Auth, Users, Per-User API Tokens & Prompt Audit Review ----
  getAuthStatus: () => jsonReq<AuthStatus>('/api/auth/status'),
  login: async (username: string, password: string) => {
    const res = await jsonReq<{ ok: boolean; token: string; status: AuthStatus }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    });
    if (res.token) setStoredSessionToken(res.token);
    return res;
  },
  logout: async () => {
    try {
      await jsonReq<{ ok: boolean }>('/api/auth/logout', { method: 'POST', body: '{}' });
    } finally {
      setStoredSessionToken('');
    }
  },
  updateAuthSettings: (payload: {
    require_api_auth?: boolean;
    require_ui_auth?: boolean;
    log_prompts?: boolean;
    log_max_entries?: number;
    log_max_body_chars?: number;
    log_max_file_mb?: number;
    log_max_backups?: number;
    log_retention_days?: number;
  }) =>
    jsonReq<{ ok: boolean; status: AuthStatus }>('/api/auth/settings', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  // ---- Self-service Account (Credentials & Personal API Tokens) ----
  getMe: () => jsonReq<{ user: UserRecord }>('/api/me'),
  updateMe: (payload: {
    username?: string;
    display_name?: string;
    notes?: string;
    current_password?: string;
    new_password?: string;
  }) =>
    jsonReq<{ ok: boolean; user: UserRecord; status: AuthStatus }>('/api/me', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  createMyToken: (payload: {
    name: string;
    expires_in_days?: number;
    rpm_limit?: number;
    tpm_limit?: number;
    allowed_models?: string[];
  }) =>
    jsonReq<{ ok: boolean; plaintext_token: string; token: ApiTokenRecord }>('/api/me/tokens', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  toggleMyToken: (tokenId: string, enabled?: boolean) =>
    jsonReq<{ ok: boolean; token: ApiTokenRecord }>(
      `/api/me/tokens/${encodeURIComponent(tokenId)}/toggle`,
      { method: 'POST', body: JSON.stringify(enabled === undefined ? {} : { enabled }) }
    ),
  deleteMyToken: (tokenId: string) =>
    jsonReq<{ ok: boolean }>(`/api/me/tokens/${encodeURIComponent(tokenId)}`, {
      method: 'DELETE',
    }),

  getUsers: () => jsonReq<{ users: UserRecord[] }>('/api/users'),
  createUser: (payload: {
    username: string;
    display_name?: string;
    role?: 'admin' | 'user';
    password?: string;
    notes?: string;
    allowed_models?: string[];
    quota?: Partial<UserQuota>;
  }) =>
    jsonReq<{ ok: boolean; user: UserRecord }>('/api/users', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateUser: (
    userId: string,
    payload: {
      username?: string;
      display_name?: string;
      role?: 'admin' | 'user';
      enabled?: boolean;
      password?: string;
      notes?: string;
      allowed_models?: string[];
      quota?: Partial<UserQuota>;
    }
  ) =>
    jsonReq<{ ok: boolean; user: UserRecord }>(`/api/users/${encodeURIComponent(userId)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  deleteUser: (userId: string) =>
    jsonReq<{ ok: boolean }>(`/api/users/${encodeURIComponent(userId)}`, { method: 'DELETE' }),
  resetUserUsage: (userId: string) =>
    jsonReq<{ ok: boolean }>(`/api/users/${encodeURIComponent(userId)}/reset-usage`, {
      method: 'POST',
      body: '{}',
    }),

  createUserToken: (
    userId: string,
    payload: {
      name: string;
      expires_in_days?: number;
      rpm_limit?: number;
      tpm_limit?: number;
      allowed_models?: string[];
    }
  ) =>
    jsonReq<{ ok: boolean; plaintext_token: string; token: ApiTokenRecord }>(
      `/api/users/${encodeURIComponent(userId)}/tokens`,
      { method: 'POST', body: JSON.stringify(payload) }
    ),
  toggleUserToken: (userId: string, tokenId: string, enabled?: boolean) =>
    jsonReq<{ ok: boolean; token: ApiTokenRecord }>(
      `/api/users/${encodeURIComponent(userId)}/tokens/${encodeURIComponent(tokenId)}/toggle`,
      { method: 'POST', body: JSON.stringify(enabled === undefined ? {} : { enabled }) }
    ),
  deleteUserToken: (userId: string, tokenId: string) =>
    jsonReq<{ ok: boolean }>(
      `/api/users/${encodeURIComponent(userId)}/tokens/${encodeURIComponent(tokenId)}`,
      { method: 'DELETE' }
    ),

  getAuditLogs: (params: {
    user_id?: string;
    token_id?: string;
    model?: string;
    review_status?: string;
    status?: string;
    q?: string;
    limit?: number;
    offset?: number;
  }) => {
    const q = new URLSearchParams();
    if (params.user_id) q.set('user_id', params.user_id);
    if (params.token_id) q.set('token_id', params.token_id);
    if (params.model) q.set('model', params.model);
    if (params.review_status && params.review_status !== 'all') q.set('review_status', params.review_status);
    if (params.status && params.status !== 'all') q.set('status', params.status);
    if (params.q) q.set('q', params.q);
    if (params.limit) q.set('limit', String(params.limit));
    if (params.offset) q.set('offset', String(params.offset));
    return jsonReq<AuditLogsResponse>(`/api/audit/logs?${q.toString()}`);
  },
  getAuditLogDetail: (id: number) => jsonReq<AuditLogEntryDetail>(`/api/audit/logs/${id}`),
  reviewAuditLog: (id: number, review_status: ReviewStatus, review_note: string) =>
    jsonReq<{ ok: boolean; entry: AuditLogEntryDetail }>(`/api/audit/logs/${id}/review`, {
      method: 'POST',
      body: JSON.stringify({ review_status, review_note }),
    }),
  deleteAuditLog: (id: number) => jsonReq<{ ok: boolean }>(`/api/audit/logs/${id}`, { method: 'DELETE' }),
  clearAuditLogs: () => jsonReq<{ ok: boolean; cleared: number }>('/api/audit/logs/clear', { method: 'POST', body: '{}' }),
  rotateAuditLogs: () =>
    jsonReq<{
      ok: boolean;
      rotated: boolean;
      storage: NonNullable<AuditLogsResponse['storage']>;
    }>('/api/audit/rotate', { method: 'POST', body: '{}' }),
  exportAuditLogs: async (
    format: 'json' | 'csv',
    params: { user_id?: string; model?: string; review_status?: string; status?: string; q?: string }
  ) => {
    const q = new URLSearchParams({ format });
    if (params.user_id) q.set('user_id', params.user_id);
    if (params.model) q.set('model', params.model);
    if (params.review_status && params.review_status !== 'all') q.set('review_status', params.review_status);
    if (params.status && params.status !== 'all') q.set('status', params.status);
    if (params.q) q.set('q', params.q);
    const res = await fetch(`/api/audit/logs/export?${q.toString()}`, {
      credentials: 'same-origin',
      headers: getAdminAuthHeaders(),
    });
    if (!res.ok) throw new Error(await res.text());
    return await res.blob();
  },

  // ---- Benchmark & Model Comparison Suite ----
  getBenchRuns: () =>
    jsonReq<{
      runs: {
        id: string;
        ts_ms: number;
        model: string;
        suite: string;
        status: string;
        error: string;
        ttft_ms: number;
        decode_tps: number;
        total_ms: number;
        prompt_tokens: number;
        completion_tokens: number;
        json_schema_pass: number;
        tool_call_pass: number;
        cases: {
          name: string;
          prompt_tokens: number;
          completion_tokens: number;
          ttft_ms: number;
          decode_tps: number;
          total_ms: number;
          passed: boolean;
          detail: string;
        }[];
      }[];
    }>('/api/bench/runs'),
  startBenchRun: (payload: { model: string; suite?: 'quick' | 'full' | 'quality'; max_tokens?: number }) =>
    jsonReq<{ id: string; status: string }>('/api/bench/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteBenchRun: (id: string) =>
    jsonReq<{ ok: boolean }>(`/api/bench/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  // ---- Exact Deterministic Response Cache & Inspector ----
  getCacheEntries: () =>
    jsonReq<{
      config: {
        enabled: boolean;
        cache_temp_zero_only: boolean;
        ttl_seconds: number;
        max_entries: number;
        max_body_kb: number;
      };
      stats: {
        entries: number;
        bytes: number;
        hits: number;
        misses: number;
        evictions: number;
        hit_rate: number;
      };
      entries: {
        key: string;
        model: string;
        endpoint: string;
        prompt_preview: string;
        bytes: number;
        hits: number;
        pinned: boolean;
        created_ms: number;
        last_hit_ms: number;
        expires_ms: number;
      }[];
    }>('/api/cache/entries'),
  updateCacheConfig: (payload: {
    enabled?: boolean;
    cache_temp_zero_only?: boolean;
    ttl_seconds?: number;
    max_entries?: number;
    max_body_kb?: number;
  }) =>
    jsonReq<{
      enabled: boolean;
      cache_temp_zero_only: boolean;
      ttl_seconds: number;
      max_entries: number;
      max_body_kb: number;
    }>('/api/cache/config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  pinCacheEntry: (key: string, pinned: boolean) =>
    jsonReq<{ ok: boolean; pinned: boolean }>(`/api/cache/entries/${encodeURIComponent(key)}/pin`, {
      method: 'POST',
      body: JSON.stringify({ pinned }),
    }),
  deleteCacheEntry: (key: string) =>
    jsonReq<{ ok: boolean }>(`/api/cache/entries/${encodeURIComponent(key)}`, { method: 'DELETE' }),
  clearCache: (include_pinned = false) =>
    jsonReq<{ ok: boolean; removed: number }>('/api/cache/clear', {
      method: 'POST',
      body: JSON.stringify({ include_pinned }),
    }),

  // ---- Ops Backup & Restore ----
  downloadBackup: async () => {
    const res = await fetch('/api/ops/backup', {
      credentials: 'same-origin',
      headers: getAdminAuthHeaders(),
    });
    if (!res.ok) throw new Error(await res.text());
    return await res.text();
  },
  restoreBackup: (backupJson: string) =>
    jsonReq<{
      ok: boolean;
      restored: { alerts: boolean; response_cache: boolean; benchmarks: boolean; hub_config: boolean };
      hub_error?: string;
    }>('/api/ops/restore', {
      method: 'POST',
      body: backupJson,
    }),
};
