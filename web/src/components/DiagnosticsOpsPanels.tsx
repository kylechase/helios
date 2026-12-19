import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  Copy,
  Database,
  Download,
  ExternalLink,
  Gauge,
  Loader2,
  Pin,
  PinOff,
  Play,
  RefreshCw,
  Save,
  Trash2,
  Upload,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import type { ManagedModel } from '../types/helios';

interface DiagnosticsOpsPanelsProps {
  models: ManagedModel[];
  section?: 'all' | 'bench-cache' | 'api-backup';
}

type BenchRun = Awaited<ReturnType<typeof heliosApi.getBenchRuns>>['runs'][number];
type CacheState = Awaited<ReturnType<typeof heliosApi.getCacheEntries>>;

export const DiagnosticsOpsPanels: React.FC<DiagnosticsOpsPanelsProps> = ({ models, section = 'all' }) => {
  const benchModels = useMemo(
    () =>
      models.filter(
        (m) =>
          !m.capabilities.image_gen &&
          !m.capabilities.audio &&
          !m.capabilities.embed &&
          !m.id.includes('mirage') &&
          !m.id.includes('decider')
      ),
    [models]
  );

  // ---- Benchmark Suite State ----
  const [benchModel, setBenchModel] = useState('');
  const [benchSuite, setBenchSuite] = useState<'quick' | 'full' | 'quality'>('quick');
  const [benchRuns, setBenchRuns] = useState<BenchRun[]>([]);
  const [benchStarting, setBenchStarting] = useState(false);

  // ---- Response Cache State ----
  const [cacheState, setCacheState] = useState<CacheState | null>(null);
  const [cacheSaving, setCacheSaving] = useState(false);

  // ---- Ops Backup/Restore + Snippets ----
  const [opsMsg, setOpsMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [snippetTab, setSnippetTab] = useState<'python' | 'claude' | 'ollama' | 'curl'>('python');
  const [copiedSnippet, setCopiedSnippet] = useState(false);
  const restoreInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!benchModel && benchModels.length > 0) {
      const ready = benchModels.find((m) => m.state === 'ready');
      setBenchModel(ready?.id || benchModels[0].id);
    }
  }, [benchModel, benchModels]);

  const loadBench = async () => {
    try {
      const res = await heliosApi.getBenchRuns();
      setBenchRuns(res.runs || []);
    } catch {
      // ignore if unauthorized
    }
  };

  const loadCache = async () => {
    try {
      const res = await heliosApi.getCacheEntries();
      setCacheState(res);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    void loadBench();
    void loadCache();
  }, []);

  const hasRunningBench = benchRuns.some((r) => r.status === 'running');
  useEffect(() => {
    if (!hasRunningBench) return;
    const t = setInterval(() => void loadBench(), 2000);
    return () => clearInterval(t);
  }, [hasRunningBench]);

  const handleStartBench = async () => {
    if (!benchModel) return;
    setBenchStarting(true);
    setOpsMsg(null);
    try {
      await heliosApi.startBenchRun({ model: benchModel, suite: benchSuite, max_tokens: 96 });
      await loadBench();
    } catch (e: unknown) {
      setOpsMsg({ kind: 'err', text: `Benchmark failed: ${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setBenchStarting(false);
    }
  };

  const handleSaveCacheCfg = async () => {
    if (!cacheState) return;
    setCacheSaving(true);
    setOpsMsg(null);
    try {
      await heliosApi.updateCacheConfig(cacheState.config);
      await loadCache();
      setOpsMsg({ kind: 'ok', text: 'Response cache configuration saved.' });
    } catch (e: unknown) {
      setOpsMsg({ kind: 'err', text: `Cache save failed: ${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setCacheSaving(false);
    }
  };

  const handleDownloadBackup = async () => {
    setOpsMsg(null);
    try {
      const json = await heliosApi.downloadBackup();
      const blob = new Blob([json], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `helios-backup-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setOpsMsg({ kind: 'ok', text: 'Backup exported.' });
    } catch (e: unknown) {
      setOpsMsg({ kind: 'err', text: `Export failed: ${e instanceof Error ? e.message : String(e)}` });
    }
  };

  const handleRestoreFile = async (file: File) => {
    setOpsMsg(null);
    try {
      const text = await file.text();
      const res = await heliosApi.restoreBackup(text);
      const parts = Object.entries(res.restored)
        .filter(([, v]) => v)
        .map(([k]) => k)
        .join(', ');
      setOpsMsg({ kind: 'ok', text: `Restored: ${parts || 'nothing changed'}.` });
      await Promise.all([loadBench(), loadCache()]);
    } catch (e: unknown) {
      setOpsMsg({ kind: 'err', text: `Restore failed: ${e instanceof Error ? e.message : String(e)}` });
    }
  };

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8080';
  const targetModel = benchModel || 'default';
  const snippets: Record<'python' | 'claude' | 'ollama' | 'curl', string> = {
    python: `from openai import OpenAI\n\nclient = OpenAI(base_url="${origin}/v1", api_key="YOUR_HELIOS_KEY")\nresp = client.chat.completions.create(\n    model="${targetModel}",\n    messages=[{"role": "user", "content": "Hello Helios!"}],\n)\nprint(resp.choices[0].message.content)`,
    claude: `# Point Claude Code directly at Helios (Anthropic /v1/messages native)\nANTHROPIC_BASE_URL="${origin}" \\\nANTHROPIC_API_KEY="YOUR_HELIOS_KEY" \\\nANTHROPIC_MODEL="${targetModel}" \\\nclaude`,
    ollama: `# Point any Ollama client (OpenWebUI, Continue, Zed) at Helios\nOLLAMA_HOST="${origin}" ollama list\n\ncurl ${origin}/api/chat -d '{"model":"${targetModel}","stream":false,"messages":[{"role":"user","content":"Hi"}]}'`,
    curl: `curl ${origin}/v1/chat/completions \\\n  -H "Authorization: Bearer YOUR_HELIOS_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${targetModel}","temperature":0,"messages":[{"role":"user","content":"Ping"}]}'`,
  };

  const copySnippet = () => {
    void navigator.clipboard.writeText(snippets[snippetTab]);
    setCopiedSnippet(true);
    setTimeout(() => setCopiedSnippet(false), 1500);
  };

  return (
    <div className="space-y-6">
      {opsMsg && (
        <div
          className="rounded-lg border px-3.5 py-2 text-[12.5px]"
          style={{
            borderColor: opsMsg.kind === 'ok' ? 'var(--status-ok-border)' : 'var(--status-err-border)',
            backgroundColor: opsMsg.kind === 'ok' ? 'var(--status-ok-bg)' : 'var(--status-err-bg)',
            color: opsMsg.kind === 'ok' ? 'var(--status-ok-text)' : 'var(--status-err-text)',
          }}
        >
          {opsMsg.text}
        </div>
      )}

      {/* 1. BENCHMARK & MODEL COMPARISON SUITE */}
      {(section === 'all' || section === 'bench-cache') && (
      <section className="h-panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Gauge className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
            <h2 className="text-[14px] font-semibold">Benchmark &amp; Model Comparison Suite</h2>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={benchModel}
              onChange={(e) => setBenchModel(e.target.value)}
              className="h-input py-1 text-[12px] font-mono max-w-[220px]"
            >
              {benchModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.display_name || m.id}
                </option>
              ))}
            </select>
            <select
              value={benchSuite}
              onChange={(e) => setBenchSuite(e.target.value as 'quick' | 'full' | 'quality')}
              className="h-input py-1 text-[12px]"
            >
              <option value="quick">Quick (Short + JSON Schema)</option>
              <option value="full">Full (64/512/1536 + JSON + Tools)</option>
              <option value="quality">Quality (JSON Schema + Tools)</option>
            </select>
            <button
              type="button"
              onClick={() => void handleStartBench()}
              disabled={benchStarting || !benchModel}
              className="h-btn h-btn-primary px-3 py-1.5 text-[12px]"
            >
              {benchStarting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Run Benchmark
            </button>
            <button
              type="button"
              onClick={() => void loadBench()}
              className="h-btn h-btn-secondary p-1.5"
              title="Refresh benchmark runs"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {benchRuns.length === 0 ? (
          <div className="py-5 text-center text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
            No saved benchmark runs yet. Pick a model and click <strong>Run Benchmark</strong> to record TTFT, decode tok/s, JSON Schema, and tool-calling pass rates.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[12px] font-mono">
              <thead>
                <tr className="border-b" style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-muted)' }}>
                  <th className="py-1.5 pr-3">Model</th>
                  <th className="py-1.5 pr-3">Suite</th>
                  <th className="py-1.5 pr-3">Status</th>
                  <th className="py-1.5 pr-3">Avg TTFT</th>
                  <th className="py-1.5 pr-3">Decode tok/s</th>
                  <th className="py-1.5 pr-3">JSON Schema</th>
                  <th className="py-1.5 pr-3">Tool Call</th>
                  <th className="py-1.5 pr-3">When</th>
                  <th className="py-1.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {benchRuns.map((r) => (
                  <tr key={r.id} className="border-b" style={{ borderColor: 'var(--border-subtle)' }}>
                    <td className="py-2 pr-3 font-medium">{r.model}</td>
                    <td className="py-2 pr-3">{r.suite}</td>
                    <td className="py-2 pr-3">
                      {r.status === 'running' ? (
                        <span className="inline-flex items-center gap-1" style={{ color: 'var(--accent-text)' }}>
                          <Loader2 className="h-3 w-3 animate-spin" /> running
                        </span>
                      ) : r.status === 'completed' ? (
                        <span style={{ color: 'var(--status-ok-text)' }}>completed</span>
                      ) : (
                        <span style={{ color: 'var(--status-err-text)' }} title={r.error}>error</span>
                      )}
                    </td>
                    <td className="py-2 pr-3 tabular-nums">{r.ttft_ms > 0 ? `${r.ttft_ms.toFixed(0)} ms` : '—'}</td>
                    <td className="py-2 pr-3 tabular-nums font-semibold">{r.decode_tps > 0 ? `${r.decode_tps.toFixed(1)}` : '—'}</td>
                    <td className="py-2 pr-3">
                      {r.json_schema_pass === 1 ? (
                        <span style={{ color: 'var(--status-ok-text)' }}>PASS</span>
                      ) : r.json_schema_pass === 0 ? (
                        <span style={{ color: 'var(--status-err-text)' }}>FAIL</span>
                      ) : (
                        <span style={{ color: 'var(--ink-muted)' }}>—</span>
                      )}
                    </td>
                    <td className="py-2 pr-3">
                      {r.tool_call_pass === 1 ? (
                        <span style={{ color: 'var(--status-ok-text)' }}>PASS</span>
                      ) : r.tool_call_pass === 0 ? (
                        <span style={{ color: 'var(--status-err-text)' }}>FAIL</span>
                      ) : (
                        <span style={{ color: 'var(--ink-muted)' }}>—</span>
                      )}
                    </td>
                    <td className="py-2 pr-3" style={{ color: 'var(--ink-muted)' }}>
                      {new Date(r.ts_ms).toLocaleTimeString([], { hour12: false })}
                    </td>
                    <td className="py-2 text-right">
                      <button
                        type="button"
                        onClick={async () => {
                          await heliosApi.deleteBenchRun(r.id);
                          await loadBench();
                        }}
                        className="h-btn h-btn-ghost p-1"
                        title="Delete run"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      )}

      {/* 2. EXACT RESPONSE CACHE & INSPECTOR */}
      {(section === 'all' || section === 'bench-cache') && cacheState && (
        <section className="h-panel p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
              <h2 className="text-[14px] font-semibold">Exact Deterministic Response Cache</h2>
              <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                {cacheState.stats.entries} entries · {(cacheState.stats.bytes / 1024).toFixed(1)} KiB ·{' '}
                {(cacheState.stats.hit_rate * 100).toFixed(0)}% hit ({cacheState.stats.hits}/{cacheState.stats.hits + cacheState.stats.misses})
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={async () => {
                  await heliosApi.clearCache(false);
                  await loadCache();
                }}
                className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
              >
                Clear Unpinned
              </button>
              <button
                type="button"
                onClick={() => void handleSaveCacheCfg()}
                disabled={cacheSaving}
                className="h-btn h-btn-primary px-3 py-1 text-[12px]"
              >
                {cacheSaving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
                Save
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-[12.5px]">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={cacheState.config.enabled}
                onChange={(e) =>
                  setCacheState({ ...cacheState, config: { ...cacheState.config, enabled: e.target.checked } })
                }
              />
              Enable Response Cache
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={cacheState.config.cache_temp_zero_only}
                onChange={(e) =>
                  setCacheState({
                    ...cacheState,
                    config: { ...cacheState.config, cache_temp_zero_only: e.target.checked },
                  })
                }
              />
              Only temperature = 0
            </label>
            <label className="flex items-center gap-2">
              <span style={{ color: 'var(--ink-muted)' }}>TTL (s)</span>
              <input
                type="number"
                value={cacheState.config.ttl_seconds}
                onChange={(e) =>
                  setCacheState({
                    ...cacheState,
                    config: { ...cacheState.config, ttl_seconds: Number(e.target.value) || 3600 },
                  })
                }
                className="h-input py-1 w-24 font-mono text-[12px]"
              />
            </label>
            <label className="flex items-center gap-2">
              <span style={{ color: 'var(--ink-muted)' }}>Max Entries</span>
              <input
                type="number"
                value={cacheState.config.max_entries}
                onChange={(e) =>
                  setCacheState({
                    ...cacheState,
                    config: { ...cacheState.config, max_entries: Number(e.target.value) || 256 },
                  })
                }
                className="h-input py-1 w-24 font-mono text-[12px]"
              />
            </label>
          </div>

          {cacheState.entries.length > 0 && (
            <div className="overflow-x-auto pt-1">
              <table className="w-full text-left text-[12px] font-mono">
                <thead>
                  <tr className="border-b" style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-muted)' }}>
                    <th className="py-1 pr-3">Model</th>
                    <th className="py-1 pr-3">Prompt Preview</th>
                    <th className="py-1 pr-3">Hits</th>
                    <th className="py-1 pr-3">Size</th>
                    <th className="py-1 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {cacheState.entries.map((ent) => (
                    <tr key={ent.key} className="border-b" style={{ borderColor: 'var(--border-subtle)' }}>
                      <td className="py-1.5 pr-3">{ent.model}</td>
                      <td className="py-1.5 pr-3 max-w-[360px] truncate" style={{ color: 'var(--ink-secondary)' }}>
                        {ent.prompt_preview}
                      </td>
                      <td className="py-1.5 pr-3 tabular-nums">{ent.hits}</td>
                      <td className="py-1.5 pr-3 tabular-nums">{(ent.bytes / 1024).toFixed(1)} KiB</td>
                      <td className="py-1.5 text-right space-x-1">
                        <button
                          type="button"
                          onClick={async () => {
                            await heliosApi.pinCacheEntry(ent.key, !ent.pinned);
                            await loadCache();
                          }}
                          className="h-btn h-btn-ghost p-1"
                          title={ent.pinned ? 'Unpin entry' : 'Pin entry (immune to TTL & LRU eviction)'}
                        >
                          {ent.pinned ? (
                            <PinOff className="h-3.5 w-3.5" style={{ color: 'var(--accent-text)' }} />
                          ) : (
                            <Pin className="h-3.5 w-3.5" />
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            await heliosApi.deleteCacheEntry(ent.key);
                            await loadCache();
                          }}
                          className="h-btn h-btn-ghost p-1"
                          title="Evict entry"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* 3. OPS BACKUP/RESTORE & API DOCS / SDK SNIPPETS */}
      {(section === 'all' || section === 'api-backup') && (
      <section className="h-panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
            <h2 className="text-[14px] font-semibold">API Docs, SDK Quickstart &amp; Config Backup</h2>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
            >
              Interactive /docs
              <ExternalLink className="h-3 w-3" />
            </a>
            <a
              href="/openapi.json"
              target="_blank"
              rel="noreferrer"
              className="h-btn h-btn-secondary px-2.5 py-1 text-[12px] font-mono"
            >
              openapi.json
            </a>
            <button
              type="button"
              onClick={() => void handleDownloadBackup()}
              className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
            >
              <Download className="h-3.5 w-3.5" />
              Export Backup
            </button>
            <input
              ref={restoreInputRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleRestoreFile(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => restoreInputRef.current?.click()}
              className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
            >
              <Upload className="h-3.5 w-3.5" />
              Restore Backup
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1 text-[12px]">
            {(
              [
                ['python', 'Python (OpenAI)'],
                ['claude', 'Claude Code'],
                ['ollama', 'Ollama'],
                ['curl', 'curl'],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setSnippetTab(k)}
                className="rounded px-2.5 py-1 transition-colors"
                style={
                  snippetTab === k
                    ? { backgroundColor: 'var(--bg-elevated)', color: 'var(--ink)', fontWeight: 500 }
                    : { color: 'var(--ink-muted)' }
                }
              >
                {label}
              </button>
            ))}
          </div>
          <button type="button" onClick={copySnippet} className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]">
            {copiedSnippet ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
            {copiedSnippet ? 'Copied' : 'Copy'}
          </button>
        </div>

        <pre
          className="rounded-lg border p-3.5 font-mono text-[12px] overflow-x-auto"
          style={{ backgroundColor: 'var(--code-bg)', borderColor: 'var(--border-subtle)', color: 'var(--ink-secondary)' }}
        >
          {snippets[snippetTab]}
        </pre>
      </section>
      )}
    </div>
  );
};
