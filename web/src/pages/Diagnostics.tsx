import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  Check,
  Code2,
  Copy,
  Loader2,
  RefreshCw,
  Sparkles,
  Terminal,
  Trash2,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import type { TelemetryPoint } from '../hooks/useHeliosEvents';
import type { LogEntry, ManagedModel, SystemTelemetry } from '../types/helios';

interface DiagnosticsProps {
  system: SystemTelemetry | null;
  models: ManagedModel[];
  logs: LogEntry[];
  history: TelemetryPoint[];
  onUnloadAll: () => Promise<void>;
  onCompact: () => Promise<void>;
  onRefresh: () => Promise<void>;
  onClearLogs: () => void;
}

const Sparkline: React.FC<{ values: number[]; max?: number; stroke: string; height?: number }> = ({
  values,
  max = 100,
  stroke,
  height = 30,
}) => {
  const gid = useId();
  const pts = values.length > 1 ? values : [0, 0];
  const w = 180;
  const ceiling = Math.max(max, ...pts, 1);
  const coords = pts.map((v, i) => {
    const x = (i / (pts.length - 1)) * w;
    const y = height - Math.min(1, Math.max(0, v / ceiling)) * (height - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const area = `0,${height} ${coords.join(' ')} ${w},${height}`;
  return (
    <svg viewBox={`0 0 ${w} ${height}`} className="w-full overflow-visible" style={{ height }} aria-hidden="true">
      <defs>
        <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={stroke} stopOpacity="0.22" />
          <stop offset="100%" stopColor={stroke} stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <polygon points={area} fill={`url(#${gid})`} />
      <polyline fill="none" stroke={stroke} strokeWidth="1.5" strokeLinejoin="round" points={coords.join(' ')} />
    </svg>
  );
};

function fmtUptime(s: number): string {
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d}d ${h}h`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

export const Diagnostics: React.FC<DiagnosticsProps> = ({
  system,
  models,
  logs,
  history,
  onCompact,
  onRefresh,
  onClearLogs,
}) => {
  const [logSource, setLogSource] = useState<string>('all');
  const [logLevel, setLogLevel] = useState<'all' | 'info' | 'warn' | 'error'>('all');
  const [logQuery, setLogQuery] = useState('');
  const [autoScroll, setAutoScroll] = useState(true);
  const [showRawTelemetry, setShowRawTelemetry] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [metricsSummary, setMetricsSummary] = useState<Awaited<ReturnType<typeof heliosApi.getMetricsSummary>> | null>(null);
  const logEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const res = await heliosApi.getMetricsSummary();
        if (alive) setMetricsSummary(res);
      } catch {
        // ignore transient poll errors
      }
    };
    void poll();
    const id = window.setInterval(() => void poll(), 5000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []);

  const hubMode = !!system?.hub_mode;
  const totalRam = system?.memory?.total_gb || 128;
  const usedRam = system?.memory?.used_gb || 0;

  const logSources = useMemo(() => {
    const set = new Set<string>(['all', 'hub']);
    for (const m of models) {
      if (m.runner !== 'npu') set.add(m.id);
    }
    for (const l of logs) set.add(l.source);
    return Array.from(set);
  }, [models, logs]);

  const filteredLogs = useMemo(() => {
    const q = logQuery.trim().toLowerCase();
    return logs.filter((l) => {
      if (logSource !== 'all' && l.source !== logSource) return false;
      if (logLevel !== 'all' && l.level !== logLevel) return false;
      if (q && !l.line.toLowerCase().includes(q) && !l.source.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [logs, logSource, logLevel, logQuery]);

  useEffect(() => {
    if (autoScroll) {
      logEndRef.current?.scrollIntoView({ behavior: 'auto' });
    }
  }, [filteredLogs.length, autoScroll]);

  const runAction = async (key: string, fn: () => Promise<void>, okMsg?: string) => {
    setBusyAction(key);
    setBanner(null);
    try {
      await fn();
      if (okMsg) setBanner({ kind: 'ok', text: okMsg });
    } catch (e) {
      setBanner({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusyAction(null);
    }
  };

  const copyFilteredLogs = () => {
    const txt = filteredLogs
      .map((e) => `${new Date(e.ts_ms).toISOString()} [${e.source}] ${e.line}`)
      .join('\n');
    navigator.clipboard.writeText(txt);
    setCopiedLogs(true);
    setTimeout(() => setCopiedLogs(false), 1500);
  };

  const activeHelios = models.find((m) => m.state === 'ready' && m.runner === 'helios');
  const curTps = activeHelios?.decode_tps || 0;
  const curDraft = activeHelios?.draft_accept_pct || 0;
  const engMem = (activeHelios?.memory as { engine?: Record<string, unknown> } | undefined)?.engine;
  const pleInfo = engMem?.ple as { mode?: string; cache_mb?: number } | undefined;
  const dcEntries = activeHelios?.disk_cache_entries ?? 0;
  const dcHits = activeHelios?.disk_cache_hits ?? 0;
  const dcGb = activeHelios?.disk_cache_gb ?? 0;

  return (
    <div className="mx-auto max-w-[1320px] px-4 sm:px-6 py-6 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight">Diagnostics</h1>
          <p className="mt-0.5 text-[13px] font-mono tabular-nums" style={{ color: 'var(--ink-secondary)' }}>
            {system
              ? `${system.gpu.name || system.backend.toUpperCase()} · ${system.cpu.cores} cores · up ${fmtUptime(system.uptime_s)} · ${system.hostname}`
              : 'Connecting to telemetry stream...'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setShowRawTelemetry((v) => !v)}
            className="h-btn h-btn-secondary px-3 py-1.5"
            style={
              showRawTelemetry
                ? {
                    backgroundColor: 'var(--accent-soft)',
                    borderColor: 'var(--accent-border)',
                    color: 'var(--accent-text)',
                  }
                : undefined
            }
          >
            <Code2 className="h-3.5 w-3.5" />
            Raw JSON
          </button>
          {hubMode && (
            <button
              onClick={() => runAction('compact', onCompact, 'Host memory compaction triggered.')}
              disabled={busyAction !== null}
              className="h-btn h-btn-secondary px-3 py-1.5"
            >
              {busyAction === 'compact' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" style={{ color: 'var(--accent-text)' }} />
              )}
              Compact RAM
            </button>
          )}
          <button
            onClick={() => runAction('refresh', onRefresh)}
            className="h-btn h-btn-secondary px-3 py-1.5"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${busyAction === 'refresh' ? 'animate-spin' : ''}`} />
            Sync
          </button>
        </div>
      </div>

      {banner && (
        <div
          role="status"
          className="flex items-center justify-between rounded-[10px] border px-4 py-2.5 text-[13px]"
          style={{
            backgroundColor: banner.kind === 'err' ? 'var(--status-err-soft)' : 'var(--status-ok-soft)',
            borderColor: banner.kind === 'err' ? 'var(--status-err-border)' : 'var(--status-ok-border)',
            color: banner.kind === 'err' ? 'var(--status-err-text)' : 'var(--status-ok-text)',
          }}
        >
          <span>{banner.text}</span>
          <button onClick={() => setBanner(null)} className="text-[12px] underline cursor-pointer">
            Dismiss
          </button>
        </div>
      )}

      {/* Unified Hairline-Divided Instrumentation Panel */}
      <section className="h-panel overflow-hidden">
        {/* Row 1: Hardware */}
        <div
          className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x border-b"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <div className="p-4 space-y-2">
            <div className="flex items-center justify-between text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
              <span>GPU</span>
              <span className="font-mono tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                {system?.gpu?.temp_c && system.gpu.temp_c > 0 ? `${system.gpu.temp_c.toFixed(0)}°C` : ''}
                {system?.gpu?.power_w && system.gpu.power_w > 0 ? ` · ${system.gpu.power_w.toFixed(0)}W` : ''}
              </span>
            </div>
            <div className="text-[20px] font-semibold font-mono tabular-nums">
              {system?.gpu?.busy_pct !== undefined && system.gpu.busy_pct >= 0
                ? `${system.gpu.busy_pct}%`
                : system?.gpu?.freq_mhz && system.gpu.freq_mhz > 0
                  ? `${system.gpu.freq_mhz} MHz`
                  : 'Active'}
            </div>
            <Sparkline values={history.map((h) => h.gpuBusy)} max={100} stroke="var(--accent)" />
            <div className="text-[12px] font-mono truncate" style={{ color: 'var(--ink-muted)' }}>
              {system?.gpu?.fclk ? `FCLK ${system.gpu.fclk}` : system?.gpu?.name || system?.backend.toUpperCase()}
            </div>
          </div>

          <div className="p-4 space-y-2" style={{ borderColor: 'var(--border-subtle)' }}>
            <div className="flex items-center justify-between text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
              <span>Unified memory</span>
              <span className="font-mono tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                Swap {(system?.memory?.swap_used_gb ?? 0).toFixed(1)}G
              </span>
            </div>
            <div className="text-[20px] font-semibold font-mono tabular-nums">
              {usedRam.toFixed(1)}
              <span className="text-[13px] font-normal" style={{ color: 'var(--ink-muted)' }}>
                {' '}
                / {totalRam.toFixed(0)} GiB
              </span>
            </div>
            <Sparkline values={history.map((h) => h.ramUsedGb)} max={totalRam} stroke="var(--ink-secondary)" />
            <div className="text-[12px] font-mono tabular-nums" style={{ color: 'var(--ink-muted)' }}>
              Avail {(system?.memory?.available_gb ?? 0).toFixed(1)}G · Cache {(system?.memory?.cached_gb ?? 0).toFixed(1)}G
            </div>
          </div>

          <div className="p-4 space-y-2" style={{ borderColor: 'var(--border-subtle)' }}>
            <div className="flex items-center justify-between text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
              <span>Host CPU</span>
              <span className="font-mono tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                load {(system?.cpu?.load_1m ?? 0).toFixed(2)}
              </span>
            </div>
            <div className="text-[20px] font-semibold font-mono tabular-nums">
              {(system?.cpu?.percent ?? 0).toFixed(1)}%
            </div>
            <Sparkline values={history.map((h) => h.cpuPct)} max={100} stroke="var(--ink-secondary)" />
            <div className="text-[12px] font-mono truncate" style={{ color: 'var(--ink-muted)' }}>
              {system?.cpu?.model || `${system?.cpu?.cores ?? 0} logical cores`}
            </div>
          </div>

          <div className="p-4 space-y-2" style={{ borderColor: 'var(--border-subtle)' }}>
            <div className="flex items-center justify-between text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
              <span>Inference engine</span>
              <span className="font-mono tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                {activeHelios ? `PID ${activeHelios.pid}` : 'Idle'}
              </span>
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-[20px] font-semibold font-mono tabular-nums">
                {curTps > 0 ? curTps.toFixed(1) : '—'}
              </span>
              <span className="text-[12px] font-mono" style={{ color: 'var(--ink-muted)' }}>
                tok/s
              </span>
              {curDraft > 0 && (
                <span className="ml-auto text-[12px] font-mono tabular-nums" style={{ color: 'var(--accent-text)' }}>
                  draft {curDraft.toFixed(0)}%
                </span>
              )}
            </div>
            <Sparkline values={history.map((h) => h.decodeTps)} max={120} stroke="var(--accent)" />
            <div className="text-[12px] font-mono truncate" style={{ color: 'var(--ink-muted)' }}>
              {activeHelios
                ? `${activeHelios.id} · ${activeHelios.quant_profile}`
                : 'No native worker loaded'}
            </div>
          </div>
        </div>

        {/* Row 2: Compact Cache & NPU Summary Strip */}
        <div
          className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x px-1 py-2.5 text-[12px] font-mono tabular-nums"
          style={{ backgroundColor: 'var(--bg-elevated)' }}
        >
          <div className="px-3 py-1 flex items-center justify-between gap-2">
            <span style={{ color: 'var(--ink-muted)' }}>Prefix cache</span>
            <span>{dcEntries} ckpts ({dcGb.toFixed(2)}G)</span>
          </div>
          <div className="px-3 py-1 flex items-center justify-between gap-2" style={{ borderColor: 'var(--border-subtle)' }}>
            <span style={{ color: 'var(--ink-muted)' }}>Cache hits</span>
            <span>{dcHits}</span>
          </div>
          <div className="px-3 py-1 flex items-center justify-between gap-2" style={{ borderColor: 'var(--border-subtle)' }}>
            <span style={{ color: 'var(--ink-muted)' }}>PLE engram</span>
            <span>
              {pleInfo?.mode ? `${pleInfo.mode} (${pleInfo.cache_mb ?? 512}M)` : activeHelios?.ple_mode || '—'}
            </span>
          </div>
          <div className="px-3 py-1 flex items-center justify-between gap-2" style={{ borderColor: 'var(--border-subtle)' }}>
            <span style={{ color: 'var(--ink-muted)' }}>XDNA2 NPU</span>
            <span style={{ color: system?.npu?.enabled ? 'var(--status-ok-text)' : 'var(--ink-muted)' }}>
              {system?.npu?.enabled
                ? system.npu.fclk_mhz
                  ? `Online (${system.npu.fclk_mhz} MHz)`
                  : 'Online'
                : 'Disabled'}
            </span>
          </div>
        </div>
      </section>

      {/* Latency Histograms (TTFT / TPOT / E2E p50·p95·p99) & Per-Model Breakdown */}
      {metricsSummary && (
        <section className="h-panel overflow-hidden">
          <div
            className="flex items-center justify-between px-4 py-2.5 border-b text-[12.5px]"
            style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
          >
            <span className="font-semibold">Inference Latency Histograms</span>
            <span className="font-mono text-[11.5px] tabular-nums" style={{ color: 'var(--ink-muted)' }}>
              {metricsSummary.requests_completed.toLocaleString()} completed · {metricsSummary.requests_cancelled.toLocaleString()} cancelled · /metrics
            </span>
          </div>
          <div
            className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            {(
              [
                ['TTFT (Time to First Token)', metricsSummary.ttft],
                ['TPOT (Time / Output Token)', metricsSummary.tpot],
                ['E2E Request Duration', metricsSummary.e2e],
              ] as const
            ).map(([label, h]) => (
              <div key={label} className="p-3.5 space-y-1.5">
                <div className="flex items-center justify-between text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                  <span>{label}</span>
                  <span className="font-mono text-[11px] tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                    n={h.count}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono text-[12px] tabular-nums">
                  <div>
                    <div className="text-[10.5px]" style={{ color: 'var(--ink-muted)' }}>p50</div>
                    <div className="font-semibold">{h.count ? `${h.p50_ms.toFixed(1)} ms` : '—'}</div>
                  </div>
                  <div>
                    <div className="text-[10.5px]" style={{ color: 'var(--ink-muted)' }}>p95</div>
                    <div className="font-semibold" style={{ color: 'var(--accent-text)' }}>
                      {h.count ? `${h.p95_ms.toFixed(1)} ms` : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10.5px]" style={{ color: 'var(--ink-muted)' }}>p99</div>
                    <div className="font-semibold">{h.count ? `${h.p99_ms.toFixed(1)} ms` : '—'}</div>
                  </div>
                </div>
              </div>
            ))}
          </div>
          {metricsSummary.by_model.length > 0 && (
            <div
              className="border-t px-4 py-2 flex flex-wrap gap-3 font-mono text-[11.5px] tabular-nums"
              style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-elevated)' }}
            >
              {metricsSummary.by_model.map((m) => (
                <span key={m.model} style={{ color: 'var(--ink-secondary)' }}>
                  <strong style={{ color: 'var(--ink-primary)' }}>{m.model}</strong>: {m.requests} req ·{' '}
                  {(m.prompt_tokens + m.completion_tokens).toLocaleString()} tok
                </span>
              ))}
            </div>
          )}
        </section>
      )}

      {showRawTelemetry && system && (
        <section className="h-panel p-4 space-y-2">
          <div className="text-[13px] font-semibold">Raw /api/system payload</div>
          <pre
            className="max-h-72 overflow-auto rounded-md border p-3 font-mono text-[12px]"
            style={{
              backgroundColor: 'var(--code-bg)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            {JSON.stringify(system, null, 2)}
          </pre>
        </section>
      )}

      {/* Live Engine Console */}
      <section className="h-panel overflow-hidden flex flex-col">
        <div
          className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
          style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-elevated)' }}
        >
          <div className="flex flex-wrap items-center gap-2">
            <Terminal className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
            <h2 className="text-[13px] font-semibold">Engine console</h2>
            <span className="font-mono text-[12px] tabular-nums" style={{ color: 'var(--ink-muted)' }}>
              {filteredLogs.length} lines
            </span>
            <div className="flex flex-wrap gap-1 ml-1">
              {logSources.slice(0, 8).map((src) => {
                const active = logSource === src;
                return (
                  <button
                    key={src}
                    onClick={() => setLogSource(src)}
                    className="rounded px-2 py-0.5 font-mono text-[12px] transition-colors cursor-pointer"
                    style={{
                      backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                      color: active ? 'var(--accent-text)' : 'var(--ink-secondary)',
                    }}
                  >
                    {src}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div
              className="inline-flex rounded-md border p-0.5 text-[12px]"
              style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}
            >
              {(['all', 'info', 'warn', 'error'] as const).map((lv) => {
                const active = logLevel === lv;
                return (
                  <button
                    key={lv}
                    onClick={() => setLogLevel(lv)}
                    className="rounded px-2 py-0.5 capitalize transition-colors cursor-pointer"
                    style={{
                      backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                      color:
                        active && lv === 'error'
                          ? 'var(--status-err-text)'
                          : active && lv === 'warn'
                            ? 'var(--accent-text)'
                            : active
                              ? 'var(--ink)'
                              : 'var(--ink-muted)',
                      fontWeight: active ? 600 : 400,
                    }}
                  >
                    {lv}
                  </button>
                );
              })}
            </div>
            <input
              value={logQuery}
              onChange={(e) => setLogQuery(e.target.value)}
              aria-label="Filter log lines"
              placeholder="Filter logs..."
              className="h-input w-36 sm:w-44 px-2.5 py-1 font-mono text-[12px]"
            />
            <button
              onClick={() => setAutoScroll((v) => !v)}
              className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
              style={
                autoScroll
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-text)',
                    }
                  : undefined
              }
            >
              Follow
            </button>
            <button
              onClick={copyFilteredLogs}
              aria-label="Copy visible logs"
              title="Copy visible logs"
              className="h-btn h-btn-secondary p-1.5"
            >
              {copiedLogs ? (
                <Check className="h-3.5 w-3.5" style={{ color: 'var(--status-ok-text)' }} />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
            </button>
            <button
              onClick={onClearLogs}
              aria-label="Clear console buffer"
              title="Clear local buffer"
              className="h-btn h-btn-secondary p-1.5"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div
          className="h-[54vh] min-h-[340px] overflow-y-auto p-3.5 font-mono text-[12px] leading-relaxed space-y-0.5"
          style={{ backgroundColor: 'var(--code-bg)' }}
        >
          {filteredLogs.length === 0 ? (
            <div className="py-16 text-center" style={{ color: 'var(--ink-muted)' }}>
              Waiting for engine log events...
            </div>
          ) : (
            filteredLogs.map((entry) => (
              <div key={entry.seq} className="flex gap-2.5 hover:bg-[var(--bg-hover)] px-1.5 rounded">
                <span className="shrink-0 tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                  {new Date(entry.ts_ms).toLocaleTimeString([], { hour12: false })}
                </span>
                <span
                  className="shrink-0 min-w-[80px] truncate"
                  style={{ color: 'var(--accent-text)' }}
                >
                  [{entry.source}]
                </span>
                <span
                  className="break-all"
                  style={{
                    color:
                      entry.level === 'error'
                        ? 'var(--status-err-text)'
                        : entry.level === 'warn'
                          ? 'var(--accent-text)'
                          : 'var(--ink-secondary)',
                  }}
                >
                  {entry.line}
                </span>
              </div>
            ))
          )}
          <div ref={logEndRef} />
        </div>
      </section>
    </div>
  );
};
