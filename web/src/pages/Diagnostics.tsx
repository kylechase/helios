import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Check,
  Code2,
  Copy,
  Cpu,
  Database,
  Flame,
  Gauge,
  Layers,
  Loader2,
  Power,
  RefreshCw,
  Sparkles,
  Terminal,
  Trash2,
} from 'lucide-react';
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

const Sparkline: React.FC<{ values: number[]; max?: number; color: string; height?: number }> = ({
  values,
  max = 100,
  color,
  height = 38,
}) => {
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
    <svg viewBox={`0 0 ${w} ${height}`} className="w-full overflow-visible" style={{ height }}>
      <defs>
        <linearGradient id={`dg-${color.replace('#', '')}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.32" />
          <stop offset="100%" stopColor={color} stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <polygon points={area} fill={`url(#dg-${color.replace('#', '')})`} />
      <polyline fill="none" stroke={color} strokeWidth="1.75" strokeLinejoin="round" points={coords.join(' ')} />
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
  onUnloadAll,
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
  const logEndRef = useRef<HTMLDivElement | null>(null);

  const hubMode = !!system?.hub_mode;
  const totalRam = system?.memory?.total_gb || 128;
  const usedRam = system?.memory?.used_gb || 0;

  const logSources = useMemo(() => {
    const set = new Set<string>(['all', 'hub']);
    for (const m of models) set.add(m.id);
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

  return (
    <div className="mx-auto max-w-[1440px] px-4 sm:px-6 py-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-white">Console & Diagnostics</h1>
            <span className="rounded-full border border-emerald-400/25 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300 font-mono">
              {system?.backend?.toUpperCase() || 'LIVE'}
            </span>
          </div>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            {system
              ? `${system.gpu.name || system.backend.toUpperCase()} · ${system.cpu.cores} cores · Uptime ${fmtUptime(system.uptime_s)} · Host ${system.hostname}`
              : 'Connecting to live hardware telemetry...'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setShowRawTelemetry((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              showRawTelemetry
                ? 'border-sky-400/40 bg-sky-500/15 text-sky-200'
                : 'border-white/[0.1] bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
            }`}
          >
            <Code2 className="h-3.5 w-3.5" />
            Raw JSON
          </button>
          {hubMode && (
            <>
              <button
                onClick={() => runAction('compact', onCompact, 'Triggered host unified memory compaction')}
                disabled={busyAction !== null}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-sky-400/40 hover:bg-sky-500/10 disabled:opacity-50 transition"
              >
                {busyAction === 'compact' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5 text-amber-400" />}
                Compact RAM
              </button>
              <button
                onClick={() => runAction('unload-all', onUnloadAll, 'Unloaded non-pinned models')}
                disabled={busyAction !== null}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/25 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50 transition"
              >
                {busyAction === 'unload-all' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Power className="h-3.5 w-3.5" />}
                Unload All
              </button>
            </>
          )}
          <button
            onClick={() => runAction('refresh', onRefresh)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-white/[0.08] transition"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${busyAction === 'refresh' ? 'animate-spin' : ''}`} />
            Sync
          </button>
        </div>
      </div>

      {banner && (
        <div
          className={`flex items-center justify-between rounded-xl border px-4 py-2.5 text-xs ${
            banner.kind === 'err'
              ? 'border-rose-500/35 bg-rose-500/10 text-rose-200'
              : 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
          }`}
        >
          <span>{banner.text}</span>
          <button onClick={() => setBanner(null)} className="text-xs opacity-70 hover:opacity-100">
            Dismiss
          </button>
        </div>
      )}

      {/* Hardware Telemetry KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">GPU Accelerator</span>
            <Flame className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 flex items-baseline justify-between">
            <span className="text-2xl font-semibold font-mono tabular-nums text-white">
              {system?.gpu?.busy_pct !== undefined && system.gpu.busy_pct >= 0
                ? `${system.gpu.busy_pct}%`
                : system?.gpu?.freq_mhz && system.gpu.freq_mhz > 0
                  ? `${system.gpu.freq_mhz} MHz`
                  : 'Active'}
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              {system?.gpu?.temp_c && system.gpu.temp_c > 0 ? `${system.gpu.temp_c.toFixed(0)}°C` : ''}
              {system?.gpu?.power_w && system.gpu.power_w > 0 ? ` · ${system.gpu.power_w.toFixed(0)}W` : ''}
            </span>
          </div>
          <div className="mt-2">
            <Sparkline values={history.map((h) => h.gpuBusy)} max={100} color="#fbbf24" />
          </div>
          <div className="mt-1.5 text-[11px] font-mono text-slate-500 truncate">
            {system?.gpu?.fclk ? `FCLK ${system.gpu.fclk}` : system?.gpu?.name || system?.backend.toUpperCase()}
          </div>
        </div>

        <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Unified Memory</span>
            <Activity className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-baseline justify-between">
            <span className="text-2xl font-semibold font-mono tabular-nums text-white">
              {usedRam.toFixed(1)}
              <span className="text-sm text-slate-500 font-normal"> / {totalRam.toFixed(0)}G</span>
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              Swap {(system?.memory?.swap_used_gb ?? 0).toFixed(1)}G
            </span>
          </div>
          <div className="mt-2">
            <Sparkline values={history.map((h) => h.ramUsedGb)} max={totalRam} color="#38bdf8" />
          </div>
          <div className="mt-1.5 text-[11px] font-mono text-slate-500">
            Avail {(system?.memory?.available_gb ?? 0).toFixed(1)}G · Cache {(system?.memory?.cached_gb ?? 0).toFixed(1)}G
          </div>
        </div>

        <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Host CPU</span>
            <Cpu className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 flex items-baseline justify-between">
            <span className="text-2xl font-semibold font-mono tabular-nums text-white">
              {(system?.cpu?.percent ?? 0).toFixed(1)}%
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              load {(system?.cpu?.load_1m ?? 0).toFixed(2)}
            </span>
          </div>
          <div className="mt-2">
            <Sparkline values={history.map((h) => h.cpuPct)} max={100} color="#a78bfa" />
          </div>
          <div className="mt-1.5 text-[11px] font-mono text-slate-500 truncate">
            {system?.cpu?.model || `${system?.cpu?.cores ?? 0} logical cores`}
          </div>
        </div>

        <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">NPU & Worker Health</span>
            <Layers className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline justify-between">
            <span className="text-2xl font-semibold font-mono tabular-nums text-white">
              {models.filter((m) => m.state === 'ready').length}
              <span className="text-sm text-slate-500 font-normal"> / {models.length}</span>
            </span>
            <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
              {models.filter((m) => m.tier === 'cpu_npu').length} NPU
            </span>
          </div>
          <div className="mt-3 space-y-1 text-xs text-slate-400">
            <div className="flex justify-between">
              <span>Active requests</span>
              <span className="font-mono text-slate-200 tabular-nums">
                {models.reduce((s, m) => s + (m.active_requests || 0), 0)}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Total served</span>
              <span className="font-mono text-slate-200 tabular-nums">
                {models.reduce((s, m) => s + (m.total_requests || 0), 0)}
              </span>
            </div>
          </div>
          <div className="mt-2 text-[11px] font-mono text-slate-500 truncate">
            {system?.npu?.enabled ? 'NPU sidecar suite online' : 'GPU-only inference profile'}
          </div>
        </div>
      </section>

      {/* Inference & Cache Diagnostics Row */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {(() => {
          const activeHelios = models.find((m) => m.state === 'ready' && m.runner === 'helios');
          const curTps = activeHelios?.decode_tps || 0;
          const curDraft = activeHelios?.draft_accept_pct || 0;
          const engMem = (activeHelios?.memory as { engine?: Record<string, unknown> } | undefined)?.engine;
          const pleInfo = engMem?.ple as { mode?: string; hit_rate?: number; cache_mb?: number; nvme_reads?: number } | undefined;
          const dcEntries = activeHelios?.disk_cache_entries ?? 0;
          const dcHits = activeHelios?.disk_cache_hits ?? 0;
          const dcGb = activeHelios?.disk_cache_gb ?? 0;
          return (
            <>
              <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-400">Live Decode Throughput</span>
                  <Gauge className="h-4 w-4 text-cyan-400" />
                </div>
                <div className="mt-2 flex items-baseline justify-between">
                  <span className="text-2xl font-semibold font-mono tabular-nums text-white">
                    {curTps > 0 ? `${curTps.toFixed(1)}` : '—'}
                    <span className="text-xs text-slate-500 font-normal ml-1">tok/s</span>
                  </span>
                  <span className="font-mono text-xs text-emerald-300 tabular-nums">
                    {curDraft > 0 ? `draft ${curDraft.toFixed(0)}%` : activeHelios ? activeHelios.id : 'idle'}
                  </span>
                </div>
                <div className="mt-2">
                  <Sparkline values={history.map((h) => h.decodeTps)} max={120} color="#22d3ee" />
                </div>
                <div className="mt-1.5 text-[11px] font-mono text-slate-500 truncate">
                  {activeHelios ? `${activeHelios.quant_profile} · kv=${activeHelios.kv_quant}` : 'Start a Helios model to monitor tok/s'}
                </div>
              </div>

              <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-400">Speculative Draft Accept</span>
                  <Sparkles className="h-4 w-4 text-emerald-400" />
                </div>
                <div className="mt-2 flex items-baseline justify-between">
                  <span className="text-2xl font-semibold font-mono tabular-nums text-white">
                    {curDraft > 0 ? `${curDraft.toFixed(1)}%` : '—'}
                  </span>
                  <span className="font-mono text-xs text-slate-400">MTP / DFlash2</span>
                </div>
                <div className="mt-2">
                  <Sparkline values={history.map((h) => h.draftAcceptPct)} max={100} color="#34d399" />
                </div>
                <div className="mt-1.5 text-[11px] font-mono text-slate-500 truncate">
                  Real-time acceptance ratio from worker /metrics
                </div>
              </div>

              <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-400">NVMe Prefix & PLE Caches</span>
                  <Database className="h-4 w-4 text-amber-400" />
                </div>
                <div className="mt-2.5 space-y-1.5 text-xs font-mono tabular-nums">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Prefix DiskStore</span>
                    <span className="text-slate-200">{dcEntries} ckpts · {dcGb.toFixed(2)} GiB</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Prefix Restore Hits</span>
                    <span className="text-emerald-300">{dcHits}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">PLE Engram Cache</span>
                    <span className="text-sky-300">
                      {pleInfo?.mode ? `${pleInfo.mode} (${pleInfo.cache_mb ?? 512} MiB)` : activeHelios?.ple_mode || '—'}
                    </span>
                  </div>
                </div>
                <div className="mt-2 text-[11px] font-mono text-slate-500 truncate">
                  {activeHelios ? `Worker #${activeHelios.pid} · port ${activeHelios.port}` : 'No active native worker'}
                </div>
              </div>
            </>
          );
        })()}
      </section>

      {showRawTelemetry && system && (
        <section className="rounded-2xl border border-white/[0.08] bg-[#090c13] p-4">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
            Raw /api/system Telemetry Snapshot
          </div>
          <pre className="max-h-72 overflow-auto rounded-xl border border-white/[0.07] bg-black/40 p-3 font-mono text-[11px] text-sky-200">
            {JSON.stringify(system, null, 2)}
          </pre>
        </section>
      )}

      {/* Full-Size Live Engine Console */}
      <section className="rounded-2xl border border-white/[0.08] bg-[#090c13] overflow-hidden flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] bg-[#0d121d] px-4 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <Terminal className="h-4 w-4 text-sky-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">Live Engine Console</h2>
            <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-400 tabular-nums">
              {filteredLogs.length} lines
            </span>
            <div className="flex flex-wrap gap-1 ml-1">
              {logSources.slice(0, 10).map((src) => (
                <button
                  key={src}
                  onClick={() => setLogSource(src)}
                  className={`rounded px-2 py-0.5 font-mono text-[11px] transition ${
                    logSource === src ? 'bg-sky-500/20 text-sky-300' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {src}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-md border border-white/[0.08] bg-black/30 p-0.5 text-[10.5px]">
              {(['all', 'info', 'warn', 'error'] as const).map((lv) => (
                <button
                  key={lv}
                  onClick={() => setLogLevel(lv)}
                  className={`rounded px-2 py-0.5 uppercase transition ${
                    logLevel === lv
                      ? lv === 'error'
                        ? 'bg-rose-500/25 text-rose-200'
                        : lv === 'warn'
                          ? 'bg-amber-500/25 text-amber-200'
                          : 'bg-sky-500/20 text-sky-200'
                      : 'text-slate-500 hover:text-slate-200'
                  }`}
                >
                  {lv}
                </button>
              ))}
            </div>
            <input
              value={logQuery}
              onChange={(e) => setLogQuery(e.target.value)}
              placeholder="grep logs..."
              className="w-36 sm:w-48 rounded-md border border-white/[0.08] bg-black/30 px-2.5 py-1 font-mono text-[11px] text-slate-200 placeholder-slate-500 outline-none focus:border-sky-400/40"
            />
            <button
              onClick={() => setAutoScroll((v) => !v)}
              className={`rounded-md border px-2 py-1 text-[11px] transition ${
                autoScroll ? 'border-sky-400/30 bg-sky-500/15 text-sky-300' : 'border-white/[0.08] text-slate-400'
              }`}
            >
              Follow
            </button>
            <button
              onClick={copyFilteredLogs}
              title="Copy visible logs"
              className="inline-flex items-center gap-1 rounded-md border border-white/[0.08] px-2 py-1 text-[11px] text-slate-300 hover:text-white"
            >
              {copiedLogs ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
            </button>
            <button
              onClick={onClearLogs}
              title="Clear local console buffer"
              className="rounded-md border border-white/[0.08] p-1 text-slate-400 hover:text-rose-300"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="h-[52vh] min-h-[340px] overflow-y-auto p-3.5 font-mono text-[11.5px] leading-relaxed space-y-0.5">
          {filteredLogs.length === 0 ? (
            <div className="py-16 text-center text-slate-600">Waiting for engine log events...</div>
          ) : (
            filteredLogs.map((entry) => (
              <div key={entry.seq} className="flex gap-2 hover:bg-white/[0.03] px-1.5 rounded">
                <span className="shrink-0 text-slate-600 tabular-nums">
                  {new Date(entry.ts_ms).toLocaleTimeString([], { hour12: false })}
                </span>
                <span className="shrink-0 text-sky-400/80 min-w-[78px] truncate">[{entry.source}]</span>
                <span
                  className={
                    entry.level === 'error'
                      ? 'text-rose-400 break-all'
                      : entry.level === 'warn'
                        ? 'text-amber-300 break-all'
                        : 'text-slate-300 break-all'
                  }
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
