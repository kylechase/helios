import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Flame,
  HardDrive,
  Layers,
  Loader2,
  MessageSquare,
  Pin,
  PinOff,
  Play,
  Power,
  RefreshCw,
  Search,
  Sparkles,
  Terminal,
  Trash2,
  Zap,
} from 'lucide-react';
import type { TelemetryPoint } from '../hooks/useHeliosEvents';
import type { LogEntry, ManagedModel, SystemTelemetry } from '../types/helios';

interface CommandCenterProps {
  system: SystemTelemetry | null;
  models: ManagedModel[];
  logs: LogEntry[];
  history: TelemetryPoint[];
  onLoadModel: (id: string) => Promise<void>;
  onUnloadModel: (id: string) => Promise<void>;
  onTogglePin: (m: ManagedModel) => Promise<void>;
  onChatWithModel: (id: string) => void;
  onUnloadAll: () => Promise<void>;
  onCompact: () => Promise<void>;
  onRefresh: () => Promise<void>;
  onClearLogs: () => void;
}

const Sparkline: React.FC<{ values: number[]; max?: number; color: string; height?: number }> = ({
  values,
  max = 100,
  color,
  height = 34,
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
        <linearGradient id={`sg-${color.replace('#', '')}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.32" />
          <stop offset="100%" stopColor={color} stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <polygon points={area} fill={`url(#sg-${color.replace('#', '')})`} />
      <polyline fill="none" stroke={color} strokeWidth="1.75" strokeLinejoin="round" points={coords.join(' ')} />
    </svg>
  );
};

function fmtCtx(ctx: number): string {
  if (!ctx) return '—';
  if (ctx >= 1024) return `${Math.round(ctx / 1024)}K`;
  return String(ctx);
}

function fmtUptime(s: number): string {
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d}d ${h}h`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

const SEGMENT_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#fb7185', '#22d3ee'];

export const CommandCenter: React.FC<CommandCenterProps> = ({
  system,
  models,
  logs,
  history,
  onLoadModel,
  onUnloadModel,
  onTogglePin,
  onChatWithModel,
  onUnloadAll,
  onCompact,
  onRefresh,
  onClearLogs,
}) => {
  const [fleetFilter, setFleetFilter] = useState<'all' | 'ready' | 'gpu' | 'npu'>('all');
  const [fleetSearch, setFleetSearch] = useState('');
  const [logSource, setLogSource] = useState<string>('all');
  const [logQuery, setLogQuery] = useState('');
  const [autoScroll, setAutoScroll] = useState(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const logEndRef = useRef<HTMLDivElement | null>(null);

  const hubMode = !!system?.hub_mode;

  const filteredModels = useMemo(() => {
    const q = fleetSearch.trim().toLowerCase();
    return models.filter((m) => {
      if (fleetFilter === 'ready' && m.state !== 'ready') return false;
      if (fleetFilter === 'gpu' && m.tier === 'cpu_npu') return false;
      if (fleetFilter === 'npu' && m.tier !== 'cpu_npu') return false;
      if (q) {
        const hay = `${m.id} ${m.display_name} ${m.aliases.join(' ')} ${m.runner} ${m.tier}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [models, fleetFilter, fleetSearch]);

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
      if (q && !l.line.toLowerCase().includes(q) && !l.source.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [logs, logSource, logQuery]);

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

  // Compute stacked Unified Memory segments
  const totalRam = system?.memory?.total_gb || 128;
  const usedRam = system?.memory?.used_gb || 0;
  const availRam = system?.memory?.available_gb || Math.max(0, totalRam - usedRam);
  const residentModels = models.filter((m) => m.state === 'ready' || m.state === 'loading');
  const modelSegments = residentModels.map((m, idx) => ({
    id: m.id,
    label: m.display_name || m.id,
    gb: Math.max(0.2, m.rss_gb > 0.05 ? m.rss_gb : m.estimated_ram_gb),
    color: m.tier === 'cpu_npu' ? '#34d399' : SEGMENT_COLORS[idx % SEGMENT_COLORS.length],
  }));
  const modelsSumGb = modelSegments.reduce((acc, s) => acc + s.gb, 0);
  const osOtherGb = Math.max(0, usedRam - modelsSumGb);

  return (
    <div className="mx-auto max-w-[1440px] px-4 sm:px-6 py-6 space-y-6">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-white">Command Center</h1>
            <span className="rounded-full border border-sky-400/25 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-medium text-sky-300">
              {hubMode ? 'Multi-Model Orchestrator' : 'Standalone Node'}
            </span>
          </div>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            {system
              ? `${system.gpu.name || system.backend.toUpperCase()} · ${system.cpu.cores} cores · Uptime ${fmtUptime(system.uptime_s)}`
              : 'Connecting to Helios telemetry stream...'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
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

      {/* Unified Memory Segmented Bar Card */}
      <section className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 shadow-[0_12px_40px_rgba(0,0,0,0.35)]">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <HardDrive className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold text-white">Unified Memory Budget</h2>
            {system?.gpu?.gtt_total_gb ? (
              <span className="rounded bg-white/[0.06] px-2 py-0.5 font-mono text-[11px] text-slate-400">
                GTT {system.gpu.gtt_used_gb.toFixed(1)}/{system.gpu.gtt_total_gb.toFixed(0)} GiB
              </span>
            ) : null}
          </div>
          <div className="font-mono text-xs tabular-nums">
            <span className="text-white font-semibold">{usedRam.toFixed(1)} GiB</span>
            <span className="text-slate-500"> used · </span>
            <span className="text-emerald-400 font-semibold">{availRam.toFixed(1)} GiB</span>
            <span className="text-slate-500"> available / {totalRam.toFixed(0)} GiB total</span>
          </div>
        </div>

        {/* Stacked Segmented Progress Bar */}
        <div className="flex h-4 w-full overflow-hidden rounded-full bg-white/[0.06] p-0.5 gap-0.5">
          {modelSegments.map((seg) => {
            const pct = Math.max(1.2, (seg.gb / totalRam) * 100);
            return (
              <div
                key={seg.id}
                title={`${seg.label}: ${seg.gb.toFixed(1)} GiB`}
                className="h-full rounded-full transition-all duration-500"
                style={{ width: `${Math.min(100, pct)}%`, backgroundColor: seg.color }}
              />
            );
          })}
          {osOtherGb > 0.5 && (
            <div
              title={`OS & Buffers: ${osOtherGb.toFixed(1)} GiB`}
              className="h-full rounded-full bg-slate-600/70 transition-all duration-500"
              style={{ width: `${Math.min(100, (osOtherGb / totalRam) * 100)}%` }}
            />
          )}
        </div>

        {/* Legend */}
        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-slate-400">
          {modelSegments.map((seg) => (
            <span key={seg.id} className="inline-flex items-center gap-1.5 font-mono tabular-nums">
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: seg.color }} />
              <span className="text-slate-200">{seg.label}</span>
              <span className="text-slate-500">{seg.gb.toFixed(1)}G</span>
            </span>
          ))}
          <span className="inline-flex items-center gap-1.5 font-mono tabular-nums">
            <span className="h-2 w-2 rounded-full bg-slate-500" />
            OS & Cache {osOtherGb.toFixed(1)}G
          </span>
          <span className="inline-flex items-center gap-1.5 font-mono tabular-nums">
            <span className="h-2 w-2 rounded-full border border-emerald-400/70 bg-transparent" />
            Free Headroom {availRam.toFixed(1)}G
          </span>
        </div>
      </section>

      {/* Hardware Telemetry KPI Grid */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* GPU Card */}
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

        {/* RAM Sparkline Card */}
        <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Memory Pressure</span>
            <Activity className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-baseline justify-between">
            <span className="text-2xl font-semibold font-mono tabular-nums text-white">
              {totalRam > 0 ? `${Math.round((usedRam / totalRam) * 100)}%` : '—'}
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              Swap {(system?.memory?.swap_used_gb ?? 0).toFixed(1)}G
            </span>
          </div>
          <div className="mt-2">
            <Sparkline values={history.map((h) => h.ramUsedGb)} max={totalRam} color="#38bdf8" />
          </div>
          <div className="mt-1.5 text-[11px] font-mono text-slate-500">
            Cached {(system?.memory?.cached_gb ?? 0).toFixed(1)} GiB page cache
          </div>
        </div>

        {/* CPU Card */}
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

        {/* NPU / Fleet Card */}
        <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Fleet & NPU Sidecars</span>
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

      {/* Model Fleet Section */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Zap className="h-4 w-4 text-sky-400" />
            <h2 className="text-base font-semibold text-white">Model Fleet</h2>
            <div className="ml-2 inline-flex rounded-lg border border-white/[0.08] bg-white/[0.03] p-0.5 text-xs">
              {(['all', 'ready', 'gpu', 'npu'] as const).map((f) => (
                <button
                  key={f}
                  onClick={() => setFleetFilter(f)}
                  className={`rounded-md px-2.5 py-1 capitalize transition ${
                    fleetFilter === f ? 'bg-sky-500/20 text-sky-200 font-medium' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>

          <div className="relative w-full sm:w-64">
            <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-slate-500" />
            <input
              value={fleetSearch}
              onChange={(e) => setFleetSearch(e.target.value)}
              placeholder="Filter models or aliases..."
              className="w-full rounded-lg border border-white/[0.08] bg-white/[0.03] pl-8 pr-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-sky-400/50"
            />
          </div>
        </div>

        {filteredModels.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-white/[0.1] bg-[#0c1019]/50 p-10 text-center text-sm text-slate-400">
            No models match this filter. Add profiles in <span className="text-sky-300">Models & Registry</span> or scan your <code>/models</code> folder.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {filteredModels.map((m) => {
              const isBusy = m.state === 'loading' || m.state === 'evicting' || m.state === 'compacting' || m.state === 'unloading';
              const isReady = m.state === 'ready';
              const isErr = m.state === 'error';
              const isNpu = m.runner === 'npu';

              const stateBadge = isReady
                ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                : isBusy
                  ? 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                  : isErr
                    ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                    : 'bg-slate-500/15 text-slate-400 border-white/[0.08]';

              const tierBadge =
                m.tier === 'heavy'
                  ? 'text-sky-300 bg-sky-500/12 border-sky-400/25'
                  : m.tier === 'standard'
                    ? 'text-violet-300 bg-violet-500/12 border-violet-400/25'
                    : m.tier === 'cpu_npu'
                      ? 'text-emerald-300 bg-emerald-500/12 border-emerald-400/25'
                      : 'text-amber-300 bg-amber-500/12 border-amber-400/25';

              return (
                <div
                  key={m.id}
                  className={`group rounded-2xl border p-4 transition flex flex-col justify-between ${
                    isReady
                      ? 'border-emerald-400/20 bg-gradient-to-b from-[#0f1624] to-[#0b0f18] shadow-[0_8px_30px_rgba(16,185,129,0.06)]'
                      : isBusy
                        ? 'border-amber-400/30 bg-[#101421]'
                        : 'border-white/[0.07] bg-[#0c1019]/80 hover:border-white/[0.15]'
                  }`}
                >
                  <div>
                    {/* Top badges */}
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span
                            className={`h-2 w-2 rounded-full shrink-0 ${
                              isReady
                                ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                                : isBusy
                                  ? 'bg-amber-400 animate-ping'
                                  : isErr
                                    ? 'bg-rose-500'
                                    : 'bg-slate-600'
                            }`}
                          />
                          <h3 className="truncate text-sm font-semibold text-white">{m.display_name || m.id}</h3>
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
                          <span className={`rounded border px-1.5 py-0.5 uppercase ${tierBadge}`}>{m.tier}</span>
                          <span className="rounded bg-white/[0.06] px-1.5 py-0.5 text-slate-300">{m.runner}</span>
                          {m.context_length > 0 && (
                            <span className="rounded bg-white/[0.06] px-1.5 py-0.5 text-slate-400">
                              {fmtCtx(m.context_length)} ctx
                            </span>
                          )}
                          {m.quant_profile && m.runner === 'helios' && (
                            <span className="rounded bg-white/[0.06] px-1.5 py-0.5 text-slate-400">
                              {m.quant_profile}
                            </span>
                          )}
                        </div>
                      </div>
                      <span className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium uppercase ${stateBadge}`}>
                        {m.state}
                      </span>
                    </div>

                    {m.description && (
                      <p className="mt-2.5 text-xs text-slate-400 line-clamp-2">{m.description}</p>
                    )}

                    {/* Progress bar when loading / evicting / compacting */}
                    {isBusy && (
                      <div className="mt-3 space-y-1.5">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="text-amber-300 truncate">{m.load_stage || 'Transitioning...'}</span>
                          <span className="font-mono text-amber-200 tabular-nums">{m.load_pct}%</span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-amber-400 to-sky-400 animate-pulse-bar transition-all duration-300"
                            style={{ width: `${Math.max(8, m.load_pct)}%` }}
                          />
                        </div>
                      </div>
                    )}

                    {isErr && m.last_error && (
                      <div className="mt-3 flex items-start gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 p-2 text-[11px] text-rose-200">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                        <span className="line-clamp-2">{m.last_error}</span>
                      </div>
                    )}

                    {/* Stats Strip */}
                    <div className="mt-3 grid grid-cols-3 gap-2 rounded-xl bg-black/25 px-3 py-2 text-[11px] font-mono tabular-nums">
                      <div>
                        <div className="text-[10px] text-slate-500">Memory</div>
                        <div className="text-slate-200">
                          {isReady && m.rss_gb > 0.05 ? `${m.rss_gb.toFixed(1)}G` : `~${m.estimated_ram_gb.toFixed(0)}G`}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-500">Requests</div>
                        <div className="text-slate-200">
                          {m.active_requests > 0 ? (
                            <span className="text-sky-300">{m.active_requests} active</span>
                          ) : (
                            `${m.total_requests} tot`
                          )}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-500">TTL / PID</div>
                        <div className="text-slate-300">
                          {m.pinned
                            ? 'Pinned'
                            : m.ttl_remaining_s >= 0
                              ? `${m.ttl_remaining_s}s`
                              : m.pid > 0
                                ? `#${m.pid}`
                                : m.ttl_seconds > 0
                                  ? `${m.ttl_seconds}s`
                                  : 'Sticky'}
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Card Actions */}
                  <div className="mt-3.5 flex items-center justify-between gap-2 pt-3 border-t border-white/[0.06]">
                    <div className="flex items-center gap-1.5">
                      {hubMode && !isNpu && !isReady && !isBusy && (
                        <button
                          onClick={() => runAction(`load-${m.id}`, () => onLoadModel(m.id))}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500/20 border border-sky-400/35 px-2.5 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/30 transition"
                        >
                          <Play className="h-3 w-3" />
                          Load
                        </button>
                      )}
                      {hubMode && !isNpu && (isReady || isBusy) && (
                        <button
                          onClick={() => runAction(`unload-${m.id}`, () => onUnloadModel(m.id))}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-white/[0.05] border border-white/[0.1] px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:border-rose-400/40 hover:text-rose-200 transition"
                        >
                          <Power className="h-3 w-3" />
                          Unload
                        </button>
                      )}
                      {hubMode && !isNpu && (
                        <button
                          onClick={() => runAction(`pin-${m.id}`, () => onTogglePin(m))}
                          title={m.pinned ? 'Unpin model' : 'Pin model (protect from LRU eviction)'}
                          className={`rounded-lg border p-1.5 transition ${
                            m.pinned
                              ? 'border-amber-400/35 bg-amber-500/15 text-amber-300'
                              : 'border-white/[0.08] bg-white/[0.03] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {m.pinned ? <Pin className="h-3.5 w-3.5" /> : <PinOff className="h-3.5 w-3.5" />}
                        </button>
                      )}
                    </div>

                    {(!isNpu || m.capabilities.reasoning) && (
                      <button
                        onClick={() => onChatWithModel(m.id)}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-white/[0.06] border border-white/[0.1] px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:border-sky-400/40 hover:bg-sky-500/15 hover:text-sky-200 transition"
                      >
                        <MessageSquare className="h-3 w-3" />
                        Chat
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Live Log Console */}
      <section className="rounded-2xl border border-white/[0.08] bg-[#090c13] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] bg-[#0d121d] px-4 py-2.5">
          <div className="flex items-center gap-2">
            <Terminal className="h-4 w-4 text-sky-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">Live Engine Console</h2>
            <div className="ml-2 flex flex-wrap gap-1">
              {logSources.slice(0, 8).map((src) => (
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

          <div className="flex items-center gap-2">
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
              onClick={onClearLogs}
              title="Clear local console buffer"
              className="rounded-md border border-white/[0.08] p-1 text-slate-400 hover:text-rose-300"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="h-64 overflow-y-auto p-3 font-mono text-[11.5px] leading-relaxed space-y-0.5">
          {filteredLogs.length === 0 ? (
            <div className="py-12 text-center text-slate-600">Waiting for engine log events...</div>
          ) : (
            filteredLogs.map((entry) => (
              <div key={entry.seq} className="flex gap-2 hover:bg-white/[0.03] px-1.5 rounded">
                <span className="shrink-0 text-slate-600 tabular-nums">
                  {new Date(entry.ts_ms).toLocaleTimeString([], { hour12: false })}
                </span>
                <span className="shrink-0 text-sky-400/80 min-w-[72px] truncate">[{entry.source}]</span>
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
