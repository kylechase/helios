import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  HardDrive,
  Loader2,
  MessageSquare,
  Pin,
  PinOff,
  Play,
  Power,
  RefreshCw,
  Search,
  Zap,
} from 'lucide-react';
import type { ManagedModel, SystemTelemetry } from '../types/helios';

interface ModelsPageProps {
  system: SystemTelemetry | null;
  models: ManagedModel[];
  onLoadModel: (id: string) => Promise<void>;
  onUnloadModel: (id: string) => Promise<void>;
  onTogglePin: (m: ManagedModel) => Promise<void>;
  onChatWithModel: (id: string) => void;
  onUnloadAll: () => Promise<void>;
  onRefresh: () => Promise<void>;
}

function fmtCtx(ctx: number): string {
  if (!ctx) return '—';
  if (ctx >= 1024) return `${Math.round(ctx / 1024)}K`;
  return String(ctx);
}

const SEGMENT_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#fb7185', '#22d3ee'];

export const ModelsPage: React.FC<ModelsPageProps> = ({
  system,
  models,
  onLoadModel,
  onUnloadModel,
  onTogglePin,
  onChatWithModel,
  onUnloadAll,
  onRefresh,
}) => {
  const [fleetFilter, setFleetFilter] = useState<'all' | 'ready' | 'gpu' | 'npu'>('all');
  const [fleetSearch, setFleetSearch] = useState('');
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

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

  // Unified Memory Budget segments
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

  const readyCount = models.filter((m) => m.state === 'ready').length;

  return (
    <div className="mx-auto max-w-[1440px] px-4 sm:px-6 py-6 space-y-6">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-white">Models</h1>
            <span className="rounded-full border border-sky-400/25 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-medium text-sky-300 font-mono tabular-nums">
              {readyCount} / {models.length} ready
            </span>
          </div>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            Load, hot-swap, pin, or chat with any configured GPU, proxy, or always-on NPU model.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {hubMode && (
            <button
              onClick={() => runAction('unload-all', onUnloadAll, 'Unloaded non-pinned models')}
              disabled={busyAction !== null}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/25 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50 transition"
            >
              {busyAction === 'unload-all' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Power className="h-3.5 w-3.5" />}
              Unload All
            </button>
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

      {/* Compact Unified Memory Budget Bar */}
      <section className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 shadow-[0_12px_40px_rgba(0,0,0,0.3)]">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2.5">
          <div className="flex items-center gap-2">
            <HardDrive className="h-4 w-4 text-sky-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">Unified Memory Budget</h2>
            {system?.gpu?.gtt_total_gb ? (
              <span className="rounded bg-white/[0.06] px-2 py-0.5 font-mono text-[10.5px] text-slate-400">
                GTT {system.gpu.gtt_used_gb.toFixed(1)}/{system.gpu.gtt_total_gb.toFixed(0)} GiB
              </span>
            ) : null}
          </div>
          <div className="font-mono text-xs tabular-nums">
            <span className="text-white font-semibold">{usedRam.toFixed(1)} GiB</span>
            <span className="text-slate-500"> used · </span>
            <span className="text-emerald-400 font-semibold">{availRam.toFixed(1)} GiB</span>
            <span className="text-slate-500"> free / {totalRam.toFixed(0)} GiB</span>
          </div>
        </div>

        <div className="flex h-3.5 w-full overflow-hidden rounded-full bg-white/[0.06] p-0.5 gap-0.5">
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

        <div className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-400">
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
        </div>
      </section>

      {/* Filter Bar + Model Fleet Grid */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Zap className="h-4 w-4 text-sky-400" />
            <div className="inline-flex rounded-lg border border-white/[0.08] bg-white/[0.03] p-0.5 text-xs">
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
            No models match this filter. Add profiles in <span className="text-sky-300">Registry & Config</span> or scan your <code>/models</code> folder.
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
    </div>
  );
};
