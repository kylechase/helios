import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ExternalLink,
  GitBranch,
  Loader2,
  MessageSquare,
  Pin,
  PinOff,
  Play,
  Power,
  RefreshCw,
  Search,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import type { ManagedModel, ModelRoute, RemotePoolStatus, SystemTelemetry } from '../types/helios';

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

function isChatCapable(m: ManagedModel): boolean {
  if (m.runner === 'proxy') return false;
  if (m.capabilities.image_gen || m.capabilities.audio || m.capabilities.embed) return false;
  if (m.id.includes('mirage') || m.id.includes('decider')) return false;
  return true;
}

function npuEndpointFor(id: string): string {
  if (id.includes('mirage')) return '/v1/vision/infer';
  if (id.includes('flux')) return '/v1/images/generations';
  if (id.includes('embed')) return '/v1/embeddings';
  if (id.includes('rerank')) return '/v1/rerank';
  if (id.includes('asr')) return '/v1/audio/transcriptions';
  if (id.includes('tts')) return '/v1/audio/speech';
  if (id.includes('decider')) return '/v1/systemone';
  if (id.includes('qwen3.5')) return '/v1/chat/completions';
  return '/v1/*';
}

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
  const [fleetFilter, setFleetFilter] = useState<'all' | 'gpu' | 'npu' | 'ready'>('all');
  const [fleetSearch, setFleetSearch] = useState('');
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [routes, setRoutes] = useState<ModelRoute[]>([]);
  const [remotePools, setRemotePools] = useState<RemotePoolStatus[]>([]);

  const hubMode = !!system?.hub_mode;
  const npuStates = system?.npu?.model_states || {};

  useEffect(() => {
    if (!hubMode) return;
    heliosApi
      .getRoutes()
      .then((snap) => {
        setRoutes(snap.routes || []);
        setRemotePools(snap.remote_pools || []);
      })
      .catch(() => {});
  }, [hubMode, models.length]);

  const filtered = useMemo(() => {
    const q = fleetSearch.trim().toLowerCase();
    return models.filter((m) => {
      const isSidecar = m.runner === 'npu';
      const sidecarLoaded = isSidecar
        ? m.id.includes('mirage')
          ? true
          : npuStates[m.id]?.loaded ?? true
        : m.state === 'ready';

      if (fleetFilter === 'ready' && !sidecarLoaded) return false;
      if (fleetFilter === 'gpu' && (isSidecar || m.runner === 'proxy')) return false;
      if (fleetFilter === 'npu' && !isSidecar) return false;
      if (q) {
        const hay = `${m.id} ${m.display_name} ${m.aliases.join(' ')} ${m.runner} ${m.tier}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [models, fleetFilter, fleetSearch, npuStates]);

  const gpuModels = useMemo(() => filtered.filter((m) => m.runner !== 'npu' && m.runner !== 'proxy'), [filtered]);
  const sidecarModels = useMemo(() => filtered.filter((m) => m.runner === 'npu'), [filtered]);
  const proxyModels = useMemo(() => filtered.filter((m) => m.runner === 'proxy'), [filtered]);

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

  const residentGpu = models.filter(
    (m) => m.runner !== 'npu' && (m.state === 'ready' || m.state === 'loading')
  );
  const gpuSegments = residentGpu.map((m) => ({
    id: m.id,
    label: m.display_name || m.id,
    gb: Math.max(0.5, m.rss_gb > 0.05 ? m.rss_gb : m.estimated_ram_gb),
  }));
  const gpuSumGb = gpuSegments.reduce((acc, s) => acc + s.gb, 0);
  const osOtherGb = Math.max(0, usedRam - gpuSumGb);

  const activeGpuCount = models.filter((m) => m.runner !== 'npu' && m.state === 'ready').length;
  const loadedNpuCount = models.filter(
    (m) => m.runner === 'npu' && (m.id.includes('mirage') || (npuStates[m.id]?.loaded ?? false))
  ).length;

  return (
    <div className="mx-auto max-w-[1320px] px-4 sm:px-6 py-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight">Models</h1>
          <p className="mt-0.5 text-[13px]" style={{ color: 'var(--ink-secondary)' }}>
            {activeGpuCount} GPU active · {loadedNpuCount} sidecars resident · {models.length} total configured
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {hubMode && activeGpuCount > 0 && (
            <button
              onClick={() => runAction('unload-all', onUnloadAll, 'Unloaded non-pinned models.')}
              disabled={busyAction !== null}
              className="h-btn h-btn-danger px-3 py-2"
            >
              {busyAction === 'unload-all' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Power className="h-3.5 w-3.5" />
              )}
              Unload all
            </button>
          )}
          <button
            onClick={() => runAction('refresh', onRefresh)}
            className="h-btn h-btn-secondary px-3 py-2"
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

      {/* Unified Memory Budget Strip */}
      <section className="h-panel p-4 space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <h2 className="text-[13px] font-semibold">Unified memory</h2>
            {system?.gpu?.gtt_total_gb ? (
              <span className="font-mono text-[12px] tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                GTT {system.gpu.gtt_used_gb.toFixed(1)} / {system.gpu.gtt_total_gb.toFixed(0)} GiB
              </span>
            ) : null}
          </div>
          <div className="font-mono text-[13px] tabular-nums">
            <span className="font-semibold">{usedRam.toFixed(1)} GiB</span>
            <span style={{ color: 'var(--ink-muted)' }}> used · </span>
            <span style={{ color: 'var(--status-ok-text)' }}>{availRam.toFixed(1)} GiB</span>
            <span style={{ color: 'var(--ink-muted)' }}> free / {totalRam.toFixed(0)} GiB</span>
          </div>
        </div>

        <div
          className="flex h-2.5 w-full overflow-hidden rounded-full gap-0.5"
          style={{ backgroundColor: 'var(--bg-elevated)' }}
        >
          {gpuSegments.map((seg) => (
            <div
              key={seg.id}
              title={`${seg.label}: ${seg.gb.toFixed(1)} GiB`}
              className="h-full transition-all duration-300"
              style={{
                width: `${Math.min(100, Math.max(1.5, (seg.gb / totalRam) * 100))}%`,
                backgroundColor: 'var(--accent)',
              }}
            />
          ))}
          {osOtherGb > 0.4 && (
            <div
              title={`OS, NPU & page cache: ${osOtherGb.toFixed(1)} GiB`}
              className="h-full transition-all duration-300"
              style={{
                width: `${Math.min(100, (osOtherGb / totalRam) * 100)}%`,
                backgroundColor: 'var(--ink-muted)',
                opacity: 0.45,
              }}
            />
          )}
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[12px] font-mono tabular-nums">
          {gpuSegments.map((seg) => (
            <span key={seg.id} className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: 'var(--accent)' }} />
              <span>{seg.label}</span>
              <span style={{ color: 'var(--ink-muted)' }}>{seg.gb.toFixed(1)} GiB</span>
            </span>
          ))}
          <span className="inline-flex items-center gap-1.5" style={{ color: 'var(--ink-secondary)' }}>
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: 'var(--ink-muted)', opacity: 0.6 }}
            />
            OS, NPU & cache {osOtherGb.toFixed(1)} GiB
          </span>
        </div>
      </section>

      {/* Filter Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          className="inline-flex rounded-md border p-0.5"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
        >
          {(
            [
              ['all', 'All'],
              ['gpu', 'GPU fleet'],
              ['npu', 'NPU & Vision'],
              ['ready', 'Resident'],
            ] as const
          ).map(([id, label]) => {
            const active = fleetFilter === id;
            return (
              <button
                key={id}
                onClick={() => setFleetFilter(id)}
                className="rounded-[4px] px-3 py-1.5 text-[13px] font-medium transition-colors cursor-pointer"
                style={{
                  backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                  color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                }}
              >
                {label}
              </button>
            );
          })}
        </div>

        <div className="relative w-full sm:w-64">
          <Search
            className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5"
            style={{ color: 'var(--ink-muted)' }}
          />
          <input
            value={fleetSearch}
            onChange={(e) => setFleetSearch(e.target.value)}
            aria-label="Filter models or aliases"
            placeholder="Filter models or aliases..."
            className="h-input w-full pl-8 pr-3 py-1.5"
          />
        </div>
      </div>

      {/* Primary GPU Inference Fleet */}
      {gpuModels.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-[14px] font-semibold">GPU inference fleet</h2>
            <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
              {gpuModels.length} configured
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {gpuModels.map((m) => {
              const isBusy =
                m.state === 'loading' ||
                m.state === 'evicting' ||
                m.state === 'compacting' ||
                m.state === 'unloading';
              const isReady = m.state === 'ready';
              const isErr = m.state === 'error';

              return (
                <article
                  key={m.id}
                  className="h-panel p-4 flex flex-col justify-between gap-4 transition-colors"
                  style={{
                    borderColor: isReady
                      ? 'var(--accent-border)'
                      : isBusy
                        ? 'var(--border-strong)'
                        : 'var(--border-subtle)',
                  }}
                >
                  <div className="space-y-3">
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span
                            className="h-2 w-2 rounded-full shrink-0"
                            style={{
                              backgroundColor: isReady
                                ? 'var(--status-ok)'
                                : isBusy
                                  ? 'var(--accent)'
                                  : isErr
                                    ? 'var(--status-err)'
                                    : 'var(--ink-muted)',
                            }}
                          />
                          <h3 className="truncate text-[15px] font-semibold">
                            {m.display_name || m.id}
                          </h3>
                        </div>
                        <div
                          className="mt-1 flex flex-wrap items-center gap-2 font-mono text-[12px]"
                          style={{ color: 'var(--ink-muted)' }}
                        >
                          <span>{m.id}</span>
                          <span>·</span>
                          <span>{fmtCtx(m.context_length)} ctx</span>
                          {m.quant_profile && (
                            <>
                              <span>·</span>
                              <span>{m.quant_profile}</span>
                            </>
                          )}
                          {m.ple_mode && (
                            <>
                              <span>·</span>
                              <span>PLE {m.ple_mode}</span>
                            </>
                          )}
                        </div>
                      </div>

                      <span
                        className="shrink-0 rounded-md border px-2 py-0.5 font-mono text-[12px]"
                        style={{
                          backgroundColor: isReady
                            ? 'var(--status-ok-soft)'
                            : isBusy
                              ? 'var(--accent-soft)'
                              : isErr
                                ? 'var(--status-err-soft)'
                                : 'var(--bg-elevated)',
                          borderColor: isReady
                            ? 'var(--status-ok-border)'
                            : isBusy
                              ? 'var(--accent-border)'
                              : isErr
                                ? 'var(--status-err-border)'
                                : 'var(--border-subtle)',
                          color: isReady
                            ? 'var(--status-ok-text)'
                            : isBusy
                              ? 'var(--accent-text)'
                              : isErr
                                ? 'var(--status-err-text)'
                                : 'var(--ink-secondary)',
                        }}
                      >
                        {isReady ? 'Ready' : isBusy ? `${m.load_pct}%` : isErr ? 'Error' : 'Standby'}
                      </span>
                    </div>

                    {isBusy && (
                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-[12px]">
                          <span style={{ color: 'var(--accent-text)' }}>
                            {m.load_stage || 'Transitioning...'}
                          </span>
                          <span className="font-mono tabular-nums" style={{ color: 'var(--ink-secondary)' }}>
                            {m.load_pct}%
                          </span>
                        </div>
                        <div
                          className="h-1.5 w-full overflow-hidden rounded-full"
                          style={{ backgroundColor: 'var(--bg-elevated)' }}
                        >
                          <div
                            className="h-full rounded-full animate-pulse-bar transition-all duration-300"
                            style={{
                              width: `${Math.max(8, m.load_pct)}%`,
                              backgroundColor: 'var(--accent)',
                            }}
                          />
                        </div>
                      </div>
                    )}

                    {isErr && m.last_error && (
                      <div
                        className="flex items-start gap-2 rounded-md border p-2.5 text-[12px]"
                        style={{
                          backgroundColor: 'var(--status-err-soft)',
                          borderColor: 'var(--status-err-border)',
                          color: 'var(--status-err-text)',
                        }}
                      >
                        <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                        <span className="line-clamp-2">{m.last_error}</span>
                      </div>
                    )}

                    {/* Dense hairline metric strip */}
                    <div
                      className="grid grid-cols-3 divide-x rounded-md border py-2 font-mono text-[12px] tabular-nums"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                      }}
                    >
                      <div className="px-3">
                        <div style={{ color: 'var(--ink-muted)' }}>Memory</div>
                        <div className="mt-0.5 font-medium">
                          {isReady && m.rss_gb > 0.05
                            ? `${m.rss_gb.toFixed(1)} GiB`
                            : `~${m.estimated_ram_gb.toFixed(0)} GiB`}
                        </div>
                      </div>
                      <div className="px-3" style={{ borderColor: 'var(--border-subtle)' }}>
                        <div style={{ color: 'var(--ink-muted)' }}>Throughput</div>
                        <div className="mt-0.5 font-medium">
                          {m.decode_tps && m.decode_tps > 0 ? (
                            <span style={{ color: 'var(--accent-text)' }}>
                              {m.decode_tps.toFixed(1)} tok/s
                            </span>
                          ) : (
                            `${m.total_requests} req`
                          )}
                        </div>
                      </div>
                      <div className="px-3" style={{ borderColor: 'var(--border-subtle)' }}>
                        <div style={{ color: 'var(--ink-muted)' }}>Lifecycle</div>
                        <div className="mt-0.5 font-medium">
                          {m.pinned
                            ? 'Pinned'
                            : m.ttl_remaining_s >= 0
                              ? `${m.ttl_remaining_s}s TTL`
                              : m.pid > 0
                                ? `PID ${m.pid}`
                                : m.ttl_seconds > 0
                                  ? `${m.ttl_seconds}s TTL`
                                  : 'Sticky'}
                        </div>
                      </div>
                    </div>

                    {m.aliases.length > 0 && (
                      <div
                        className="text-[12px] font-mono truncate"
                        style={{ color: 'var(--ink-muted)' }}
                        title={m.aliases.join(', ')}
                      >
                        Aliases: {m.aliases.slice(0, 6).join(', ')}
                        {m.aliases.length > 6 ? ` +${m.aliases.length - 6}` : ''}
                      </div>
                    )}
                  </div>

                  {/* Actions */}
                  <div
                    className="flex items-center justify-between gap-2 pt-3 border-t"
                    style={{ borderColor: 'var(--border-subtle)' }}
                  >
                    <div className="flex items-center gap-2">
                      {hubMode && !isReady && !isBusy && (
                        <button
                          onClick={() => runAction(`load-${m.id}`, () => onLoadModel(m.id))}
                          className="h-btn h-btn-primary px-3 py-1.5"
                        >
                          <Play className="h-3.5 w-3.5" />
                          Load
                        </button>
                      )}
                      {hubMode && (isReady || isBusy) && (
                        <button
                          onClick={() => runAction(`unload-${m.id}`, () => onUnloadModel(m.id))}
                          className="h-btn h-btn-secondary px-3 py-1.5"
                        >
                          <Power className="h-3.5 w-3.5" />
                          Unload
                        </button>
                      )}
                      {hubMode && (
                        <button
                          onClick={() => runAction(`pin-${m.id}`, () => onTogglePin(m))}
                          aria-label={m.pinned ? `Unpin ${m.id}` : `Pin ${m.id}`}
                          title={m.pinned ? 'Unpin model' : 'Pin model (protect from LRU eviction)'}
                          className="h-btn h-btn-secondary p-1.5"
                          style={
                            m.pinned
                              ? {
                                  backgroundColor: 'var(--accent-soft)',
                                  borderColor: 'var(--accent-border)',
                                  color: 'var(--accent-text)',
                                }
                              : undefined
                          }
                        >
                          {m.pinned ? <Pin className="h-3.5 w-3.5" /> : <PinOff className="h-3.5 w-3.5" />}
                        </button>
                      )}
                    </div>

                    {isChatCapable(m) && (
                      <button
                        onClick={() => onChatWithModel(m.id)}
                        className="h-btn h-btn-secondary px-3 py-1.5"
                      >
                        <MessageSquare className="h-3.5 w-3.5" />
                        Open in Chat
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {/* Compact NPU & Vision Sidecars Table */}
      {sidecarModels.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-[14px] font-semibold">NPU & Vision sidecars</h2>
            <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
              {system?.npu?.fclk_mhz ? `XDNA2 FCLK ${system.npu.fclk_mhz} MHz` : `${sidecarModels.length} active`}
            </span>
          </div>

          <div className="h-panel overflow-x-auto">
            <table className="w-full text-left border-collapse text-[13px]">
              <thead>
                <tr
                  className="border-b text-[12px]"
                  style={{
                    borderColor: 'var(--border-subtle)',
                    color: 'var(--ink-muted)',
                    backgroundColor: 'var(--bg-elevated)',
                  }}
                >
                  <th className="py-2.5 px-4 font-medium">Model</th>
                  <th className="py-2.5 px-4 font-medium">Engine</th>
                  <th className="py-2.5 px-4 font-medium">Endpoint</th>
                  <th className="py-2.5 px-4 font-medium">State</th>
                  <th className="py-2.5 px-4 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                {sidecarModels.map((m) => {
                  const isMirage = m.id.includes('mirage');
                  const st = npuStates[m.id];
                  const isLoaded = isMirage ? true : st ? st.loaded : true;
                  const isLazy = !isMirage && st ? st.lazy : false;
                  const ttl = st?.ttl_sec ?? 0;

                  return (
                    <tr
                      key={m.id}
                      className="transition-colors hover:bg-[var(--bg-hover)]"
                      style={{ borderColor: 'var(--border-subtle)' }}
                    >
                      <td className="py-2.5 px-4 font-medium font-mono text-[13px]">
                        <div className="flex items-center gap-2">
                          <span
                            className="h-2 w-2 rounded-full shrink-0"
                            style={{
                              backgroundColor: isLoaded ? 'var(--status-ok)' : 'var(--ink-muted)',
                            }}
                          />
                          <span>{m.id}</span>
                        </div>
                      </td>
                      <td className="py-2.5 px-4 text-[12.5px]" style={{ color: 'var(--ink-secondary)' }}>
                        {isMirage ? 'HIP GPU' : 'XDNA2 NPU'}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                        {npuEndpointFor(m.id)}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[12px] tabular-nums">
                        {isLoaded ? (
                          <span style={{ color: 'var(--status-ok-text)' }}>
                            Loaded{ttl > 0 ? ` · ${ttl}s TTL` : ' · Pinned'}
                          </span>
                        ) : (
                          <span style={{ color: 'var(--ink-muted)' }}>
                            {isLazy ? `Standby · ${ttl}s TTL` : 'Standby'}
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-4 text-right">
                        {isChatCapable(m) ? (
                          <button
                            onClick={() => onChatWithModel(m.id)}
                            className="h-btn h-btn-ghost px-2.5 py-1 text-[12px]"
                          >
                            Chat
                          </button>
                        ) : (
                          <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                            On demand
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Virtual Routes Overview */}
      {hubMode && routes.length > 0 && (
        <section className="space-y-2.5">
          <div className="flex items-center gap-2">
            <GitBranch className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
            <h2 className="text-[14px] font-semibold">Virtual routes</h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {routes.map((r) => (
              <div key={r.name} className="h-panel px-3.5 py-2.5 space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[13px] font-semibold">{r.name}</span>
                  <span
                    className="rounded px-1.5 py-0.5 font-mono text-[11px]"
                    style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--ink-secondary)' }}
                  >
                    {r.strategy === 'round_robin' ? 'round-robin' : 'fallback'}
                  </span>
                </div>
                <div className="font-mono text-[12px] truncate" style={{ color: 'var(--ink-muted)' }}>
                  {r.targets.join(' → ')}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* External Services / Proxies */}
      {proxyModels.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[14px] font-semibold">External services &amp; remote pools</h2>
            {hubMode && (
              <button
                onClick={() =>
                  runAction(
                    'probe-pools',
                    async () => {
                      const res = await heliosApi.probeRemoteNodes();
                      setRemotePools(res.snapshot.remote_pools || []);
                    },
                    'Probed remote worker pools.'
                  )
                }
                disabled={busyAction !== null}
                className="h-btn h-btn-ghost px-2.5 py-1 text-[12px]"
              >
                {busyAction === 'probe-pools' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Activity className="h-3.5 w-3.5" />
                )}
                Probe nodes
              </button>
            )}
          </div>
          <div className="h-panel divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
            {proxyModels.map((m) => {
              const pool = remotePools.find((p) => p.model_id === m.id);
              const nodes = pool?.nodes || [];
              const healthyN = nodes.filter((n) => n.healthy).length;
              return (
                <div key={m.id} className="px-4 py-3 space-y-2 text-[13px]">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5">
                      <ExternalLink className="h-4 w-4" style={{ color: 'var(--ink-muted)' }} />
                      <span className="font-medium">{m.display_name || m.id}</span>
                      <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                        proxy · ~{m.estimated_ram_gb.toFixed(0)} GiB
                        {nodes.length > 1 ? ` · ${nodes.length} nodes` : ''}
                      </span>
                    </div>
                    <span
                      className="font-mono text-[12px]"
                      style={{
                        color:
                          nodes.length === 0
                            ? 'var(--ink-secondary)'
                            : healthyN === nodes.length
                              ? 'var(--status-ok-text)'
                              : 'var(--status-err-text)',
                      }}
                    >
                      {nodes.length > 0 ? `${healthyN}/${nodes.length} healthy` : 'Evicts via /free hook'}
                    </span>
                  </div>
                  {nodes.length > 0 && (
                    <div className="flex flex-wrap gap-2 pl-6">
                      {nodes.map((n) => (
                        <span
                          key={n.url}
                          className="inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11.5px]"
                          style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                        >
                          <span
                            className="h-1.5 w-1.5 rounded-full"
                            style={{ backgroundColor: n.healthy ? 'var(--status-ok)' : 'var(--status-err)' }}
                          />
                          <span>{n.url}</span>
                          {n.latency_ms >= 0 && (
                            <span style={{ color: 'var(--ink-muted)' }}>{n.latency_ms.toFixed(0)}ms</span>
                          )}
                          {n.cooldown_remaining_s > 0 && (
                            <span style={{ color: 'var(--status-err-text)' }}>cd {n.cooldown_remaining_s}s</span>
                          )}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {filtered.length === 0 && (
        <div
          className="h-panel p-10 text-center text-[13px]"
          style={{ color: 'var(--ink-muted)' }}
        >
          No models match this filter. Adjust the filter or add a profile in Registry.
        </div>
      )}
    </div>
  );
};
