import React, { useEffect, useState } from 'react';
import {
  Cpu,
  Layers,
  MessageSquare,
  Moon,
  Search,
  Sliders,
  Sparkles,
  Sun,
  Terminal,
  Zap,
} from 'lucide-react';
import type { ManagedModel, SystemTelemetry, WorkspaceTab } from '../types/helios';

interface AppShellProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenPalette: () => void;
  connected: boolean;
  system: SystemTelemetry | null;
  models: ManagedModel[];
  children: React.ReactNode;
}

const NAV_ITEMS: { id: WorkspaceTab; label: string; sub: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'models', label: 'Models', sub: 'Fleet & Hot-Swap Manager', icon: Layers },
  { id: 'playground', label: 'Chat Playground', sub: 'Streaming, Vision & Think', icon: MessageSquare },
  { id: 'studio', label: 'NPU & Media Studio', sub: 'Flux2, ASR, TTS, Mirage', icon: Sparkles },
  { id: 'registry', label: 'Registry & Config', sub: 'Scanner, Profiles & YAML', icon: Sliders },
  { id: 'diagnostics', label: 'Console & Diagnostics', sub: 'Telemetry, Logs & System', icon: Terminal },
];

export const AppShell: React.FC<AppShellProps> = ({
  activeTab,
  onSelectTab,
  onOpenPalette,
  connected,
  system,
  models,
  children,
}) => {
  const [lightMode, setLightMode] = useState<boolean>(() => {
    try { return localStorage.getItem('helios_theme') === 'light'; } catch { return false; }
  });

  useEffect(() => {
    document.documentElement.classList.toggle('light', lightMode);
    document.documentElement.classList.toggle('dark', !lightMode);
    try { localStorage.setItem('helios_theme', lightMode ? 'light' : 'dark'); } catch {}
  }, [lightMode]);

  const readyCount = models.filter((m) => m.state === 'ready').length;
  const loadingCount = models.filter((m) => m.state === 'loading' || m.state === 'evicting' || m.state === 'compacting').length;
  const backendLabel =
    system?.backend === 'hip'
      ? 'AMD ROCm HIP'
      : system?.backend === 'sycl'
        ? 'Intel oneAPI SYCL'
        : 'Helios Runtime';

  const memPct = system?.memory?.total_gb
    ? Math.min(100, Math.round((system.memory.used_gb / system.memory.total_gb) * 100))
    : 0;

  return (
    <div className="fixed inset-0 flex h-[100dvh] w-full overflow-hidden bg-[#07090e] text-slate-100">
      {/* Sidebar */}
      <aside className="hidden md:flex w-64 shrink-0 flex-col border-r border-white/[0.07] bg-[#0a0d15]/95 backdrop-blur-xl">
        {/* Brand Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-white/[0.06]">
          <div className="flex items-center gap-3">
            <div className="relative flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500/20 via-cyan-500/15 to-amber-500/20 border border-sky-400/30 shadow-[0_0_24px_rgba(56,189,248,0.18)]">
              <Zap className="h-4 w-4 text-sky-400" />
            </div>
            <div>
              <div className="flex items-center gap-1.5">
                <span className="text-[15px] font-semibold tracking-tight text-white">Helios</span>
                <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-300 border border-sky-500/25">
                  {system?.hub_mode ? 'HUB' : 'NODE'}
                </span>
              </div>
              <p className="text-[11px] text-slate-400 truncate max-w-[120px]">{backendLabel}</p>
            </div>
          </div>
          <button
            onClick={() => setLightMode((v) => !v)}
            title={lightMode ? 'Switch to dark theme' : 'Switch to light theme'}
            className="rounded-lg border border-white/[0.08] bg-white/[0.03] p-1.5 text-slate-400 hover:text-amber-300 transition"
          >
            {lightMode ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
          </button>
        </div>

        {/* Cmd+K Search Trigger */}
        <div className="px-3.5 pt-3.5 pb-2">
          <button
            onClick={onOpenPalette}
            className="group flex w-full items-center justify-between rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-2 text-xs text-slate-400 hover:border-sky-400/35 hover:bg-white/[0.05] hover:text-slate-200 transition"
          >
            <span className="flex items-center gap-2">
              <Search className="h-3.5 w-3.5 text-slate-500 group-hover:text-sky-400 transition" />
              Quick actions...
            </span>
            <kbd className="rounded bg-white/[0.07] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
              ⌘K
            </kbd>
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex-1 space-y-1 px-3 py-2 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onSelectTab(item.id)}
                className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                  active
                    ? 'bg-gradient-to-r from-sky-500/18 to-sky-500/5 text-white border border-sky-400/25 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                    : 'text-slate-400 border border-transparent hover:bg-white/[0.04] hover:text-slate-200'
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 transition ${
                    active ? 'text-sky-400' : 'text-slate-500 group-hover:text-slate-300'
                  }`}
                />
                <div className="min-w-0 flex-1">
                  <div className="text-[13px] font-medium leading-tight">{item.label}</div>
                  <div className="text-[11px] text-slate-500 truncate">{item.sub}</div>
                </div>
                {item.id === 'models' && loadingCount > 0 && (
                  <span className="h-2 w-2 rounded-full bg-amber-400 animate-ping" />
                )}
              </button>
            );
          })}
        </nav>

        {/* Bottom Hardware Footer */}
        <div className="border-t border-white/[0.06] p-4 space-y-3 bg-black/20">
          <div className="flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1.5 text-slate-400">
              <span
                className={`h-2 w-2 rounded-full ${
                  connected ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-rose-500 animate-pulse'
                }`}
              />
              {connected ? 'Live SSE Stream' : 'Reconnecting...'}
            </span>
            <span className="font-mono text-slate-400 tabular-nums">
              {readyCount}/{models.length} ready
            </span>
          </div>

          {system && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span className="flex items-center gap-1">
                  <Cpu className="h-3 w-3 text-sky-400" />
                  Unified RAM
                </span>
                <span className="font-mono text-slate-200 tabular-nums">
                  {system.memory.used_gb.toFixed(1)} / {system.memory.total_gb.toFixed(0)} GiB
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${
                    memPct > 88 ? 'bg-rose-400' : memPct > 72 ? 'bg-amber-400' : 'bg-sky-400'
                  }`}
                  style={{ width: `${memPct}%` }}
                />
              </div>
              <div className="flex items-center justify-between text-[10px] text-slate-500 font-mono">
                <span className="truncate max-w-[130px]">{system.hostname || 'localhost'}</span>
                <span>{system.gpu.temp_c > 0 ? `${system.gpu.temp_c.toFixed(0)}°C` : `CPU ${system.cpu.percent.toFixed(0)}%`}</span>
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Mobile Top Nav + Main Content */}
      <div className="flex flex-1 flex-col min-w-0 min-h-0 overflow-hidden">
        {/* Compact mobile nav bar */}
        <header className="flex md:hidden shrink-0 items-center justify-between border-b border-white/[0.07] bg-[#0a0d15] px-3 py-2 pt-[max(0.5rem,env(safe-area-inset-top))]">
          <div className="flex items-center gap-2">
            <Zap className="h-4 w-4 text-sky-400" />
            <span className="font-semibold text-sm">Helios</span>
          </div>
          <div className="flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  onClick={() => onSelectTab(item.id)}
                  className={`rounded-lg p-2 ${
                    activeTab === item.id ? 'bg-sky-500/20 text-sky-300' : 'text-slate-400'
                  }`}
                  title={item.label}
                >
                  <Icon className="h-4 w-4" />
                </button>
              );
            })}
            <button onClick={onOpenPalette} className="rounded-lg p-2 text-slate-400">
              <Search className="h-4 w-4" />
            </button>
          </div>
        </header>

        <main className={`flex-1 min-h-0 ${activeTab === 'playground' ? 'overflow-hidden flex flex-col' : 'overflow-y-auto'}`}>
          {children}
        </main>
      </div>
    </div>
  );
};
