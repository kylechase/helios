import React, { useEffect, useRef, useState } from 'react';
import {
  Cpu,
  Layers,
  LogIn,
  LogOut,
  MessageSquare,
  Moon,
  Search,
  ShieldCheck,
  Sliders,
  Sparkles,
  Sun,
  Terminal,
  UserCircle,
} from 'lucide-react';
import type { AuthStatus, ManagedModel, SystemTelemetry, WorkspaceTab } from '../types/helios';

interface AppShellProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenPalette: () => void;
  connected: boolean;
  system: SystemTelemetry | null;
  models: ManagedModel[];
  authStatus?: AuthStatus | null;
  onRequestLogin?: () => void;
  onLogout?: () => void;
  children: React.ReactNode;
}

interface NavItem {
  id: WorkspaceTab;
  label: string;
  shortLabel: string;
  icon: React.ComponentType<{ className?: string; style?: React.CSSProperties }>;
  group: 'Workspace' | 'Fleet' | 'Operations';
}

const NAV_ITEMS: NavItem[] = [
  { id: 'playground', label: 'Chat', shortLabel: 'Chat', icon: MessageSquare, group: 'Workspace' },
  { id: 'studio', label: 'Studio', shortLabel: 'Studio', icon: Sparkles, group: 'Workspace' },
  { id: 'models', label: 'Models', shortLabel: 'Models', icon: Layers, group: 'Fleet' },
  { id: 'registry', label: 'Registry', shortLabel: 'Config', icon: Sliders, group: 'Fleet' },
  { id: 'diagnostics', label: 'Diagnostics', shortLabel: 'Ops', icon: Terminal, group: 'Operations' },
  { id: 'access', label: 'Access & Logs', shortLabel: 'Access', icon: ShieldCheck, group: 'Operations' },
];

const NAV_GROUPS: ('Workspace' | 'Fleet' | 'Operations')[] = ['Workspace', 'Fleet', 'Operations'];

export const AppShell: React.FC<AppShellProps> = ({
  activeTab,
  onSelectTab,
  onOpenPalette,
  connected,
  system,
  models,
  authStatus,
  onRequestLogin,
  onLogout,
  children,
}) => {
  const [lightMode, setLightMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem('helios_theme') === 'light';
    } catch {
      return false;
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle('light', lightMode);
    document.documentElement.classList.toggle('dark', !lightMode);
    try {
      localStorage.setItem('helios_theme', lightMode ? 'light' : 'dark');
    } catch {
      // ignore storage errors
    }
  }, [lightMode]);

  const gpuReadyCount = models.filter((m) => m.runner !== 'npu' && m.state === 'ready').length;
  const loadingCount = models.filter(
    (m) => m.state === 'loading' || m.state === 'evicting' || m.state === 'compacting'
  ).length;

  const backendLabel =
    system?.backend === 'hip'
      ? 'ROCm HIP'
      : system?.backend === 'sycl'
        ? 'oneAPI SYCL'
        : 'Local runtime';

  const memPct = system?.memory?.total_gb
    ? Math.min(100, Math.round((system.memory.used_gb / system.memory.total_gb) * 100))
    : 0;

  const activeNav = NAV_ITEMS.find((n) => n.id === activeTab);
  const mainRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (mainRef.current) {
      mainRef.current.scrollTop = 0;
    }
  }, [activeTab]);

  return (
    <div
      className="fixed inset-0 flex h-[100dvh] w-full overflow-hidden"
      style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink)' }}
    >
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>

      {/* Desktop Sidebar */}
      <aside
        aria-label="Primary navigation"
        className="hidden md:flex w-56 shrink-0 flex-col border-r"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
      >
        {/* Brand */}
        <div
          className="flex items-center justify-between px-4 py-3.5 border-b"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <span
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-strong)',
              }}
              aria-hidden="true"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="7" stroke="var(--accent)" strokeWidth="2.2" />
                <circle cx="12" cy="12" r="2.4" fill="var(--accent)" />
              </svg>
            </span>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <span className="text-[14px] font-semibold tracking-tight">Helios</span>
                <span
                  className="rounded px-1.5 py-0.5 font-mono text-[12px] font-medium"
                  style={{
                    backgroundColor: 'var(--bg-elevated)',
                    color: 'var(--ink-secondary)',
                  }}
                >
                  {system?.hub_mode ? 'Hub' : 'Node'}
                </span>
              </div>
              <div className="text-[12px] truncate" style={{ color: 'var(--ink-muted)' }}>
                {backendLabel}
              </div>
            </div>
          </div>

          <button
            onClick={() => setLightMode((v) => !v)}
            aria-label={lightMode ? 'Switch to dark theme' : 'Switch to light theme'}
            title={lightMode ? 'Dark theme' : 'Light theme'}
            className="h-btn h-btn-ghost p-1.5"
          >
            {lightMode ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
          </button>
        </div>

        {/* Command Palette Trigger */}
        <div className="px-3 pt-3 pb-1.5">
          <button
            onClick={onOpenPalette}
            aria-label="Open command palette"
            className="h-btn h-btn-secondary w-full justify-between px-2.5 py-2 text-[13px]"
            style={{ color: 'var(--ink-secondary)' }}
          >
            <span className="flex items-center gap-2">
              <Search className="h-3.5 w-3.5" style={{ color: 'var(--ink-muted)' }} />
              <span>Search</span>
            </span>
            <kbd
              className="rounded px-1.5 py-0.5 font-mono text-[12px]"
              style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink-muted)' }}
            >
              ⌘K
            </kbd>
          </button>
        </div>

        {/* Grouped Nav Links */}
        <nav className="flex-1 px-3 py-3 overflow-y-auto space-y-4">
          {NAV_GROUPS.map((group) => (
            <div key={group} className="space-y-0.5">
              <div
                className="px-2.5 pb-1 text-[12px] font-medium"
                style={{ color: 'var(--ink-muted)' }}
              >
                {group}
              </div>
              {NAV_ITEMS.filter((i) => i.group === group).map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => onSelectTab(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className="relative flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-[13.5px] transition-colors cursor-pointer"
                    style={{
                      backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                      color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                      fontWeight: active ? 600 : 500,
                    }}
                  >
                    {active && (
                      <span
                        className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] rounded-full"
                        style={{ backgroundColor: 'var(--accent)' }}
                        aria-hidden="true"
                      />
                    )}
                    <Icon
                      className="h-4 w-4 shrink-0"
                      style={{ color: active ? 'var(--accent-text)' : 'var(--ink-muted)' }}
                    />
                    <span className="flex-1 truncate">{item.label}</span>
                    {item.id === 'models' && loadingCount > 0 && (
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: 'var(--accent)' }}
                        title="Model transitioning"
                      />
                    )}
                    {item.id === 'models' && loadingCount === 0 && gpuReadyCount > 0 && (
                      <span
                        className="font-mono text-[12px] tabular-nums"
                        style={{ color: 'var(--ink-muted)' }}
                      >
                        {gpuReadyCount}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        {/* Hardware Status Footer */}
        <div
          className="border-t p-3.5 space-y-2.5"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          {authStatus?.authenticated && authStatus.user ? (
            <div
              className="flex items-center justify-between gap-1.5 rounded-md border px-2 py-1.5 text-[12px]"
              style={{
                backgroundColor: activeTab === 'account' ? 'var(--accent-soft)' : 'var(--bg-elevated)',
                borderColor: activeTab === 'account' ? 'var(--accent-border)' : 'var(--border-subtle)',
              }}
            >
              <button
                type="button"
                onClick={() => onSelectTab('account')}
                className="flex items-center gap-2 min-w-0 flex-1 text-left cursor-pointer"
                title="Manage your credentials & API tokens"
              >
                <UserCircle
                  className="h-4 w-4 shrink-0"
                  style={{ color: activeTab === 'account' ? 'var(--accent-text)' : 'var(--ink-secondary)' }}
                />
                <div className="min-w-0">
                  <div className="truncate font-medium">
                    {authStatus.user.display_name || authStatus.user.username}
                  </div>
                  <div className="font-mono text-[12px]" style={{ color: 'var(--accent-text)' }}>
                    Account &amp; Keys
                  </div>
                </div>
              </button>
              {onLogout && (
                <button
                  onClick={onLogout}
                  title="Sign out"
                  aria-label="Sign out"
                  className="h-btn h-btn-ghost p-1 shrink-0"
                >
                  <LogOut className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          ) : (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onSelectTab('account')}
                className="h-btn h-btn-secondary flex-1 justify-start px-2.5 py-1.5 text-[12px]"
                style={
                  activeTab === 'account'
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent-text)',
                      }
                    : undefined
                }
                title="Manage user credentials & API tokens"
              >
                <UserCircle className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">Account &amp; Keys</span>
              </button>
              {authStatus?.has_admin_with_password && onRequestLogin && (
                <button
                  type="button"
                  onClick={onRequestLogin}
                  title="Sign in"
                  aria-label="Sign in"
                  className="h-btn h-btn-secondary p-1.5 shrink-0"
                >
                  <LogIn className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          )}

          <div className="flex items-center justify-between text-[12px]">
            <span className="flex items-center gap-1.5" style={{ color: 'var(--ink-secondary)' }}>
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: connected ? 'var(--status-ok)' : 'var(--status-err)' }}
              />
              {connected ? 'Connected' : 'Reconnecting'}
            </span>
            <span className="font-mono tabular-nums" style={{ color: 'var(--ink-muted)' }}>
              {system?.hostname || 'localhost'}
            </span>
          </div>

          {system && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[12px]">
                <span className="flex items-center gap-1.5" style={{ color: 'var(--ink-muted)' }}>
                  <Cpu className="h-3.5 w-3.5" />
                  Memory
                </span>
                <span className="font-mono tabular-nums" style={{ color: 'var(--ink)' }}>
                  {system.memory.used_gb.toFixed(1)} / {system.memory.total_gb.toFixed(0)} GiB
                </span>
              </div>
              <div
                className="h-1.5 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: 'var(--bg-elevated)' }}
              >
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${memPct}%`,
                    backgroundColor:
                      memPct > 88
                        ? 'var(--status-err)'
                        : memPct > 72
                          ? 'var(--accent)'
                          : 'var(--ink-secondary)',
                  }}
                />
              </div>
              <div
                className="flex items-center justify-between font-mono text-[12px] tabular-nums"
                style={{ color: 'var(--ink-muted)' }}
              >
                <span>CPU {system.cpu.percent.toFixed(0)}%</span>
                <span>
                  {system.gpu.temp_c > 0 ? `${system.gpu.temp_c.toFixed(0)}°C` : `${memPct}%`}
                </span>
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex flex-1 flex-col min-w-0 min-h-0 overflow-hidden">
        {/* Mobile Header */}
        <header
          className="flex md:hidden shrink-0 items-center justify-between border-b px-3 py-2 pt-[max(0.5rem,env(safe-area-inset-top))]"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
        >
          <div className="flex items-center gap-2 min-w-0">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <circle cx="12" cy="12" r="7" stroke="var(--accent)" strokeWidth="2.2" />
              <circle cx="12" cy="12" r="2.4" fill="var(--accent)" />
            </svg>
            <span className="font-semibold text-[14px] tracking-tight">Helios</span>
            {activeTab === 'account' ? (
              <span className="text-[13px] truncate" style={{ color: 'var(--ink-muted)' }}>
                / Account
              </span>
            ) : (
              activeNav && (
                <span className="text-[13px] truncate" style={{ color: 'var(--ink-muted)' }}>
                  / {activeNav.label}
                </span>
              )
            )}
          </div>
          <div className="flex items-center gap-1">
            <button
              onClick={() => onSelectTab('account')}
              aria-label="Account and API tokens"
              title="Account & API Tokens"
              className="h-btn h-btn-ghost p-2"
              style={activeTab === 'account' ? { color: 'var(--accent-text)' } : undefined}
            >
              <UserCircle className="h-4 w-4" />
            </button>
            <button
              onClick={onOpenPalette}
              aria-label="Open command palette"
              className="h-btn h-btn-ghost p-2"
            >
              <Search className="h-4 w-4" />
            </button>
            <button
              onClick={() => setLightMode((v) => !v)}
              aria-label={lightMode ? 'Switch to dark theme' : 'Switch to light theme'}
              className="h-btn h-btn-ghost p-2"
            >
              {lightMode ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main
          ref={mainRef}
          id="main-content"
          className={`flex-1 min-h-0 ${
            activeTab === 'playground' ? 'overflow-hidden flex flex-col' : 'overflow-y-auto'
          }`}
        >
          {children}
        </main>

        {/* Mobile Bottom Tab Bar (labeled, ergonomic thumb targets) */}
        <nav
          aria-label="Mobile navigation"
          className="flex md:hidden shrink-0 items-center justify-around border-t px-1 pt-1.5 pb-[max(0.45rem,env(safe-area-inset-bottom))]"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onSelectTab(item.id)}
                aria-current={active ? 'page' : undefined}
                aria-label={item.label}
                className="relative flex flex-1 flex-col items-center gap-0.5 rounded-md py-1 text-[12px] font-medium whitespace-nowrap transition-colors"
                style={{ color: active ? 'var(--accent-text)' : 'var(--ink-muted)' }}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute top-0 left-1/2 -translate-x-1/2 h-[2px] w-6 rounded-full"
                    style={{ backgroundColor: 'var(--accent)' }}
                  />
                )}
                <Icon className="h-4 w-4" />
                <span>{item.shortLabel}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </div>
  );
};
