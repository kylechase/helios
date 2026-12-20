import React, { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, Loader2, Lock, RotateCcw } from 'lucide-react';
import { AppShell } from './components/AppShell';
import { CommandPalette } from './components/CommandPalette';
import { useHeliosEvents } from './hooks/useHeliosEvents';
import { heliosApi } from './lib/api';
import { AccessPage } from './pages/AccessPage';
import { AccountPage } from './pages/AccountPage';
import { Diagnostics } from './pages/Diagnostics';
import { ModelsPage } from './pages/ModelsPage';
import { Playground } from './pages/Playground';
import { Registry } from './pages/Registry';
import { Studio } from './pages/Studio';
import type { AuthStatus, ManagedModel, WorkspaceTab } from './types/helios';

const TAB_TO_HASH: Record<WorkspaceTab, string> = {
  models: 'models',
  playground: 'chat',
  studio: 'studio',
  registry: 'registry',
  diagnostics: 'diagnostics',
  access: 'access',
  account: 'account',
};

const HASH_TO_TAB: Record<string, WorkspaceTab> = {
  models: 'models',
  chat: 'playground',
  playground: 'playground',
  studio: 'studio',
  registry: 'registry',
  diagnostics: 'diagnostics',
  access: 'access',
  account: 'account',
};

function readTabFromHash(): WorkspaceTab {
  if (typeof window === 'undefined') return 'models';
  const slug = window.location.hash.replace(/^#\/?/, '').trim().toLowerCase();
  return HASH_TO_TAB[slug] ?? 'models';
}

interface BoundaryProps {
  resetKey: string;
  children: React.ReactNode;
}
interface BoundaryState {
  error: Error | null;
}

class WorkspaceErrorBoundary extends React.Component<BoundaryProps, BoundaryState> {
  state: BoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): BoundaryState {
    return { error };
  }

  componentDidUpdate(prevProps: BoundaryProps) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) {
      return (
        <div className="mx-auto max-w-[640px] px-4 sm:px-6 py-12">
          <div className="h-panel p-6 space-y-3">
            <div className="flex items-center gap-2 text-[15px] font-semibold" style={{ color: 'var(--status-err-text)' }}>
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>View encountered a rendering error</span>
            </div>
            <p className="font-mono text-[12px] break-words" style={{ color: 'var(--ink-secondary)' }}>
              {this.state.error.message || 'Unexpected UI state'}
            </p>
            <div>
              <button
                type="button"
                onClick={() => this.setState({ error: null })}
                className="h-btn h-btn-secondary px-3 py-1.5"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Retry view
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export const App: React.FC = () => {
  const [authStatus, setAuthStatus] = useState<AuthStatus | null>(null);
  const [authLoaded, setAuthLoaded] = useState(false);
  const [showLoginModal, setShowLoginModal] = useState(false);
  const [loginUsername, setLoginUsername] = useState('');
  const [loginPassword, setLoginPassword] = useState('');
  const [loginError, setLoginError] = useState<string | null>(null);
  const [loginBusy, setLoginBusy] = useState(false);

  const refreshAuthStatus = useCallback(async () => {
    try {
      const st = await heliosApi.getAuthStatus();
      setAuthStatus(st);
    } catch {
      // Fallback for older backends without /api/auth/status
      setAuthStatus(null);
    } finally {
      setAuthLoaded(true);
    }
  }, []);

  useEffect(() => {
    void refreshAuthStatus();
  }, [refreshAuthStatus]);

  const authBlocked = Boolean(authStatus?.require_ui_auth && !authStatus.authenticated);
  const eventsEnabled = authLoaded && !authBlocked;

  const { connected, system, models, logs, history, refreshNow, clearLogsLocal } = useHeliosEvents(eventsEnabled);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(readTabFromHash);
  const [chatModel, setChatModel] = useState<string>('');
  const [paletteOpen, setPaletteOpen] = useState(false);

  // Sync workspace tab with URL hash so reload and back/forward preserve location
  useEffect(() => {
    const onHashChange = () => setActiveTab(readTabFromHash());
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const navigateTab = useCallback((tab: WorkspaceTab) => {
    setActiveTab(tab);
    const nextHash = `#${TAB_TO_HASH[tab]}`;
    if (window.location.hash !== nextHash) {
      window.history.pushState(null, '', nextHash);
    }
  }, []);

  // Global Cmd/Ctrl+K shortcut for Command Palette + Escape to dismiss Login modal
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && showLoginModal) {
        e.preventDefault();
        setShowLoginModal(false);
        return;
      }
      if (authBlocked) return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [authBlocked, showLoginModal]);

  const handleLoginSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoginError(null);
    setLoginBusy(true);
    try {
      const res = await heliosApi.login(loginUsername.trim(), loginPassword);
      setAuthStatus(res.status);
      setLoginPassword('');
      setShowLoginModal(false);
    } catch (err) {
      setLoginError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoginBusy(false);
    }
  };

  const handleLogout = async () => {
    await heliosApi.logout();
    await refreshAuthStatus();
  };

  const handleLoad = async (id: string) => {
    await heliosApi.loadModel(id, false);
  };
  const handleUnload = async (id: string) => {
    await heliosApi.unloadModel(id, false);
  };
  const handleTogglePin = async (m: ManagedModel) => {
    await heliosApi.pinModel(m.id, { pinned: !m.pinned });
  };
  const handleChatWith = (id: string) => {
    setChatModel(id);
    navigateTab('playground');
  };
  const handleUnloadAll = async () => {
    await heliosApi.unloadAll(false);
  };
  const handleCompact = async () => {
    await heliosApi.compactMemory();
  };

  if (!authLoaded) {
    return (
      <div
        className="fixed inset-0 flex items-center justify-center gap-2 text-[13px]"
        style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink-muted)' }}
      >
        <Loader2 className="h-4 w-4 animate-spin" style={{ color: 'var(--accent)' }} />
        Connecting to Helios...
      </div>
    );
  }

  if (authBlocked) {
    return (
      <div
        className="fixed inset-0 flex items-center justify-center p-4"
        style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink)' }}
      >
        <form onSubmit={handleLoginSubmit} className="h-panel w-full max-w-sm p-6 space-y-4">
          <div className="flex items-center gap-2.5">
            <span
              className="flex h-8 w-8 items-center justify-center rounded-md border"
              style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-strong)' }}
            >
              <Lock className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
            </span>
            <div>
              <h1 className="text-[16px] font-semibold tracking-tight">Sign in to Helios</h1>
              <p className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                Enter your account credentials to continue
              </p>
            </div>
          </div>

          {loginError && (
            <div
              role="alert"
              className="rounded-md border px-3 py-2 text-[12.5px]"
              style={{
                backgroundColor: 'var(--status-err-soft)',
                borderColor: 'var(--status-err-border)',
                color: 'var(--status-err-text)',
              }}
            >
              {loginError}
            </div>
          )}

          <label className="block space-y-1">
            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Username</span>
            <input
              required
              autoFocus
              autoComplete="username"
              value={loginUsername}
              onChange={(e) => setLoginUsername(e.target.value)}
              className="h-input w-full px-3 py-2"
            />
          </label>

          <label className="block space-y-1">
            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Password</span>
            <input
              required
              type="password"
              autoComplete="current-password"
              value={loginPassword}
              onChange={(e) => setLoginPassword(e.target.value)}
              className="h-input w-full px-3 py-2"
            />
          </label>

          <button disabled={loginBusy} type="submit" className="h-btn h-btn-primary w-full py-2.5">
            {loginBusy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Sign In
          </button>
        </form>
      </div>
    );
  }

  const handleSelectTab = (tab: WorkspaceTab) => {
    if (tab === 'playground') {
      // Clear explicit override so opening Chat from navigation defaults to the currently loaded model
      setChatModel('');
    }
    navigateTab(tab);
  };

  return (
    <AppShell
      activeTab={activeTab}
      onSelectTab={handleSelectTab}
      onOpenPalette={() => setPaletteOpen(true)}
      connected={connected}
      system={system}
      models={models}
      authStatus={authStatus}
      onRequestLogin={() => {
        setLoginError(null);
        setShowLoginModal(true);
      }}
      onLogout={handleLogout}
    >
      <WorkspaceErrorBoundary resetKey={activeTab}>
      {activeTab === 'models' && (
        <ModelsPage
          system={system}
          models={models}
          onLoadModel={handleLoad}
          onUnloadModel={handleUnload}
          onTogglePin={handleTogglePin}
          onChatWithModel={handleChatWith}
          onUnloadAll={handleUnloadAll}
          onRefresh={refreshNow}
        />
      )}
      {activeTab === 'playground' && (
        <Playground
          models={models}
          initialModel={chatModel}
          onModelSelected={setChatModel}
        />
      )}
      {activeTab === 'studio' && <Studio models={models} />}
      {activeTab === 'account' && (
        <AccountPage
          authStatus={authStatus}
          onAuthStatusChanged={refreshAuthStatus}
          onRequestLogin={() => {
            setLoginError(null);
            setShowLoginModal(true);
          }}
          onLogout={handleLogout}
          onOpenAccess={() => navigateTab('access')}
        />
      )}
      {activeTab === 'access' && (
        <AccessPage
          authStatus={authStatus}
          onAuthStatusChanged={refreshAuthStatus}
          onOpenAccount={() => navigateTab('account')}
        />
      )}
      {activeTab === 'registry' && (
        <Registry hubMode={!!system?.hub_mode} onConfigSaved={refreshNow} />
      )}
      {activeTab === 'diagnostics' && (
        <Diagnostics
          system={system}
          models={models}
          logs={logs}
          history={history}
          onUnloadAll={handleUnloadAll}
          onCompact={handleCompact}
          onRefresh={refreshNow}
          onClearLogs={clearLogsLocal}
        />
      )}
      </WorkspaceErrorBoundary>

      {showLoginModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="helios-login-modal-title"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-xs"
          onClick={() => setShowLoginModal(false)}
        >
          <form
            onSubmit={handleLoginSubmit}
            onClick={(e) => e.stopPropagation()}
            className="h-panel w-full max-w-sm p-5 space-y-4"
          >
            <h2 id="helios-login-modal-title" className="text-[15px] font-semibold">Sign in to Helios</h2>
            {loginError && (
              <div
                className="rounded-md border px-3 py-2 text-[12.5px]"
                style={{
                  backgroundColor: 'var(--status-err-soft)',
                  borderColor: 'var(--status-err-border)',
                  color: 'var(--status-err-text)',
                }}
              >
                {loginError}
              </div>
            )}
            <label className="block space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Username</span>
              <input
                required
                autoFocus
                value={loginUsername}
                onChange={(e) => setLoginUsername(e.target.value)}
                className="h-input w-full px-3 py-2"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Password</span>
              <input
                required
                type="password"
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
                className="h-input w-full px-3 py-2"
              />
            </label>
            <div className="flex justify-end gap-2">
              <button type="button" onClick={() => setShowLoginModal(false)} className="h-btn h-btn-secondary px-3 py-1.5">
                Cancel
              </button>
              <button disabled={loginBusy} type="submit" className="h-btn h-btn-primary px-3.5 py-1.5">
                {loginBusy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Sign In
              </button>
            </div>
          </form>
        </div>
      )}

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        models={models}
        hubMode={!!system?.hub_mode}
        onNavigate={handleSelectTab}
        onLoadModel={handleLoad}
        onUnloadModel={handleUnload}
        onChatWithModel={handleChatWith}
        onUnloadAll={handleUnloadAll}
        onCompact={handleCompact}
      />
    </AppShell>
  );
};

export default App;
