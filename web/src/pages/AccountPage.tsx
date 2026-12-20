import React, { useCallback, useEffect, useState } from 'react';
import {
  Check,
  Copy,
  KeyRound,
  Loader2,
  Lock,
  LogIn,
  LogOut,
  Plus,
  RefreshCw,
  ShieldAlert,
  Trash2,
  UserCircle,
  X,
} from 'lucide-react';
import {
  getActiveApiToken,
  heliosApi,
  setActiveApiToken,
} from '../lib/api';
import type { ApiTokenRecord, AuthStatus, UserRecord } from '../types/helios';

interface AccountPageProps {
  authStatus: AuthStatus | null;
  onAuthStatusChanged: () => Promise<void>;
  onRequestLogin: () => void;
  onLogout: () => Promise<void>;
  onOpenAccess?: () => void;
}

function fmtNum(n: number): string {
  if (!Number.isFinite(n)) return '0';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}k`;
  return n.toLocaleString();
}

function fmtTime(ms: number): string {
  if (!ms) return 'Never';
  try {
    return new Date(ms).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return String(ms);
  }
}

export const AccountPage: React.FC<AccountPageProps> = ({
  authStatus,
  onAuthStatusChanged,
  onRequestLogin,
  onLogout,
  onOpenAccess,
}) => {
  const isSignedIn = Boolean(authStatus?.authenticated && authStatus.user);

  const [loading, setLoading] = useState(false);
  const [activeUser, setActiveUser] = useState<UserRecord | null>(null);
  const [lanUsers, setLanUsers] = useState<UserRecord[]>([]);
  const [selectedLanUserId, setSelectedLanUserId] = useState('');
  const [toast, setToast] = useState<{ kind: 'ok' | 'err'; msg: string } | null>(null);

  // Credentials form
  const [username, setUsername] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [notes, setNotes] = useState('');
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [savingCreds, setSavingCreds] = useState(false);

  // Token creation & one-time secret display
  const [tokenName, setTokenName] = useState('');
  const [tokenDays, setTokenDays] = useState('');
  const [tokenRpm, setTokenRpm] = useState('');
  const [tokenTpm, setTokenTpm] = useState('');
  const [tokenModels, setTokenModels] = useState('');
  const [creatingToken, setCreatingToken] = useState(false);
  const [createdSecret, setCreatedSecret] = useState<{
    username: string;
    tokenName: string;
    plaintext: string;
  } | null>(null);
  const [copiedSecret, setCopiedSecret] = useState(false);

  // Browser active Playground / Studio API token
  const [activeTokenInput, setActiveTokenInput] = useState(getActiveApiToken);

  const notify = (kind: 'ok' | 'err', msg: string) => {
    setToast({ kind, msg });
    window.setTimeout(() => setToast((cur) => (cur?.msg === msg ? null : cur)), 4000);
  };

  const syncFormFromUser = (u: UserRecord | null) => {
    setUsername(u?.username || '');
    setDisplayName(u?.display_name || '');
    setNotes(u?.notes || '');
    setCurrentPassword('');
    setNewPassword('');
    setConfirmPassword('');
  };

  const loadAccount = useCallback(async () => {
    setLoading(true);
    try {
      if (isSignedIn) {
        const res = await heliosApi.getMe();
        setActiveUser(res.user);
        syncFormFromUser(res.user);
      } else {
        const res = await heliosApi.getUsers();
        const list = res.users || [];
        setLanUsers(list);
        const target =
          list.find((u) => u.id === selectedLanUserId) || list[0] || null;
        setSelectedLanUserId(target?.id || '');
        setActiveUser(target);
        syncFormFromUser(target);
      }
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [isSignedIn, selectedLanUserId]);

  useEffect(() => {
    void loadAccount();
  }, [loadAccount]);

  const handleSelectLanUser = (uid: string) => {
    setSelectedLanUserId(uid);
    const found = lanUsers.find((u) => u.id === uid) || null;
    setActiveUser(found);
    syncFormFromUser(found);
    setCreatedSecret(null);
  };

  const handleSaveCredentials = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeUser) return;
    if (newPassword && newPassword !== confirmPassword) {
      notify('err', 'New password and confirmation do not match.');
      return;
    }
    if (newPassword && newPassword.length < 4) {
      notify('err', 'New password must be at least 4 characters.');
      return;
    }

    setSavingCreds(true);
    try {
      if (isSignedIn) {
        const res = await heliosApi.updateMe({
          username: username.trim(),
          display_name: displayName.trim(),
          notes,
          current_password: currentPassword || undefined,
          new_password: newPassword || undefined,
        });
        setActiveUser(res.user);
        syncFormFromUser(res.user);
        await onAuthStatusChanged();
      } else {
        const res = await heliosApi.updateUser(activeUser.id, {
          username: username.trim(),
          display_name: displayName.trim(),
          notes,
          password: newPassword || undefined,
        });
        setActiveUser(res.user);
        syncFormFromUser(res.user);
        await Promise.all([loadAccount(), onAuthStatusChanged()]);
      }
      notify('ok', newPassword ? 'Credentials and password updated.' : 'Profile credentials updated.');
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingCreds(false);
    }
  };

  const handleCreateToken = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeUser) return;
    const label = tokenName.trim() || `Token ${(activeUser.tokens?.length || 0) + 1}`;
    const expires_in_days = Number(tokenDays) > 0 ? Number(tokenDays) : undefined;
    const rpm_limit = Number(tokenRpm) > 0 ? Number(tokenRpm) : undefined;
    const tpm_limit = Number(tokenTpm) > 0 ? Number(tokenTpm) : undefined;
    const allowed_models = tokenModels
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const payload = {
      name: label,
      expires_in_days,
      rpm_limit,
      tpm_limit,
      allowed_models: allowed_models.length > 0 ? allowed_models : undefined,
    };
    setCreatingToken(true);
    try {
      const res = isSignedIn
        ? await heliosApi.createMyToken(payload)
        : await heliosApi.createUserToken(activeUser.id, payload);
      setCreatedSecret({
        username: activeUser.username,
        tokenName: res.token.name,
        plaintext: res.plaintext_token,
      });
      setCopiedSecret(false);
      setTokenName('');
      setTokenDays('');
      setTokenRpm('');
      setTokenTpm('');
      setTokenModels('');
      await loadAccount();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingToken(false);
    }
  };

  const handleToggleToken = async (t: ApiTokenRecord) => {
    if (!activeUser) return;
    try {
      if (isSignedIn) {
        await heliosApi.toggleMyToken(t.id, !t.enabled);
      } else {
        await heliosApi.toggleUserToken(activeUser.id, t.id, !t.enabled);
      }
      notify('ok', `${t.enabled ? 'Revoked' : 'Re-enabled'} token '${t.name}'`);
      await loadAccount();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteToken = async (t: ApiTokenRecord) => {
    if (!activeUser) return;
    if (!window.confirm(`Permanently delete API token '${t.name}' (${t.prefix})?`)) return;
    try {
      if (isSignedIn) {
        await heliosApi.deleteMyToken(t.id);
      } else {
        await heliosApi.deleteUserToken(activeUser.id, t.id);
      }
      notify('ok', `Deleted token '${t.name}'`);
      await loadAccount();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    }
  };

  const dailyPct =
    activeUser && activeUser.quota.daily_token_limit > 0
      ? Math.min(100, Math.round((activeUser.usage.daily_tokens / activeUser.quota.daily_token_limit) * 100))
      : 0;
  const monthlyPct =
    activeUser && activeUser.quota.monthly_token_limit > 0
      ? Math.min(100, Math.round((activeUser.usage.monthly_tokens / activeUser.quota.monthly_token_limit) * 100))
      : 0;

  return (
    <div className="mx-auto max-w-[1120px] px-4 sm:px-6 py-5 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight">Account & API Tokens</h1>
          <p className="text-[13px]" style={{ color: 'var(--ink-muted)' }}>
            Manage your login credentials, personal API keys, and token usage.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!isSignedIn && lanUsers.length > 0 && (
            <select
              value={selectedLanUserId}
              onChange={(e) => handleSelectLanUser(e.target.value)}
              aria-label="Select user account"
              className="h-input px-2.5 py-1.5"
            >
              {lanUsers.map((u) => (
                <option key={u.id} value={u.id}>
                  {u.display_name || u.username} (@{u.username})
                </option>
              ))}
            </select>
          )}
          <button onClick={() => void loadAccount()} className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]">
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          {isSignedIn ? (
            <button onClick={() => void onLogout()} className="h-btn h-btn-secondary px-3 py-1.5 text-[12.5px]">
              <LogOut className="h-3.5 w-3.5" /> Sign Out
            </button>
          ) : authStatus?.has_admin_with_password ? (
            <button onClick={onRequestLogin} className="h-btn h-btn-primary px-3 py-1.5 text-[12.5px]">
              <LogIn className="h-3.5 w-3.5" /> Sign In
            </button>
          ) : null}
        </div>
      </div>

      {/* Toast */}
      {toast && (
        <div
          role="status"
          className="flex items-center justify-between rounded-[10px] border px-3.5 py-2.5 text-[13px]"
          style={
            toast.kind === 'ok'
              ? {
                  backgroundColor: 'var(--status-ok-soft)',
                  borderColor: 'var(--status-ok-border)',
                  color: 'var(--status-ok-text)',
                }
              : {
                  backgroundColor: 'var(--status-err-soft)',
                  borderColor: 'var(--status-err-border)',
                  color: 'var(--status-err-text)',
                }
          }
        >
          <span>{toast.msg}</span>
          <button onClick={() => setToast(null)} className="h-btn h-btn-ghost p-0.5">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* One-time Created Token Secret Banner */}
      {createdSecret && (
        <div
          className="rounded-[10px] border p-4 space-y-2.5"
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
          }}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="space-y-0.5">
              <div className="flex items-center gap-2 text-[13.5px] font-semibold" style={{ color: 'var(--accent-text)' }}>
                <KeyRound className="h-4 w-4" />
                New API Token Created ({createdSecret.tokenName})
              </div>
              <p className="text-[12.5px]" style={{ color: 'var(--ink-secondary)' }}>
                Copy this secret now — Helios stores only a SHA-256 hash and will never show it again.
              </p>
            </div>
            <button onClick={() => setCreatedSecret(null)} className="h-btn h-btn-ghost p-1" aria-label="Dismiss">
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <code
              className="flex-1 min-w-0 break-all rounded-md border px-3 py-2 font-mono text-[12.5px]"
              style={{ backgroundColor: 'var(--code-bg)', borderColor: 'var(--border-strong)', color: 'var(--ink)' }}
            >
              {createdSecret.plaintext}
            </code>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard.writeText(createdSecret.plaintext);
                setCopiedSecret(true);
              }}
              className="h-btn h-btn-primary px-3 py-2 text-[12.5px]"
            >
              {copiedSecret ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
              {copiedSecret ? 'Copied' : 'Copy token'}
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveApiToken(createdSecret.plaintext);
                setActiveTokenInput(createdSecret.plaintext);
                notify('ok', 'Set as active browser Playground / Studio API token');
              }}
              className="h-btn h-btn-secondary px-3 py-2 text-[12.5px]"
            >
              Use in Playground
            </button>
          </div>
          <div className="font-mono text-[12px] break-all" style={{ color: 'var(--ink-muted)' }}>
            curl {window.location.origin}/v1/chat/completions -H &quot;Authorization: Bearer {createdSecret.plaintext}&quot; ...
          </div>
        </div>
      )}

      {/* Empty state if no user exists yet */}
      {!activeUser ? (
        <div className="h-panel p-10 text-center space-y-3">
          <UserCircle className="h-9 w-9 mx-auto" style={{ color: 'var(--ink-muted)' }} />
          <div className="text-[15px] font-medium">
            {loading ? 'Loading account...' : 'No user account selected'}
          </div>
          <p className="text-[13px] max-w-md mx-auto" style={{ color: 'var(--ink-muted)' }}>
            Create a user in Access &amp; Logs first, or sign in to manage your personal credentials and API tokens.
          </p>
          <div className="flex justify-center gap-2">
            {authStatus?.has_admin_with_password && (
              <button onClick={onRequestLogin} className="h-btn h-btn-primary px-3.5 py-2">
                <LogIn className="h-4 w-4" /> Sign In
              </button>
            )}
            {onOpenAccess && (
              <button onClick={onOpenAccess} className="h-btn h-btn-secondary px-3.5 py-2">
                Go to Access &amp; Logs
              </button>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-5">
          {/* Usage & Quotas Overview */}
          <div className="h-panel overflow-hidden">
            <div
              className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x"
              style={{ borderColor: 'var(--border-subtle)' }}
            >
              {[
                { label: 'Total Requests', value: fmtNum(activeUser.usage.total_requests) },
                { label: 'Prompt Tokens', value: fmtNum(activeUser.usage.prompt_tokens) },
                { label: 'Completion Tokens', value: fmtNum(activeUser.usage.completion_tokens) },
                { label: 'Total Tokens', value: fmtNum(activeUser.usage.total_tokens), accent: true },
              ].map((k) => (
                <div key={k.label} className="px-3.5 py-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                    {k.label}
                  </div>
                  <div
                    className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums"
                    style={{ color: k.accent ? 'var(--accent-text)' : 'var(--ink)' }}
                  >
                    {k.value}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {(activeUser.quota.daily_token_limit > 0 ||
            activeUser.quota.monthly_token_limit > 0 ||
            activeUser.quota.total_token_limit > 0) && (
            <div className="h-panel p-4 flex flex-wrap gap-5 text-[12px] font-mono">
              {activeUser.quota.daily_token_limit > 0 && (
                <div className="min-w-[200px] flex-1 space-y-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--ink-muted)' }}>Daily quota</span>
                    <span>
                      {fmtNum(activeUser.usage.daily_tokens)} / {fmtNum(activeUser.quota.daily_token_limit)} ({dailyPct}%)
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                    <div
                      className="h-full"
                      style={{
                        width: `${dailyPct}%`,
                        backgroundColor: dailyPct >= 95 ? 'var(--status-err)' : 'var(--accent)',
                      }}
                    />
                  </div>
                </div>
              )}
              {activeUser.quota.monthly_token_limit > 0 && (
                <div className="min-w-[200px] flex-1 space-y-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--ink-muted)' }}>Monthly quota</span>
                    <span>
                      {fmtNum(activeUser.usage.monthly_tokens)} / {fmtNum(activeUser.quota.monthly_token_limit)} ({monthlyPct}%)
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                    <div
                      className="h-full"
                      style={{
                        width: `${monthlyPct}%`,
                        backgroundColor: monthlyPct >= 95 ? 'var(--status-err)' : 'var(--accent)',
                      }}
                    />
                  </div>
                </div>
              )}
              {activeUser.quota.total_token_limit > 0 && (
                <div className="min-w-[200px] flex-1 space-y-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--ink-muted)' }}>Lifetime quota</span>
                    <span>
                      {fmtNum(activeUser.usage.total_tokens)} / {fmtNum(activeUser.quota.total_token_limit)}
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Profile & Credentials + Browser Token Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
            <form onSubmit={handleSaveCredentials} className="lg:col-span-7 h-panel p-5 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Lock className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                  <h2 className="text-[15px] font-semibold">Profile &amp; Credentials</h2>
                </div>
                <span
                  className="rounded px-1.5 py-0.5 font-mono text-[12px] uppercase font-medium"
                  style={
                    activeUser.role === 'admin'
                      ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-text)' }
                      : { backgroundColor: 'var(--bg-elevated)', color: 'var(--ink-secondary)' }
                  }
                >
                  {activeUser.role}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Username</span>
                  <input
                    required
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    className="h-input w-full px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Display name</span>
                  <input
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                    className="h-input w-full px-2.5 py-1.5"
                  />
                </label>
                <label className="sm:col-span-2 space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Notes</span>
                  <input
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Optional profile notes"
                    className="h-input w-full px-2.5 py-1.5"
                  />
                </label>
              </div>

              <div className="border-t pt-3 space-y-3" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[12.5px] font-medium">
                  {activeUser.has_password ? 'Change Password' : 'Set Password'}
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {isSignedIn && activeUser.has_password && (
                    <label className="sm:col-span-2 space-y-1">
                      <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                        Current password (required to change password)
                      </span>
                      <input
                        type="password"
                        autoComplete="current-password"
                        value={currentPassword}
                        onChange={(e) => setCurrentPassword(e.target.value)}
                        placeholder="Enter current password"
                        className="h-input w-full px-2.5 py-1.5"
                      />
                    </label>
                  )}
                  <label className="space-y-1">
                    <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>New password</span>
                    <input
                      type="password"
                      autoComplete="new-password"
                      value={newPassword}
                      onChange={(e) => setNewPassword(e.target.value)}
                      placeholder="Leave blank to keep unchanged"
                      className="h-input w-full px-2.5 py-1.5"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Confirm new password</span>
                    <input
                      type="password"
                      autoComplete="new-password"
                      value={confirmPassword}
                      onChange={(e) => setConfirmPassword(e.target.value)}
                      placeholder="Repeat new password"
                      className="h-input w-full px-2.5 py-1.5"
                    />
                  </label>
                </div>
              </div>

              <div className="flex justify-end">
                <button disabled={savingCreds} type="submit" className="h-btn h-btn-primary px-4 py-2">
                  {savingCreds && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  Save Credentials
                </button>
              </div>
            </form>

            {/* Browser Playground / Studio Active Token */}
            <div className="lg:col-span-5 h-panel p-5 space-y-3.5">
              <div className="flex items-center gap-2">
                <ShieldAlert className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                <h2 className="text-[15px] font-semibold">Playground &amp; Studio API Token</h2>
              </div>
              <p className="text-[12.5px] leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                Optionally store one of your <code>hls_...</code> tokens in this browser so Chat Playground and Studio calls are attributed directly to that token. Leave empty to use your signed-in session.
              </p>
              <div className="flex gap-2">
                <input
                  type="password"
                  value={activeTokenInput}
                  onChange={(e) => setActiveTokenInput(e.target.value)}
                  placeholder="hls_..."
                  className="h-input flex-1 px-2.5 py-1.5 font-mono"
                />
                <button
                  type="button"
                  onClick={() => {
                    setActiveApiToken(activeTokenInput.trim());
                    notify('ok', activeTokenInput.trim() ? 'Saved active Playground token' : 'Cleared Playground token');
                  }}
                  className="h-btn h-btn-primary px-3 py-1.5"
                >
                  Save
                </button>
                {activeTokenInput && (
                  <button
                    type="button"
                    onClick={() => {
                      setActiveTokenInput('');
                      setActiveApiToken('');
                      notify('ok', 'Cleared Playground token');
                    }}
                    className="h-btn h-btn-secondary px-3 py-1.5"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* Personal API Tokens */}
          <div className="h-panel p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <KeyRound className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                <h2 className="text-[15px] font-semibold">
                  API Tokens for @{activeUser.username} ({activeUser.tokens.length})
                </h2>
              </div>

              <form onSubmit={handleCreateToken} className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={tokenName}
                  onChange={(e) => setTokenName(e.target.value)}
                  placeholder="Token label (e.g. Claude Code)"
                  className="h-input px-2.5 py-1.5 text-[12.5px] w-44"
                />
                <input
                  type="text"
                  value={tokenModels}
                  onChange={(e) => setTokenModels(e.target.value)}
                  placeholder="Models (blank = all)"
                  title="Optional comma-separated model allowlist (supports * wildcard)"
                  className="h-input px-2.5 py-1.5 text-[12.5px] font-mono w-40"
                />
                <input
                  type="number"
                  min="0"
                  value={tokenRpm}
                  onChange={(e) => setTokenRpm(e.target.value)}
                  placeholder="RPM"
                  title="Optional requests/min limit (blank = inherit user)"
                  className="h-input px-2.5 py-1.5 text-[12.5px] font-mono w-20"
                />
                <input
                  type="number"
                  min="0"
                  value={tokenTpm}
                  onChange={(e) => setTokenTpm(e.target.value)}
                  placeholder="TPM"
                  title="Optional tokens/min limit (blank = inherit user)"
                  className="h-input px-2.5 py-1.5 text-[12.5px] font-mono w-24"
                />
                <input
                  type="number"
                  min="0"
                  value={tokenDays}
                  onChange={(e) => setTokenDays(e.target.value)}
                  placeholder="Days"
                  title="Optional expiry in days (blank = never)"
                  className="h-input px-2.5 py-1.5 text-[12.5px] font-mono w-20"
                />
                <button disabled={creatingToken} type="submit" className="h-btn h-btn-primary px-3 py-1.5 text-[12.5px]">
                  {creatingToken ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
                  Generate Token
                </button>
              </form>
            </div>

            {activeUser.tokens.length === 0 ? (
              <div className="text-[13px] py-4" style={{ color: 'var(--ink-muted)' }}>
                No API tokens issued yet. Generate a token above to authenticate OpenAI (<code>Authorization: Bearer hls_...</code>) or Anthropic (<code>x-api-key: hls_...</code>) clients.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[12.5px]">
                  <thead>
                    <tr
                      className="border-b text-[12px] font-mono uppercase"
                      style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-muted)' }}
                    >
                      <th className="py-2 pr-3">Name</th>
                      <th className="py-2 pr-3">Prefix</th>
                      <th className="py-2 pr-3">Scope / Limits</th>
                      <th className="py-2 pr-3">Status</th>
                      <th className="py-2 pr-3 text-right">Requests</th>
                      <th className="py-2 pr-3 text-right">Tokens (in / out)</th>
                      <th className="py-2 pr-3">Last Used</th>
                      <th className="py-2 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
                    {activeUser.tokens.map((t) => {
                      const expired = t.expires_at_ms > 0 && Date.now() > t.expires_at_ms;
                      const scopeParts = [
                        t.allowed_models && t.allowed_models.length > 0 ? t.allowed_models.join(', ') : 'All models',
                        t.rpm_limit ? `${t.rpm_limit} RPM` : '',
                        t.tpm_limit ? `${fmtNum(t.tpm_limit)} TPM` : '',
                      ].filter(Boolean);
                      return (
                        <tr key={t.id}>
                          <td className="py-2.5 pr-3 font-medium">{t.name}</td>
                          <td className="py-2.5 pr-3 font-mono text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                            {t.prefix}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                            {scopeParts.join(' · ')}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-[12px]">
                            {expired ? (
                              <span style={{ color: 'var(--status-err-text)' }}>Expired</span>
                            ) : t.enabled ? (
                              <span style={{ color: 'var(--status-ok-text)' }}>Active</span>
                            ) : (
                              <span style={{ color: 'var(--status-err-text)' }}>Revoked</span>
                            )}
                          </td>
                          <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                            {fmtNum(t.total_requests)}
                          </td>
                          <td className="py-2.5 pr-3 text-right font-mono tabular-nums" style={{ color: 'var(--ink-secondary)' }}>
                            {fmtNum(t.prompt_tokens)} / {fmtNum(t.completion_tokens)}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                            {fmtTime(t.last_used_ms)}
                          </td>
                          <td className="py-2.5 text-right space-x-1.5 whitespace-nowrap">
                            <button
                              type="button"
                              onClick={() => void handleToggleToken(t)}
                              className="h-btn h-btn-secondary px-2 py-1 text-[12px]"
                            >
                              {t.enabled ? 'Revoke' : 'Enable'}
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleDeleteToken(t)}
                              className="h-btn h-btn-danger px-2 py-1 text-[12px]"
                              aria-label={`Delete token ${t.name}`}
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
