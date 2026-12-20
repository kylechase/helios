import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FileSearch,
  Flag,
  KeyRound,
  Loader2,
  Lock,
  RefreshCw,
  RotateCcw,
  Search,
  Settings,
  Shield,
  Trash2,
  UserPlus,
  Users,
  X,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import type {
  AuditLogEntryDetail,
  AuditLogEntrySummary,
  AuditLogsResponse,
  AuthStatus,
  ReviewStatus,
  UserRecord,
} from '../types/helios';

type AccessSubTab = 'review' | 'users' | 'settings';

interface AccessPageProps {
  authStatus: AuthStatus | null;
  onAuthStatusChanged: () => Promise<void>;
  onOpenAccount?: () => void;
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
      second: '2-digit',
    });
  } catch {
    return String(ms);
  }
}

function reviewBadgeStyle(status: ReviewStatus): React.CSSProperties {
  if (status === 'approved') {
    return {
      backgroundColor: 'var(--status-ok-soft)',
      borderColor: 'var(--status-ok-border)',
      color: 'var(--status-ok-text)',
    };
  }
  if (status === 'flagged') {
    return {
      backgroundColor: 'var(--status-err-soft)',
      borderColor: 'var(--status-err-border)',
      color: 'var(--status-err-text)',
    };
  }
  return {
    backgroundColor: 'var(--bg-elevated)',
    borderColor: 'var(--border-subtle)',
    color: 'var(--ink-muted)',
  };
}

export const AccessPage: React.FC<AccessPageProps> = ({
  authStatus,
  onAuthStatusChanged,
  onOpenAccount,
}) => {
  const isAdmin = !authStatus?.require_ui_auth || authStatus.user?.role === 'admin';
  const [subTab, setSubTab] = useState<AccessSubTab>('review');
  const [toast, setToast] = useState<{ kind: 'ok' | 'err'; msg: string } | null>(null);

  // If non-admin, keep on prompt review
  useEffect(() => {
    if (!isAdmin && subTab !== 'review') setSubTab('review');
  }, [isAdmin, subTab]);

  // ---- Users (admin directory) state ----
  const [users, setUsers] = useState<UserRecord[]>([]);
  const [usersLoading, setUsersLoading] = useState(false);
  const [showNewUser, setShowNewUser] = useState(false);
  const [newUserForm, setNewUserForm] = useState({
    username: '',
    display_name: '',
    role: 'user' as 'admin' | 'user',
    password: '',
    daily_limit: '',
    monthly_limit: '',
    total_limit: '',
    rpm_limit: '',
    tpm_limit: '',
    allowed_models: '',
    notes: '',
  });
  const [editingUserId, setEditingUserId] = useState<string | null>(null);
  const [editUserForm, setEditUserForm] = useState({
    username: '',
    display_name: '',
    role: 'user' as 'admin' | 'user',
    password: '',
    daily_limit: '',
    monthly_limit: '',
    total_limit: '',
    rpm_limit: '',
    tpm_limit: '',
    allowed_models: '',
    notes: '',
  });

  // ---- Prompt Review / Audit state ----
  const [auditData, setAuditData] = useState<AuditLogsResponse | null>(null);
  const [auditLoading, setAuditLoading] = useState(false);
  const [filterUserId, setFilterUserId] = useState('');
  const [filterModel, setFilterModel] = useState('');
  const [filterReview, setFilterReview] = useState<'all' | ReviewStatus>('all');
  const [filterStatus, setFilterStatus] = useState<'all' | 'ok' | 'error'>('all');
  const [filterQuery, setFilterQuery] = useState('');
  const [pageOffset, setPageOffset] = useState(0);
  const PAGE_LIMIT = 40;

  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<AuditLogEntryDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [reviewNoteDraft, setReviewNoteDraft] = useState('');
  const [savingReview, setSavingReview] = useState(false);
  const [showReasoning, setShowReasoning] = useState(false);
  const [copiedField, setCopiedField] = useState<string | null>(null);

  // ---- Settings state ----
  const [settingsDraft, setSettingsDraft] = useState({
    require_api_auth: false,
    require_ui_auth: false,
    log_prompts: true,
    log_max_entries: 2000,
    log_max_body_chars: 65536,
    log_max_file_mb: 50,
    log_max_backups: 5,
    log_retention_days: 30,
  });
  const [savingSettings, setSavingSettings] = useState(false);
  const [rotatingLogs, setRotatingLogs] = useState(false);

  const notify = (kind: 'ok' | 'err', msg: string) => {
    setToast({ kind, msg });
    window.setTimeout(() => setToast((cur) => (cur?.msg === msg ? null : cur)), 4000);
  };

  useEffect(() => {
    if (!authStatus) return;
    setSettingsDraft({
      require_api_auth: authStatus.require_api_auth,
      require_ui_auth: authStatus.require_ui_auth,
      log_prompts: authStatus.log_prompts,
      log_max_entries: authStatus.log_max_entries,
      log_max_body_chars: authStatus.log_max_body_chars,
      log_max_file_mb: authStatus.log_max_file_mb ?? 50,
      log_max_backups: authStatus.log_max_backups ?? 5,
      log_retention_days: authStatus.log_retention_days ?? 30,
    });
  }, [authStatus]);

  const loadUsers = useCallback(async () => {
    setUsersLoading(true);
    try {
      const res = await heliosApi.getUsers();
      setUsers(res.users || []);
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    } finally {
      setUsersLoading(false);
    }
  }, []);

  const loadAudit = useCallback(async (offsetOverride?: number) => {
    setAuditLoading(true);
    try {
      const res = await heliosApi.getAuditLogs({
        user_id: filterUserId || undefined,
        model: filterModel || undefined,
        review_status: filterReview,
        status: filterStatus,
        q: filterQuery.trim() || undefined,
        limit: PAGE_LIMIT,
        offset: offsetOverride ?? pageOffset,
      });
      setAuditData(res);
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    } finally {
      setAuditLoading(false);
    }
  }, [filterUserId, filterModel, filterReview, filterStatus, filterQuery, pageOffset]);

  useEffect(() => {
    if (isAdmin) void loadUsers();
  }, [isAdmin, loadUsers]);

  useEffect(() => {
    if (subTab === 'review') {
      void loadAudit();
    }
  }, [subTab, loadAudit]);

  const openDetail = useCallback(async (id: number) => {
    setSelectedId(id);
    setDetailLoading(true);
    setShowReasoning(false);
    try {
      const det = await heliosApi.getAuditLogDetail(id);
      setSelectedDetail(det);
      setReviewNoteDraft(det.review_note || '');
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    } finally {
      setDetailLoading(false);
    }
  }, []);

  // Auto-select the newest logged request on desktop so the split inspector is immediately populated
  useEffect(() => {
    if (
      subTab === 'review' &&
      selectedId === null &&
      auditData &&
      auditData.entries.length > 0 &&
      typeof window !== 'undefined' &&
      window.innerWidth >= 1024
    ) {
      void openDetail(auditData.entries[0].id);
    }
  }, [subTab, selectedId, auditData, openDetail]);

  const handleSaveReview = async (status: ReviewStatus) => {
    if (!selectedDetail) return;
    setSavingReview(true);
    try {
      const res = await heliosApi.reviewAuditLog(selectedDetail.id, status, reviewNoteDraft);
      setSelectedDetail(res.entry);
      setAuditData((prev) =>
        prev
          ? {
              ...prev,
              entries: prev.entries.map((e) =>
                e.id === res.entry.id
                  ? {
                      ...e,
                      review_status: res.entry.review_status,
                      review_note: res.entry.review_note,
                      reviewed_at_ms: res.entry.reviewed_at_ms,
                    }
                  : e
              ),
            }
          : prev
      );
      notify('ok', `Marked request #${selectedDetail.id} as ${status}`);
      void loadAudit();
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    } finally {
      setSavingReview(false);
    }
  };

  const handleDeleteAudit = async (id: number) => {
    try {
      await heliosApi.deleteAuditLog(id);
      if (selectedId === id) {
        setSelectedId(null);
        setSelectedDetail(null);
      }
      notify('ok', `Deleted audit entry #${id}`);
      void loadAudit();
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    }
  };

  const handleClearAudit = async () => {
    if (!window.confirm('Clear all stored prompt & response audit logs? This cannot be undone.')) return;
    try {
      const res = await heliosApi.clearAuditLogs();
      setSelectedId(null);
      setSelectedDetail(null);
      notify('ok', `Cleared ${res.cleared} audit log entries`);
      void loadAudit(0);
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    }
  };

  const handleExport = async (format: 'json' | 'csv') => {
    try {
      const blob = await heliosApi.exportAuditLogs(format, {
        user_id: filterUserId || undefined,
        model: filterModel || undefined,
        review_status: filterReview,
        status: filterStatus,
        q: filterQuery.trim() || undefined,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `helios-audit-logs.${format}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      notify('err', e instanceof Error ? e.message : String(e));
    }
  };

  const parseCsvModels = (s: string) =>
    s
      .split(',')
      .map((x) => x.trim())
      .filter(Boolean);

  // ---- User Directory Admin handlers ----
  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await heliosApi.createUser({
        username: newUserForm.username.trim(),
        display_name: newUserForm.display_name.trim() || undefined,
        role: newUserForm.role,
        password: newUserForm.password || undefined,
        notes: newUserForm.notes.trim() || undefined,
        allowed_models: parseCsvModels(newUserForm.allowed_models),
        quota: {
          daily_token_limit: Number(newUserForm.daily_limit) || 0,
          monthly_token_limit: Number(newUserForm.monthly_limit) || 0,
          total_token_limit: Number(newUserForm.total_limit) || 0,
          rpm_limit: Number(newUserForm.rpm_limit) || 0,
          tpm_limit: Number(newUserForm.tpm_limit) || 0,
        },
      });
      setShowNewUser(false);
      setNewUserForm({
        username: '',
        display_name: '',
        role: 'user',
        password: '',
        daily_limit: '',
        monthly_limit: '',
        total_limit: '',
        rpm_limit: '',
        tpm_limit: '',
        allowed_models: '',
        notes: '',
      });
      notify('ok', `Created user '${res.user.username}'`);
      await Promise.all([loadUsers(), onAuthStatusChanged()]);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    }
  };

  const beginEditUser = (u: UserRecord) => {
    setEditingUserId(u.id);
    setEditUserForm({
      username: u.username,
      display_name: u.display_name,
      role: u.role === 'admin' ? 'admin' : 'user',
      password: '',
      daily_limit: u.quota.daily_token_limit ? String(u.quota.daily_token_limit) : '',
      monthly_limit: u.quota.monthly_token_limit ? String(u.quota.monthly_token_limit) : '',
      total_limit: u.quota.total_token_limit ? String(u.quota.total_token_limit) : '',
      rpm_limit: u.quota.rpm_limit ? String(u.quota.rpm_limit) : '',
      tpm_limit: u.quota.tpm_limit ? String(u.quota.tpm_limit) : '',
      allowed_models: (u.allowed_models || []).join(', '),
      notes: u.notes || '',
    });
  };

  const handleSaveEditUser = async (userId: string) => {
    try {
      await heliosApi.updateUser(userId, {
        username: editUserForm.username.trim() || undefined,
        display_name: editUserForm.display_name.trim(),
        role: editUserForm.role,
        password: editUserForm.password || undefined,
        notes: editUserForm.notes,
        allowed_models: parseCsvModels(editUserForm.allowed_models),
        quota: {
          daily_token_limit: Number(editUserForm.daily_limit) || 0,
          monthly_token_limit: Number(editUserForm.monthly_limit) || 0,
          total_token_limit: Number(editUserForm.total_limit) || 0,
          rpm_limit: Number(editUserForm.rpm_limit) || 0,
          tpm_limit: Number(editUserForm.tpm_limit) || 0,
        },
      });
      setEditingUserId(null);
      notify('ok', 'Updated user profile');
      await Promise.all([loadUsers(), onAuthStatusChanged()]);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    }
  };

  const handleToggleUserEnabled = async (u: UserRecord) => {
    try {
      await heliosApi.updateUser(u.id, { enabled: !u.enabled });
      notify('ok', `${u.enabled ? 'Disabled' : 'Enabled'} user '${u.username}'`);
      await Promise.all([loadUsers(), onAuthStatusChanged()]);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteUser = async (u: UserRecord) => {
    if (!window.confirm(`Delete user '${u.username}' and all their API tokens?`)) return;
    try {
      await heliosApi.deleteUser(u.id);
      notify('ok', `Deleted user '${u.username}'`);
      await Promise.all([loadUsers(), onAuthStatusChanged()]);
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    }
  };

  const handleResetUsage = async (u: UserRecord) => {
    if (!window.confirm(`Reset token & request counters for '${u.username}'?`)) return;
    try {
      await heliosApi.resetUserUsage(u.id);
      notify('ok', `Reset usage counters for '${u.username}'`);
      await loadUsers();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    }
  };

  const handleSaveSettings = async () => {
    setSavingSettings(true);
    try {
      await heliosApi.updateAuthSettings(settingsDraft);
      await onAuthStatusChanged();
      notify('ok', 'Saved authentication, rate-limit, and audit rotation settings');
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingSettings(false);
    }
  };

  const handleRotateLogs = async () => {
    setRotatingLogs(true);
    try {
      const res = await heliosApi.rotateAuditLogs();
      notify(
        'ok',
        res.rotated
          ? `Rotated audit_logs.jsonl (${res.storage.backup_count} backup archive${res.storage.backup_count === 1 ? '' : 's'})`
          : 'No active audit_logs.jsonl file to rotate yet'
      );
      void loadAudit();
    } catch (err) {
      notify('err', err instanceof Error ? err.message : String(err));
    } finally {
      setRotatingLogs(false);
    }
  };

  const copyText = (key: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedField(key);
    window.setTimeout(() => setCopiedField((cur) => (cur === key ? null : cur)), 1500);
  };

  const summary = auditData?.summary;

  const visibleSubTabs: { id: AccessSubTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = isAdmin
    ? [
        { id: 'review', label: 'Prompt Review', icon: FileSearch },
        { id: 'users', label: 'Users', icon: Users },
        { id: 'settings', label: 'Auth & Logging', icon: Settings },
      ]
    : [{ id: 'review', label: 'Prompt Review', icon: FileSearch }];

  return (
    <div className="mx-auto max-w-[1360px] px-4 sm:px-6 py-5 space-y-5">
      {/* Header & Sub-tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight">Access &amp; Prompt Review</h1>
          <p className="text-[13px]" style={{ color: 'var(--ink-muted)' }}>
            {isAdmin
              ? 'Review logged prompts & responses, manage user accounts and quotas, and configure enforcement.'
              : 'Review your logged prompts & responses. Manage your credentials and API tokens in Account.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {visibleSubTabs.length > 1 && (
            <div
              role="tablist"
              aria-label="Access and logging sections"
              className="flex max-w-full overflow-x-auto flex-nowrap items-center gap-1 rounded-md border p-1"
              style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
            >
              {visibleSubTabs.map((t) => {
                const Icon = t.icon;
                const active = subTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setSubTab(t.id)}
                    className="inline-flex shrink-0 whitespace-nowrap items-center gap-1.5 rounded px-3 py-1.5 text-[13px] font-medium transition-colors cursor-pointer"
                    style={{
                      backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                      color: active ? 'var(--accent-text)' : 'var(--ink-secondary)',
                    }}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {t.label}
                  </button>
                );
              })}
            </div>
          )}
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

      {/* ================================================================== */}
      {/* SUB-TAB 1: PROMPT REQUEST & RESPONSE REVIEW                        */}
      {/* ================================================================== */}
      {subTab === 'review' && (
        <div className="space-y-4">
          {/* Unified Hairline Telemetry Summary Strip */}
          <div className="h-panel overflow-hidden">
            <div
              className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 divide-y sm:divide-y-0 sm:divide-x"
              style={{ borderColor: 'var(--border-subtle)' }}
            >
              {[
                { label: 'Requests', value: fmtNum(summary?.total_requests ?? 0) },
                { label: 'Prompt Tokens', value: fmtNum(summary?.prompt_tokens ?? 0) },
                { label: 'Completion', value: fmtNum(summary?.completion_tokens ?? 0) },
                { label: 'Total Tokens', value: fmtNum(summary?.total_tokens ?? 0), accent: true },
                { label: 'Avg Decode', value: summary?.avg_tg_tps ? `${summary.avg_tg_tps.toFixed(1)} tok/s` : '—' },
                {
                  label: 'Flagged / Errors',
                  value: `${summary?.flagged_count ?? 0} / ${summary?.error_count ?? 0}`,
                  warn: (summary?.flagged_count ?? 0) > 0 || (summary?.error_count ?? 0) > 0,
                },
              ].map((k) => (
                <div key={k.label} className="px-3.5 py-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                    {k.label}
                  </div>
                  <div
                    className="mt-0.5 font-mono text-[16px] font-semibold tabular-nums"
                    style={{
                      color: k.warn ? 'var(--status-err-text)' : k.accent ? 'var(--accent-text)' : 'var(--ink)',
                    }}
                  >
                    {k.value}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Filter & Action Bar */}
          <div className="h-panel p-3 flex flex-wrap items-center gap-2">
            <div className="relative flex-1 min-w-[200px]">
              <Search
                className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5"
                style={{ color: 'var(--ink-muted)' }}
              />
              <input
                type="text"
                value={filterQuery}
                onChange={(e) => {
                  setFilterQuery(e.target.value);
                  setPageOffset(0);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void loadAudit(0);
                }}
                placeholder="Search prompts, responses, notes, models, users..."
                className="h-input w-full pl-8 pr-2.5 py-1.5"
              />
            </div>

            {isAdmin && (
              <select
                value={filterUserId}
                onChange={(e) => {
                  setFilterUserId(e.target.value);
                  setPageOffset(0);
                }}
                aria-label="Filter by user"
                className="h-input px-2.5 py-1.5"
              >
                <option value="">All users</option>
                <option value="anonymous">anonymous</option>
                {users.map((u) => (
                  <option key={u.id} value={u.id}>
                    {u.username}
                  </option>
                ))}
              </select>
            )}

            <select
              value={filterModel}
              onChange={(e) => {
                setFilterModel(e.target.value);
                setPageOffset(0);
              }}
              aria-label="Filter by model"
              className="h-input px-2.5 py-1.5 max-w-[180px]"
            >
              <option value="">All models</option>
              {(auditData?.models || []).map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>

            <select
              value={filterReview}
              onChange={(e) => {
                setFilterReview(e.target.value as 'all' | ReviewStatus);
                setPageOffset(0);
              }}
              aria-label="Filter by review status"
              className="h-input px-2.5 py-1.5"
            >
              <option value="all">All reviews</option>
              <option value="unreviewed">Unreviewed</option>
              <option value="approved">Approved</option>
              <option value="flagged">Flagged</option>
            </select>

            <select
              value={filterStatus}
              onChange={(e) => {
                setFilterStatus(e.target.value as 'all' | 'ok' | 'error');
                setPageOffset(0);
              }}
              aria-label="Filter by HTTP status"
              className="h-input px-2.5 py-1.5"
            >
              <option value="all">Any status</option>
              <option value="ok">2xx OK</option>
              <option value="error">4xx / 5xx Errors</option>
            </select>

            <button onClick={() => void loadAudit()} className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]">
              <RefreshCw className={`h-3.5 w-3.5 ${auditLoading ? 'animate-spin' : ''}`} />
              Refresh
            </button>

            <button
              onClick={() => void handleExport('json')}
              className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]"
              title="Export filtered logs as JSON"
            >
              <Download className="h-3.5 w-3.5" />
              JSON
            </button>
            <button
              onClick={() => void handleExport('csv')}
              className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]"
              title="Export filtered logs as CSV"
            >
              <Download className="h-3.5 w-3.5" />
              CSV
            </button>
            {isAdmin && (
              <button
                onClick={handleClearAudit}
                className="h-btn h-btn-danger px-2.5 py-1.5 text-[12.5px]"
                title="Clear all audit logs"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear
              </button>
            )}
          </div>

          {/* Master-Detail Review Workspace */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
            {/* Left List */}
            <div className="lg:col-span-5 h-panel overflow-hidden">
              <div
                className="flex items-center justify-between border-b px-3.5 py-2 text-[12px]"
                style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-muted)' }}
              >
                <span>
                  Showing {auditData?.entries.length ?? 0} of {auditData?.total ?? 0} interactions
                </span>
                {auditData && auditData.total > PAGE_LIMIT && (
                  <div className="flex items-center gap-1.5">
                    <button
                      disabled={pageOffset === 0}
                      onClick={() => setPageOffset(Math.max(0, pageOffset - PAGE_LIMIT))}
                      className="h-btn h-btn-ghost px-1.5 py-0.5 text-[12px]"
                    >
                      Prev
                    </button>
                    <span className="font-mono tabular-nums">
                      {pageOffset + 1}–{Math.min(pageOffset + PAGE_LIMIT, auditData.total)}
                    </span>
                    <button
                      disabled={pageOffset + PAGE_LIMIT >= auditData.total}
                      onClick={() => setPageOffset(pageOffset + PAGE_LIMIT)}
                      className="h-btn h-btn-ghost px-1.5 py-0.5 text-[12px]"
                    >
                      Next
                    </button>
                  </div>
                )}
              </div>

              <div className="divide-y max-h-[68vh] overflow-y-auto" style={{ borderColor: 'var(--border-subtle)' }}>
                {(!auditData || auditData.entries.length === 0) && (
                  <div className="p-8 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                    {auditLoading ? (
                      <span className="inline-flex items-center gap-2">
                        <Loader2 className="h-4 w-4 animate-spin" /> Loading audit logs...
                      </span>
                    ) : (
                      'No prompt requests logged yet. Send a chat or /v1/* request to see it appear here.'
                    )}
                  </div>
                )}

                {(auditData?.entries || []).map((entry: AuditLogEntrySummary) => {
                  const active = selectedId === entry.id;
                  const isErr = entry.status >= 400;
                  return (
                    <button
                      key={entry.id}
                      type="button"
                      onClick={() => void openDetail(entry.id)}
                      className="w-full text-left px-3.5 py-2.5 transition-colors cursor-pointer block"
                      style={{
                        backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                        borderColor: 'var(--border-subtle)',
                      }}
                    >
                      <div className="flex items-center justify-between gap-2 text-[12px] font-mono">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span
                            className="rounded px-1.5 py-0.5 font-semibold"
                            style={{
                              backgroundColor: isErr ? 'var(--status-err-soft)' : 'var(--status-ok-soft)',
                              color: isErr ? 'var(--status-err-text)' : 'var(--status-ok-text)',
                            }}
                          >
                            {entry.status}
                          </span>
                          <span className="shrink-0 font-semibold" style={{ color: 'var(--ink)' }}>
                            {entry.username}
                          </span>
                          {entry.token_name && (
                            <span className="truncate" style={{ color: 'var(--ink-muted)' }}>
                              · {entry.token_name}
                            </span>
                          )}
                        </div>
                        <span className="shrink-0 tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                          {fmtTime(entry.ts_ms)}
                        </span>
                      </div>

                      <div className="mt-1 truncate text-[13px]" style={{ color: 'var(--ink)' }}>
                        {entry.prompt_preview || entry.error_message || entry.endpoint}
                      </div>

                      {entry.response_preview && (
                        <div
                          className="mt-1 pl-2 border-l-2 truncate text-[12px]"
                          style={{ color: 'var(--ink-secondary)', borderColor: 'var(--border-strong)' }}
                        >
                          {entry.response_preview}
                        </div>
                      )}

                      <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1.5 text-[12px] font-mono">
                        <div className="flex items-center gap-2 min-w-0" style={{ color: 'var(--ink-muted)' }}>
                          <span className="truncate max-w-[160px]" style={{ color: 'var(--accent-text)' }}>
                            {entry.model || entry.endpoint}
                          </span>
                          <span className="tabular-nums">
                            {entry.prompt_tokens} in / {entry.completion_tokens} out
                          </span>
                          {entry.tg_tps > 0 && <span className="tabular-nums">{entry.tg_tps.toFixed(1)} t/s</span>}
                        </div>
                        <span
                          className="rounded border px-1.5 py-0.5 capitalize text-[12px]"
                          style={reviewBadgeStyle(entry.review_status)}
                        >
                          {entry.review_status}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Right Inspector & Review Panel */}
            <div className="lg:col-span-7 h-panel p-4 min-h-[420px]">
              {!selectedId && (
                <div className="flex flex-col items-center justify-center py-20 text-center space-y-2">
                  <FileSearch className="h-8 w-8" style={{ color: 'var(--ink-muted)' }} />
                  <div className="text-[14px] font-medium">Select a logged request to review</div>
                  <p className="text-[12.5px] max-w-sm" style={{ color: 'var(--ink-muted)' }}>
                    Inspect full prompt messages, model responses, reasoning traces, token usage, and approve or flag entries with notes.
                  </p>
                </div>
              )}

              {selectedId && detailLoading && (
                <div className="flex items-center justify-center py-20 gap-2 text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                  <Loader2 className="h-4 w-4 animate-spin" /> Loading interaction #{selectedId}...
                </div>
              )}

              {selectedDetail && !detailLoading && (
                <div className="space-y-4">
                  {/* Top Metadata Header */}
                  <div className="flex flex-wrap items-start justify-between gap-3 border-b pb-3" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="space-y-1 min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-[13px] font-semibold">#{selectedDetail.id}</span>
                        <span
                          className="rounded px-1.5 py-0.5 font-mono text-[12px] font-semibold"
                          style={{
                            backgroundColor: selectedDetail.status >= 400 ? 'var(--status-err-soft)' : 'var(--status-ok-soft)',
                            color: selectedDetail.status >= 400 ? 'var(--status-err-text)' : 'var(--status-ok-text)',
                          }}
                        >
                          HTTP {selectedDetail.status}
                        </span>
                        <span className="font-mono text-[12.5px]" style={{ color: 'var(--accent-text)' }}>
                          {selectedDetail.model || '(no model)'}
                        </span>
                        <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                          {selectedDetail.endpoint}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-3 text-[12px] font-mono" style={{ color: 'var(--ink-secondary)' }}>
                        <span>User: <strong>{selectedDetail.username}</strong></span>
                        {selectedDetail.token_prefix && (
                          <span>
                            Token: {selectedDetail.token_name} ({selectedDetail.token_prefix})
                          </span>
                        )}
                        {selectedDetail.client_ip && <span>IP: {selectedDetail.client_ip}</span>}
                        <span>{fmtTime(selectedDetail.ts_ms)}</span>
                      </div>
                    </div>

                    {isAdmin && (
                      <button
                        onClick={() => void handleDeleteAudit(selectedDetail.id)}
                        className="h-btn h-btn-ghost px-2 py-1 text-[12px]"
                        style={{ color: 'var(--status-err-text)' }}
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Delete
                      </button>
                    )}
                  </div>

                  {/* Metrics Row */}
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[12px] font-mono">
                    {[
                      { k: 'Prompt', v: `${selectedDetail.prompt_tokens} tok` },
                      { k: 'Completion', v: `${selectedDetail.completion_tokens} tok` },
                      { k: 'Total', v: `${selectedDetail.total_tokens} tok` },
                      { k: 'Latency', v: selectedDetail.duration_ms > 0 ? `${(selectedDetail.duration_ms / 1000).toFixed(2)}s` : '—' },
                      {
                        k: 'Speed / TTFT',
                        v: `${selectedDetail.tg_tps > 0 ? `${selectedDetail.tg_tps.toFixed(1)} t/s` : '—'}${selectedDetail.ttft_ms > 0 ? ` · ${selectedDetail.ttft_ms.toFixed(0)}ms` : ''}`,
                      },
                    ].map((m) => (
                      <div key={m.k} className="h-elevated px-2.5 py-1.5">
                        <div className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                          {m.k}
                        </div>
                        <div className="font-semibold tabular-nums">{m.v}</div>
                      </div>
                    ))}
                  </div>

                  {/* Review Controls */}
                  <div className="h-elevated p-3 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[12.5px] font-semibold">Review Disposition</span>
                      <div className="flex items-center gap-1.5">
                        <button
                          disabled={savingReview}
                          onClick={() => void handleSaveReview('approved')}
                          className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
                          style={
                            selectedDetail.review_status === 'approved'
                              ? reviewBadgeStyle('approved')
                              : undefined
                          }
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" /> Approve
                        </button>
                        <button
                          disabled={savingReview}
                          onClick={() => void handleSaveReview('flagged')}
                          className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
                          style={
                            selectedDetail.review_status === 'flagged'
                              ? reviewBadgeStyle('flagged')
                              : undefined
                          }
                        >
                          <Flag className="h-3.5 w-3.5" /> Flag
                        </button>
                        <button
                          disabled={savingReview}
                          onClick={() => void handleSaveReview('unreviewed')}
                          className="h-btn h-btn-ghost px-2 py-1 text-[12px]"
                        >
                          Reset
                        </button>
                      </div>
                    </div>
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={reviewNoteDraft}
                        onChange={(e) => setReviewNoteDraft(e.target.value)}
                        placeholder="Add optional reviewer note (saved with disposition)..."
                        className="h-input flex-1 px-2.5 py-1.5 text-[12.5px]"
                      />
                      <button
                        disabled={savingReview}
                        onClick={() => void handleSaveReview(selectedDetail.review_status)}
                        className="h-btn h-btn-primary px-3 py-1.5 text-[12px]"
                      >
                        Save Note
                      </button>
                    </div>
                  </div>

                  {/* Error Banner */}
                  {selectedDetail.error_message && (
                    <div
                      className="rounded-md border px-3 py-2 text-[12.5px] font-mono"
                      style={{
                        backgroundColor: 'var(--status-err-soft)',
                        borderColor: 'var(--status-err-border)',
                        color: 'var(--status-err-text)',
                      }}
                    >
                      Error: {selectedDetail.error_message}
                    </div>
                  )}

                  {/* Request Messages */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[12.5px] font-semibold">Prompt Request</span>
                      <button
                        onClick={() =>
                          copyText(
                            'req',
                            JSON.stringify(selectedDetail.request_messages, null, 2)
                          )
                        }
                        className="h-btn h-btn-ghost px-2 py-1 text-[12px]"
                      >
                        {copiedField === 'req' ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                        {copiedField === 'req' ? 'Copied' : 'Copy'}
                      </button>
                    </div>
                    <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
                      {(selectedDetail.request_messages || []).length === 0 ? (
                        <div className="text-[12.5px] font-mono" style={{ color: 'var(--ink-muted)' }}>
                          {selectedDetail.prompt_preview || '(no message body captured)'}
                        </div>
                      ) : (
                        selectedDetail.request_messages.map((m, i) => (
                          <div key={i} className="h-elevated p-2.5 space-y-1">
                            <div className="font-mono text-[12px] uppercase font-semibold" style={{ color: 'var(--accent-text)' }}>
                              {m.role}
                            </div>
                            <pre className="whitespace-pre-wrap break-words font-sans text-[13px] leading-relaxed m-0">
                              {m.content}
                            </pre>
                          </div>
                        ))
                      )}
                    </div>
                  </div>

                  {/* Reasoning Trace (if present) */}
                  {selectedDetail.response_reasoning && (
                    <div className="h-elevated overflow-hidden">
                      <button
                        type="button"
                        onClick={() => setShowReasoning((v) => !v)}
                        className="flex w-full items-center justify-between px-3 py-2 text-[12px] font-medium cursor-pointer"
                        style={{ color: 'var(--ink-secondary)' }}
                      >
                        <span className="flex items-center gap-1.5">
                          <Brain className="h-3.5 w-3.5" style={{ color: 'var(--accent-text)' }} />
                          Reasoning Trace ({selectedDetail.response_reasoning.length} chars)
                        </span>
                        {showReasoning ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                      </button>
                      {showReasoning && (
                        <pre
                          className="border-t p-3 whitespace-pre-wrap break-words font-mono text-[12px] max-h-60 overflow-y-auto m-0"
                          style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-secondary)' }}
                        >
                          {selectedDetail.response_reasoning}
                        </pre>
                      )}
                    </div>
                  )}

                  {/* Model Response */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[12.5px] font-semibold">Model Response</span>
                      {selectedDetail.response_content && (
                        <button
                          onClick={() => copyText('resp', selectedDetail.response_content)}
                          className="h-btn h-btn-ghost px-2 py-1 text-[12px]"
                        >
                          {copiedField === 'resp' ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                          {copiedField === 'resp' ? 'Copied' : 'Copy'}
                        </button>
                      )}
                    </div>
                    <pre
                      className="rounded-md border p-3 whitespace-pre-wrap break-words font-sans text-[13px] leading-relaxed max-h-80 overflow-y-auto m-0"
                      style={{ backgroundColor: 'var(--code-bg)', borderColor: 'var(--border-subtle)' }}
                    >
                      {selectedDetail.response_content || '(empty response)'}
                    </pre>
                  </div>

                  {/* Generation Parameters */}
                  {selectedDetail.request_params && Object.keys(selectedDetail.request_params).length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[12px] font-medium" style={{ color: 'var(--ink-muted)' }}>
                        Request Parameters
                      </div>
                      <pre
                        className="rounded-md border p-2.5 font-mono text-[12px] overflow-x-auto m-0"
                        style={{
                          backgroundColor: 'var(--bg-elevated)',
                          borderColor: 'var(--border-subtle)',
                          color: 'var(--ink-secondary)',
                        }}
                      >
                        {JSON.stringify(selectedDetail.request_params, null, 2)}
                      </pre>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ================================================================== */}
      {/* SUB-TAB 2: ADMIN USER DIRECTORY & QUOTAS (NO API TOKEN ISSUANCE)   */}
      {/* ================================================================== */}
      {subTab === 'users' && isAdmin && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-[13px]" style={{ color: 'var(--ink-secondary)' }}>
              {users.length} user{users.length === 1 ? '' : 's'} configured · Personal credentials &amp; API tokens are managed per user in{' '}
              {onOpenAccount ? (
                <button
                  type="button"
                  onClick={onOpenAccount}
                  className="underline cursor-pointer font-medium"
                  style={{ color: 'var(--accent-text)' }}
                >
                  Account
                </button>
              ) : (
                <span>Account</span>
              )}
              .
            </div>
            <div className="flex items-center gap-2">
              <button onClick={() => void loadUsers()} className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]">
                <RefreshCw className={`h-3.5 w-3.5 ${usersLoading ? 'animate-spin' : ''}`} />
                Refresh
              </button>
              <button
                onClick={() => setShowNewUser((v) => !v)}
                className="h-btn h-btn-primary px-3 py-1.5 text-[12.5px]"
              >
                <UserPlus className="h-3.5 w-3.5" />
                New User
              </button>
            </div>
          </div>

          {/* Create User Form */}
          {showNewUser && (
            <form onSubmit={handleCreateUser} className="h-panel p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-[14px] font-semibold">Create User</h2>
                <button type="button" onClick={() => setShowNewUser(false)} className="h-btn h-btn-ghost p-1">
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Username *</span>
                  <input
                    required
                    value={newUserForm.username}
                    onChange={(e) => setNewUserForm({ ...newUserForm, username: e.target.value })}
                    placeholder="alice"
                    className="h-input w-full px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Display name</span>
                  <input
                    value={newUserForm.display_name}
                    onChange={(e) => setNewUserForm({ ...newUserForm, display_name: e.target.value })}
                    placeholder="Alice"
                    className="h-input w-full px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Role</span>
                  <select
                    value={newUserForm.role}
                    onChange={(e) => setNewUserForm({ ...newUserForm, role: e.target.value as 'admin' | 'user' })}
                    className="h-input w-full px-2.5 py-1.5"
                  >
                    <option value="user">User</option>
                    <option value="admin">Admin</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Initial password (optional)</span>
                  <input
                    type="password"
                    value={newUserForm.password}
                    onChange={(e) => setNewUserForm({ ...newUserForm, password: e.target.value })}
                    placeholder="User can change later in Account"
                    className="h-input w-full px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Daily token limit (0 = unlimited)</span>
                  <input
                    type="number"
                    min="0"
                    value={newUserForm.daily_limit}
                    onChange={(e) => setNewUserForm({ ...newUserForm, daily_limit: e.target.value })}
                    placeholder="0"
                    className="h-input w-full px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Monthly token limit</span>
                  <input
                    type="number"
                    min="0"
                    value={newUserForm.monthly_limit}
                    onChange={(e) => setNewUserForm({ ...newUserForm, monthly_limit: e.target.value })}
                    placeholder="0"
                    className="h-input w-full px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Lifetime token limit</span>
                  <input
                    type="number"
                    min="0"
                    value={newUserForm.total_limit}
                    onChange={(e) => setNewUserForm({ ...newUserForm, total_limit: e.target.value })}
                    placeholder="0"
                    className="h-input w-full px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>RPM limit (reqs/min)</span>
                  <input
                    type="number"
                    min="0"
                    value={newUserForm.rpm_limit}
                    onChange={(e) => setNewUserForm({ ...newUserForm, rpm_limit: e.target.value })}
                    placeholder="0 = unlimited"
                    className="h-input w-full px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>TPM limit (tokens/min)</span>
                  <input
                    type="number"
                    min="0"
                    value={newUserForm.tpm_limit}
                    onChange={(e) => setNewUserForm({ ...newUserForm, tpm_limit: e.target.value })}
                    placeholder="0 = unlimited"
                    className="h-input w-full px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1 sm:col-span-2">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Allowed models (blank = all, supports * wildcard)</span>
                  <input
                    value={newUserForm.allowed_models}
                    onChange={(e) => setNewUserForm({ ...newUserForm, allowed_models: e.target.value })}
                    placeholder="e.g. qwen*, cactus-mirage-51m"
                    className="h-input w-full px-2.5 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Notes</span>
                  <input
                    value={newUserForm.notes}
                    onChange={(e) => setNewUserForm({ ...newUserForm, notes: e.target.value })}
                    placeholder="Team / device"
                    className="h-input w-full px-2.5 py-1.5"
                  />
                </label>
              </div>
              <div className="flex justify-end gap-2">
                <button type="button" onClick={() => setShowNewUser(false)} className="h-btn h-btn-secondary px-3 py-1.5">
                  Cancel
                </button>
                <button type="submit" className="h-btn h-btn-primary px-3.5 py-1.5">
                  Create User
                </button>
              </div>
            </form>
          )}

          {/* User Directory Cards */}
          {users.length === 0 ? (
            <div className="h-panel p-10 text-center space-y-3">
              <Users className="h-8 w-8 mx-auto" style={{ color: 'var(--ink-muted)' }} />
              <div className="text-[15px] font-medium">No users created yet</div>
              <p className="text-[13px] max-w-md mx-auto" style={{ color: 'var(--ink-muted)' }}>
                Create user accounts with roles and optional token quotas. Users can then manage their own credentials and API tokens from Account.
              </p>
              <button onClick={() => setShowNewUser(true)} className="h-btn h-btn-primary px-3.5 py-2">
                <UserPlus className="h-4 w-4" /> Create First User
              </button>
            </div>
          ) : (
            <div className="space-y-3">
              {users.map((u) => {
                const activeTokens = (u.tokens || []).filter(
                  (t) => t.enabled && !(t.expires_at_ms > 0 && Date.now() > t.expires_at_ms)
                ).length;
                const dailyPct =
                  u.quota.daily_token_limit > 0
                    ? Math.min(100, Math.round((u.usage.daily_tokens / u.quota.daily_token_limit) * 100))
                    : 0;
                const monthlyPct =
                  u.quota.monthly_token_limit > 0
                    ? Math.min(100, Math.round((u.usage.monthly_tokens / u.quota.monthly_token_limit) * 100))
                    : 0;

                return (
                  <div key={u.id} className="h-panel overflow-hidden">
                    <div className="p-4 flex flex-wrap items-center justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[15px] font-semibold">{u.display_name || u.username}</span>
                          <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                            @{u.username}
                          </span>
                          <span
                            className="rounded px-1.5 py-0.5 font-mono text-[12px] uppercase font-medium"
                            style={
                              u.role === 'admin'
                                ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent-text)' }
                                : { backgroundColor: 'var(--bg-elevated)', color: 'var(--ink-secondary)' }
                            }
                          >
                            {u.role}
                          </span>
                          {!u.enabled && (
                            <span
                              className="rounded px-1.5 py-0.5 font-mono text-[12px]"
                              style={{ backgroundColor: 'var(--status-err-soft)', color: 'var(--status-err-text)' }}
                            >
                              Disabled
                            </span>
                          )}
                          {u.has_password && (
                            <span
                              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[12px]"
                              style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--ink-muted)' }}
                              title="Web UI login password configured"
                            >
                              <Lock className="h-3 w-3" /> Password
                            </span>
                          )}
                          <span
                            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[12px]"
                            style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--ink-muted)' }}
                            title="Active personal API tokens (managed in user Account)"
                          >
                            <KeyRound className="h-3 w-3" /> {activeTokens} active key{activeTokens === 1 ? '' : 's'}
                          </span>
                          {(u.quota.rpm_limit > 0 || u.quota.tpm_limit > 0) && (
                            <span
                              className="rounded px-1.5 py-0.5 font-mono text-[12px]"
                              style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--accent-text)' }}
                            >
                              {[
                                u.quota.rpm_limit > 0 ? `${u.quota.rpm_limit} RPM` : '',
                                u.quota.tpm_limit > 0 ? `${fmtNum(u.quota.tpm_limit)} TPM` : '',
                              ]
                                .filter(Boolean)
                                .join(' · ')}
                            </span>
                          )}
                          {u.allowed_models && u.allowed_models.length > 0 && (
                            <span
                              className="rounded px-1.5 py-0.5 font-mono text-[12px]"
                              style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--ink-secondary)' }}
                              title={`Allowed models: ${u.allowed_models.join(', ')}`}
                            >
                              models: {u.allowed_models.slice(0, 2).join(', ')}
                              {u.allowed_models.length > 2 ? ` +${u.allowed_models.length - 2}` : ''}
                            </span>
                          )}
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-3 font-mono text-[12px] tabular-nums" style={{ color: 'var(--ink-secondary)' }}>
                          <span>{fmtNum(u.usage.total_requests)} reqs</span>
                          <span>
                            {fmtNum(u.usage.prompt_tokens)} in / {fmtNum(u.usage.completion_tokens)} out
                          </span>
                          <span style={{ color: 'var(--accent-text)' }}>
                            {fmtNum(u.usage.total_tokens)} total tok
                          </span>
                          <span style={{ color: 'var(--ink-muted)' }}>
                            Last: {fmtTime(u.usage.last_used_ms)}
                          </span>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          onClick={() => {
                            setFilterUserId(u.id);
                            setPageOffset(0);
                            setSubTab('review');
                          }}
                          className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12px]"
                        >
                          <FileSearch className="h-3.5 w-3.5" /> Logs
                        </button>
                        <button
                          onClick={() => (editingUserId === u.id ? setEditingUserId(null) : beginEditUser(u))}
                          className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12px]"
                        >
                          Edit
                        </button>
                        <button
                          onClick={() => void handleResetUsage(u)}
                          className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12px]"
                          title="Reset usage counters"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                        </button>
                        <button
                          onClick={() => void handleToggleUserEnabled(u)}
                          className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12px]"
                        >
                          {u.enabled ? 'Disable' : 'Enable'}
                        </button>
                        <button
                          onClick={() => void handleDeleteUser(u)}
                          className="h-btn h-btn-danger px-2.5 py-1.5 text-[12px]"
                          aria-label={`Delete ${u.username}`}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>

                    {/* Quota Bars (when configured) */}
                    {(u.quota.daily_token_limit > 0 || u.quota.monthly_token_limit > 0 || u.quota.total_token_limit > 0) && (
                      <div className="px-4 pb-3 flex flex-wrap gap-4 text-[12px] font-mono">
                        {u.quota.daily_token_limit > 0 && (
                          <div className="min-w-[180px] flex-1 max-w-xs space-y-1">
                            <div className="flex justify-between">
                              <span style={{ color: 'var(--ink-muted)' }}>Daily quota</span>
                              <span>
                                {fmtNum(u.usage.daily_tokens)} / {fmtNum(u.quota.daily_token_limit)} ({dailyPct}%)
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
                        {u.quota.monthly_token_limit > 0 && (
                          <div className="min-w-[180px] flex-1 max-w-xs space-y-1">
                            <div className="flex justify-between">
                              <span style={{ color: 'var(--ink-muted)' }}>Monthly quota</span>
                              <span>
                                {fmtNum(u.usage.monthly_tokens)} / {fmtNum(u.quota.monthly_token_limit)} ({monthlyPct}%)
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
                        {u.quota.total_token_limit > 0 && (
                          <div className="min-w-[180px] flex-1 max-w-xs space-y-1">
                            <div className="flex justify-between">
                              <span style={{ color: 'var(--ink-muted)' }}>Total quota</span>
                              <span>
                                {fmtNum(u.usage.total_tokens)} / {fmtNum(u.quota.total_token_limit)}
                              </span>
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Inline Edit User Drawer */}
                    {editingUserId === u.id && (
                      <div
                        className="border-t p-4 space-y-3"
                        style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                      >
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Username</span>
                            <input
                              value={editUserForm.username}
                              onChange={(e) => setEditUserForm({ ...editUserForm, username: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Display name</span>
                            <input
                              value={editUserForm.display_name}
                              onChange={(e) => setEditUserForm({ ...editUserForm, display_name: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Role</span>
                            <select
                              value={editUserForm.role}
                              onChange={(e) => setEditUserForm({ ...editUserForm, role: e.target.value as 'admin' | 'user' })}
                              className="h-input w-full px-2.5 py-1.5"
                            >
                              <option value="user">User</option>
                              <option value="admin">Admin</option>
                            </select>
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Reset password (blank = keep)</span>
                            <input
                              type="password"
                              value={editUserForm.password}
                              onChange={(e) => setEditUserForm({ ...editUserForm, password: e.target.value })}
                              placeholder="Leave blank to keep"
                              className="h-input w-full px-2.5 py-1.5"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Daily token limit</span>
                            <input
                              type="number"
                              min="0"
                              value={editUserForm.daily_limit}
                              onChange={(e) => setEditUserForm({ ...editUserForm, daily_limit: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Monthly token limit</span>
                            <input
                              type="number"
                              min="0"
                              value={editUserForm.monthly_limit}
                              onChange={(e) => setEditUserForm({ ...editUserForm, monthly_limit: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Total token limit</span>
                            <input
                              type="number"
                              min="0"
                              value={editUserForm.total_limit}
                              onChange={(e) => setEditUserForm({ ...editUserForm, total_limit: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>RPM limit (reqs/min)</span>
                            <input
                              type="number"
                              min="0"
                              value={editUserForm.rpm_limit}
                              onChange={(e) => setEditUserForm({ ...editUserForm, rpm_limit: e.target.value })}
                              placeholder="0 = unlimited"
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>TPM limit (tokens/min)</span>
                            <input
                              type="number"
                              min="0"
                              value={editUserForm.tpm_limit}
                              onChange={(e) => setEditUserForm({ ...editUserForm, tpm_limit: e.target.value })}
                              placeholder="0 = unlimited"
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1 sm:col-span-2">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Allowed models (blank = all, * wildcard)</span>
                            <input
                              value={editUserForm.allowed_models}
                              onChange={(e) => setEditUserForm({ ...editUserForm, allowed_models: e.target.value })}
                              placeholder="e.g. qwen*, cactus-mirage-51m"
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Notes</span>
                            <input
                              value={editUserForm.notes}
                              onChange={(e) => setEditUserForm({ ...editUserForm, notes: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5"
                            />
                          </label>
                        </div>
                        <div className="flex justify-end gap-2">
                          <button onClick={() => setEditingUserId(null)} className="h-btn h-btn-secondary px-3 py-1.5">
                            Cancel
                          </button>
                          <button onClick={() => void handleSaveEditUser(u.id)} className="h-btn h-btn-primary px-3 py-1.5">
                            Save Changes
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* ================================================================== */}
      {/* SUB-TAB 3: SERVER AUTHENTICATION & LOGGING POLICY                  */}
      {/* ================================================================== */}
      {subTab === 'settings' && isAdmin && (
        <div className="max-w-2xl">
          <div className="h-panel p-5 space-y-4">
            <div className="flex items-center gap-2">
              <Shield className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
              <h2 className="text-[15px] font-semibold">Enforcement &amp; Prompt Logging Policy</h2>
            </div>

            <label className="flex items-start justify-between gap-4 cursor-pointer">
              <div className="space-y-0.5">
                <div className="text-[13.5px] font-medium">Require API token for /v1/* inference endpoints</div>
                <p className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                  When off (progressive mode), valid <code>hls_...</code> tokens attribute usage &amp; enforce quotas while existing unauthenticated local clients continue working as <code>anonymous</code>. When on, all <code>/v1/*</code> POST requests require a valid token (or signed-in UI session).
                </p>
              </div>
              <input
                type="checkbox"
                checked={settingsDraft.require_api_auth}
                onChange={(e) => setSettingsDraft({ ...settingsDraft, require_api_auth: e.target.checked })}
                className="mt-1 h-4 w-4"
                style={{ accentColor: 'var(--accent)' }}
              />
            </label>

            <label className="flex items-start justify-between gap-4 cursor-pointer border-t pt-3" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="space-y-0.5">
                <div className="text-[13.5px] font-medium">Require sign-in for Helios Web Control Plane</div>
                <p className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                  Protects <code>/api/*</code> and the dashboard behind username/password login. Non-admin users only see their own prompt logs and manage their own credentials &amp; API tokens under Account.
                </p>
                {!authStatus?.has_admin_with_password && (
                  <div className="mt-1 flex items-center gap-1.5 text-[12px]" style={{ color: 'var(--accent-text)' }}>
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                    Create an enabled Admin user with a password first to avoid locking yourself out.
                  </div>
                )}
              </div>
              <input
                type="checkbox"
                disabled={!authStatus?.has_admin_with_password && !settingsDraft.require_ui_auth}
                checked={settingsDraft.require_ui_auth}
                onChange={(e) => setSettingsDraft({ ...settingsDraft, require_ui_auth: e.target.checked })}
                className="mt-1 h-4 w-4"
                style={{ accentColor: 'var(--accent)' }}
              />
            </label>

            <label className="flex items-start justify-between gap-4 cursor-pointer border-t pt-3" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="space-y-0.5">
                <div className="text-[13.5px] font-medium">Log prompt requests &amp; model responses</div>
                <p className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                  Persists structured messages, responses, reasoning traces, token counts, and latencies to <code>audit_logs.jsonl</code> alongside <code>helios.json</code>.
                </p>
              </div>
              <input
                type="checkbox"
                checked={settingsDraft.log_prompts}
                onChange={(e) => setSettingsDraft({ ...settingsDraft, log_prompts: e.target.checked })}
                className="mt-1 h-4 w-4"
                style={{ accentColor: 'var(--accent)' }}
              />
            </label>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 border-t pt-3" style={{ borderColor: 'var(--border-subtle)' }}>
              <label className="space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Max retained entries</span>
                <input
                  type="number"
                  min={50}
                  max={20000}
                  value={settingsDraft.log_max_entries}
                  onChange={(e) => setSettingsDraft({ ...settingsDraft, log_max_entries: Number(e.target.value) })}
                  className="h-input w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Max chars per body</span>
                <input
                  type="number"
                  min={2048}
                  max={524288}
                  step={4096}
                  value={settingsDraft.log_max_body_chars}
                  onChange={(e) => setSettingsDraft({ ...settingsDraft, log_max_body_chars: Number(e.target.value) })}
                  className="h-input w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Rotate at size (MB)</span>
                <input
                  type="number"
                  min={1}
                  max={2048}
                  value={settingsDraft.log_max_file_mb}
                  onChange={(e) => setSettingsDraft({ ...settingsDraft, log_max_file_mb: Number(e.target.value) })}
                  className="h-input w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Backup archives</span>
                <input
                  type="number"
                  min={0}
                  max={50}
                  value={settingsDraft.log_max_backups}
                  onChange={(e) => setSettingsDraft({ ...settingsDraft, log_max_backups: Number(e.target.value) })}
                  className="h-input w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Retention days (0 = forever)</span>
                <input
                  type="number"
                  min={0}
                  max={3650}
                  value={settingsDraft.log_retention_days}
                  onChange={(e) => setSettingsDraft({ ...settingsDraft, log_retention_days: Number(e.target.value) })}
                  className="h-input w-full px-2.5 py-1.5 font-mono"
                />
              </label>
            </div>

            {auditData?.storage && (
              <div
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border px-3 py-2 text-[12px] font-mono"
                style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)', color: 'var(--ink-secondary)' }}
              >
                <span>
                  Disk: {(auditData.storage.active_bytes / (1024 * 1024)).toFixed(2)} MB active ·{' '}
                  {(auditData.storage.total_bytes / (1024 * 1024)).toFixed(2)} MB total ·{' '}
                  {auditData.storage.backup_count} backup{auditData.storage.backup_count === 1 ? '' : 's'}
                </span>
                <button
                  type="button"
                  disabled={rotatingLogs}
                  onClick={() => void handleRotateLogs()}
                  className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
                >
                  {rotatingLogs ? <Loader2 className="h-3 w-3 animate-spin" /> : <RefreshCw className="h-3 w-3" />}
                  Rotate now
                </button>
              </div>
            )}

            <div className="flex justify-end pt-2">
              <button
                disabled={savingSettings}
                onClick={() => void handleSaveSettings()}
                className="h-btn h-btn-primary px-4 py-2"
              >
                {savingSettings ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                Save Settings
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
