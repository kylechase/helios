import React, { useEffect, useState } from 'react';
import {
  Activity,
  ArrowDown,
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Download,
  FolderSearch,
  GitBranch,
  HardDrive,
  Loader2,
  Plus,
  Save,
  Search,
  Server,
  Sliders,
  Trash2,
  Upload,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import { splitModelDisplayName } from '../lib/modelFormat';
import type { DiscoveredBundle, HubConfig, ModelProfile, ModelRoute, RemotePoolStatus } from '../types/helios';

interface RegistryProps {
  hubMode: boolean;
  onConfigSaved: () => Promise<void>;
}

const BLANK_PROFILE: ModelProfile = {
  id: 'new-model',
  display_name: 'New Model',
  description: '',
  aliases: [],
  runner: 'helios',
  tier: 'standard',
  exclusive_group: 'chat-llm',
  estimated_ram_gb: 30,
  ttl_seconds: 0,
  pinned: false,
  preload: false,
  compact_before_load: false,
  startup_timeout_s: 300,
  stop_grace_s: 30,
  context_length: 262144,
  capabilities: { vision: false, tools: true, reasoning: true, image_gen: false, audio: false, embed: false },
  model_path: '/models/',
  quant_profile: 'q4-fast',
  ple_mode: 'nvme',
  ple_cache_mb: 512,
  kv_quant: 'q8_0',
  reasoning_effort: 'low',
  cache_disk_gb: 32,
  cache_ram_mb: 1024,
  health_path: '/health',
};

export const Registry: React.FC<RegistryProps> = ({ hubMode, onConfigSaved }) => {
  const [subTab, setSubTab] = useState<'profiles' | 'routes' | 'pull' | 'scanner' | 'import'>('profiles');
  const [config, setConfig] = useState<HubConfig | null>(null);
  const [configPath, setConfigPath] = useState('');
  const [showAdvancedPaths, setShowAdvancedPaths] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [rawJson, setRawJson] = useState('');
  const [rawMode, setRawMode] = useState(false);

  // Virtual Routes & Multi-Node Health
  const [routes, setRoutes] = useState<ModelRoute[]>([]);
  const [remotePools, setRemotePools] = useState<RemotePoolStatus[]>([]);
  const [probing, setProbing] = useState(false);
  const [savingRoutes, setSavingRoutes] = useState(false);

  // Hugging Face GGUF Puller
  const [hfQuery, setHfQuery] = useState('unsloth Qwen');
  const [hfSearching, setHfSearching] = useState(false);
  const [hfRepos, setHfRepos] = useState<{ id: string; downloads: number; likes: number; last_modified: string }[]>([]);
  const [hfSelectedRepo, setHfSelectedRepo] = useState('');
  const [hfFilesLoading, setHfFilesLoading] = useState(false);
  const [hfFiles, setHfFiles] = useState<{ path: string; size_bytes: number; size_gb: number; is_mmproj: boolean; url: string }[]>([]);
  const [hfAutoReg, setHfAutoReg] = useState(true);
  const [hfShowIncompatible, setHfShowIncompatible] = useState(false);
  const [hfToken, setHfToken] = useState('');
  const [pullDisk, setPullDisk] = useState<{ dir: string; total_gb: number; free_gb: number; available_gb: number } | null>(null);
  const [pullJobs, setPullJobs] = useState<Awaited<ReturnType<typeof heliosApi.getPullJobs>>['jobs']>([]);

  const [scanDir, setScanDir] = useState('/models');
  const [scanning, setScanning] = useState(false);
  const [discovered, setDiscovered] = useState<DiscoveredBundle[]>([]);

  const [yamlText, setYamlText] = useState('');
  const [yamlPreview, setYamlPreview] = useState<HubConfig | null>(null);

  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  const loadConfig = async () => {
    try {
      const res = await heliosApi.getConfig();
      setConfig(res.config);
      setConfigPath(res.config_path || '');
      setScanDir(res.config.models_scan_dir || '/models');
      setRawJson(JSON.stringify(res.config, null, 2));
      if (!selectedId && res.config.models.length > 0) {
        setSelectedId(res.config.models[0].id);
      }
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    }
  };

  const loadRoutes = async () => {
    try {
      const snap = await heliosApi.getRoutes();
      setRoutes(snap.routes || []);
      setRemotePools(snap.remote_pools || []);
    } catch {
      // Ignore if standalone
    }
  };

  const loadPulls = async () => {
    try {
      const res = await heliosApi.getPullJobs();
      setPullDisk(res.disk);
      setPullJobs(res.jobs || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadConfig();
    loadRoutes();
    loadPulls();
  }, []);

  useEffect(() => {
    if (subTab !== 'pull') return;
    void loadPulls();
    const id = window.setInterval(() => void loadPulls(), 1500);
    return () => window.clearInterval(id);
  }, [subTab]);

  const handleHfSearch = async (qOverride?: string) => {
    const q = (qOverride ?? hfQuery).trim();
    setHfSearching(true);
    setToast(null);
    try {
      const res = await heliosApi.searchHfModels(q, 15);
      if (!res.ok) setToast({ kind: 'err', text: res.error || 'Search failed' });
      setHfRepos(res.results || []);
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setHfSearching(false);
    }
  };

  const handleSelectHfRepo = async (repoId: string) => {
    setHfSelectedRepo(repoId);
    setHfFilesLoading(true);
    setHfFiles([]);
    setToast(null);
    try {
      const res = await heliosApi.listHfFiles(repoId);
      if (!res.ok) setToast({ kind: 'err', text: res.error || 'Failed to list files' });
      setHfFiles(res.files || []);
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setHfFilesLoading(false);
    }
  };

  const handleStartPull = async (repoId: string, f: { path: string; size_bytes: number }) => {
    setToast(null);
    try {
      await heliosApi.startPull({
        repo_id: repoId,
        filename: f.path,
        size_bytes: f.size_bytes,
        auto_register: hfAutoReg,
        hf_token: hfToken.trim() || undefined,
      });
      await loadPulls();
      setToast({ kind: 'ok', text: `Started pulling ${repoId}/${f.path}` });
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    }
  };

  const handleSaveRoutes = async () => {
    setSavingRoutes(true);
    setToast(null);
    try {
      const clean = routes
        .map((r) => ({
          name: r.name.trim(),
          strategy: r.strategy || 'fallback',
          targets: r.targets.map((t) => t.trim()).filter(Boolean),
        }))
        .filter((r) => r.name && r.targets.length > 0);
      const snap = await heliosApi.saveRoutes(clean);
      setRoutes(snap.routes || []);
      setRemotePools(snap.remote_pools || []);
      await loadConfig();
      await onConfigSaved();
      setToast({ kind: 'ok', text: `Saved ${snap.routes.length} virtual route(s) and hot-reloaded.` });
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSavingRoutes(false);
    }
  };

  const handleProbePools = async (modelId?: string) => {
    setProbing(true);
    setToast(null);
    try {
      const res = await heliosApi.probeRemoteNodes(modelId);
      setRemotePools(res.snapshot.remote_pools || []);
      const healthyN = res.results.filter((r) => r.healthy).length;
      setToast({
        kind: healthyN === res.results.length ? 'ok' : 'err',
        text: `Probed ${res.results.length} node(s): ${healthyN} healthy, ${res.results.length - healthyN} unhealthy.`,
      });
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setProbing(false);
    }
  };

  const addRoutePreset = (name: string, strategy: 'fallback' | 'round_robin' = 'fallback') => {
    const modelIds = (config?.models || []).filter((m) => m.runner !== 'npu').map((m) => m.id);
    const defaultTarget = modelIds[0] || '';
    if (routes.some((r) => r.name === name)) return;
    setRoutes((prev) => [...prev, { name, strategy, targets: defaultTarget ? [defaultTarget] : [] }]);
  };

  const activeProfile = config?.models.find((m) => m.id === selectedId) || null;

  const updateProfile = (patch: Partial<ModelProfile>) => {
    if (!config || !selectedId) return;
    const next: HubConfig = {
      ...config,
      models: config.models.map((m) => (m.id === selectedId ? { ...m, ...patch } : m)),
    };
    setConfig(next);
    setRawJson(JSON.stringify(next, null, 2));
    if (patch.id && patch.id !== selectedId) setSelectedId(patch.id);
  };

  const addNewProfile = (base: ModelProfile = BLANK_PROFILE) => {
    if (!config) return;
    let id = base.id;
    let n = 1;
    while (config.models.some((m) => m.id === id)) {
      id = `${base.id}-${++n}`;
    }
    const created: ModelProfile = { ...base, id };
    const next: HubConfig = { ...config, models: [...config.models, created] };
    setConfig(next);
    setRawJson(JSON.stringify(next, null, 2));
    setSelectedId(created.id);
    setSubTab('profiles');
    setRawMode(false);
  };

  const deleteProfile = (id: string) => {
    if (!config) return;
    const rem = config.models.filter((m) => m.id !== id);
    const next: HubConfig = { ...config, models: rem };
    setConfig(next);
    setRawJson(JSON.stringify(next, null, 2));
    setSelectedId(rem[0]?.id ?? null);
  };

  const handleSave = async () => {
    if (!config) return;
    setSaving(true);
    setToast(null);
    try {
      const payload: HubConfig = rawMode ? (JSON.parse(rawJson) as HubConfig) : config;
      const res = await heliosApi.saveConfig(payload);
      setConfig(res.config);
      setRawJson(JSON.stringify(res.config, null, 2));
      await onConfigSaved();
      setToast({ kind: 'ok', text: 'Saved and hot-reloaded configuration.' });
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSaving(false);
    }
  };

  const handleScan = async () => {
    setScanning(true);
    setToast(null);
    try {
      const res = await heliosApi.scanModels(scanDir);
      setDiscovered(res.discovered || []);
      setToast({ kind: 'ok', text: `Found ${res.discovered.length} model bundle(s) in ${res.dir}.` });
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setScanning(false);
    }
  };

  const handleImportYaml = async (apply: boolean, merge = true) => {
    if (!yamlText.trim()) return;
    setSaving(true);
    setToast(null);
    try {
      const res = await heliosApi.importLlamaSwap(yamlText, apply, merge);
      setYamlPreview(res.config);
      if (apply) {
        await loadConfig();
        await onConfigSaved();
        setToast({ kind: 'ok', text: `Imported and applied ${res.imported_count} model(s).` });
      } else {
        setToast({ kind: 'ok', text: `Parsed ${res.imported_count} model(s). Review below to apply.` });
      }
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1200px] px-4 sm:px-6 py-7 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight">Registry</h1>
          <p className="mt-0.5 text-[13px] font-mono" style={{ color: 'var(--ink-secondary)' }}>
            {hubMode
              ? configPath || 'helios.json'
              : 'Single-model --serve mode (start with --config helios.json for persistence)'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex rounded-md border p-0.5"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
          >
            {(
              [
                ['profiles', 'Profiles', Sliders],
                ['routes', 'Routes & Pools', GitBranch],
                ['pull', 'Pull from HF', Download],
              ] as const
            ).map(([id, label, Icon]) => {
              const active = subTab === id || (id === 'profiles' && (subTab === 'scanner' || subTab === 'import'));
              return (
                <button
                  key={id}
                  onClick={() => setSubTab(id)}
                  className="inline-flex items-center gap-1.5 rounded-[4px] px-3 py-1.5 text-[13px] font-medium transition-colors cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                    color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                  }}
                >
                  <Icon className="h-3.5 w-3.5" style={{ color: active ? 'var(--accent-text)' : undefined }} />
                  {label}
                </button>
              );
            })}
          </div>

          {hubMode && subTab === 'profiles' && (
            <button onClick={handleSave} disabled={saving} className="h-btn h-btn-primary px-3.5 py-2">
              {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
              Save & reload
            </button>
          )}
          {hubMode && subTab === 'routes' && (
            <button onClick={handleSaveRoutes} disabled={savingRoutes} className="h-btn h-btn-primary px-3.5 py-2">
              {savingRoutes ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
              Save routes
            </button>
          )}
        </div>
      </div>

      {toast && (
        <div
          role="status"
          className="flex items-center justify-between rounded-[10px] border px-4 py-2.5 text-[13px]"
          style={{
            backgroundColor: toast.kind === 'err' ? 'var(--status-err-soft)' : 'var(--status-ok-soft)',
            borderColor: toast.kind === 'err' ? 'var(--status-err-border)' : 'var(--status-ok-border)',
            color: toast.kind === 'err' ? 'var(--status-err-text)' : 'var(--status-ok-text)',
          }}
        >
          <span>{toast.text}</span>
          <button onClick={() => setToast(null)} className="text-[12px] underline cursor-pointer">
            Dismiss
          </button>
        </div>
      )}

      {/* SUBTAB 1: PROFILES */}
      {subTab === 'profiles' && config && (
        <div className="space-y-4">
          <div className="h-panel grid grid-cols-1 sm:grid-cols-4 gap-3 p-4">
            <label className="space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                RAM headroom (GiB)
              </span>
              <input
                type="number"
                step="0.5"
                value={config.ram_headroom_gb}
                onChange={(e) => {
                  const next = { ...config, ram_headroom_gb: Number(e.target.value) };
                  setConfig(next);
                  setRawJson(JSON.stringify(next, null, 2));
                }}
                className="h-input w-full px-2.5 py-1.5 font-mono tabular-nums"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                Scan directory
              </span>
              <input
                value={config.models_scan_dir}
                onChange={(e) => {
                  const next = { ...config, models_scan_dir: e.target.value };
                  setConfig(next);
                  setRawJson(JSON.stringify(next, null, 2));
                }}
                className="h-input w-full px-2.5 py-1.5 font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                Compaction socket dir
              </span>
              <input
                value={config.compact_dir}
                onChange={(e) => {
                  const next = { ...config, compact_dir: e.target.value };
                  setConfig(next);
                  setRawJson(JSON.stringify(next, null, 2));
                }}
                className="h-input w-full px-2.5 py-1.5 font-mono"
              />
            </label>
            <div className="flex flex-wrap items-end justify-end gap-1.5">
              <button
                onClick={() => setSubTab('scanner')}
                className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]"
                title="Scan /models directory for GGUF bundles"
              >
                <FolderSearch className="h-3.5 w-3.5" />
                Scan
              </button>
              <button
                onClick={() => setSubTab('import')}
                className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]"
                title="Import llama-swap YAML configuration"
              >
                <Upload className="h-3.5 w-3.5" />
                Import
              </button>
              <button
                onClick={() => setRawMode((v) => !v)}
                className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]"
                style={
                  rawMode
                    ? {
                        backgroundColor: 'var(--accent-soft)',
                        borderColor: 'var(--accent-border)',
                        color: 'var(--accent-text)',
                      }
                    : undefined
                }
              >
                <Code2 className="h-3.5 w-3.5" />
                {rawMode ? 'Visual' : 'JSON'}
              </button>
            </div>
          </div>

          {rawMode ? (
            <div className="h-panel p-4">
              <textarea
                value={rawJson}
                onChange={(e) => setRawJson(e.target.value)}
                aria-label="Raw helios.json editor"
                spellCheck={false}
                className="h-input h-[520px] w-full p-3.5 font-mono text-[12.5px]"
              />
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* Profile List */}
              <div className="lg:col-span-4 h-panel p-3 space-y-2">
                <div className="flex items-center justify-between px-1 pb-1">
                  <span className="text-[13px] font-semibold">Profiles ({config.models.length})</span>
                  <button
                    onClick={() => addNewProfile()}
                    className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
                  >
                    <Plus className="h-3.5 w-3.5" /> Add
                  </button>
                </div>
                <div className="space-y-1 max-h-[540px] overflow-y-auto">
                  {config.models.map((m) => {
                    const active = selectedId === m.id;
                    const { title: shortTitle } = splitModelDisplayName(m.display_name, m.id);
                    return (
                      <button
                        key={m.id}
                        onClick={() => {
                          setSelectedId(m.id);
                          setShowAdvancedPaths(
                            Boolean(m.ple_path || m.mtp_path || m.mmproj_path || m.dflash_dir)
                          );
                        }}
                        className="w-full rounded-md px-3 py-2 text-left transition-colors flex items-center justify-between border cursor-pointer"
                        style={{
                          backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                          borderColor: active ? 'var(--accent-border)' : 'transparent',
                          color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                        }}
                      >
                        <div className="min-w-0">
                          <div className="truncate text-[13.5px] font-medium" title={m.display_name || m.id}>
                            {shortTitle}
                          </div>
                          <div className="font-mono text-[12px] truncate" style={{ color: 'var(--ink-muted)' }}>
                            {m.id} · {m.runner}
                          </div>
                        </div>
                        <span className="shrink-0 font-mono text-[12px] tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                          {m.estimated_ram_gb}G
                        </span>
                      </button>
                    );
                  })}
                  {config.models.length === 0 && (
                    <div className="py-10 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                      No profiles configured.
                    </div>
                  )}
                </div>
              </div>

              {/* Form Editor */}
              <div className="lg:col-span-8 h-panel p-5">
                {!activeProfile ? (
                  <div className="py-20 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                    Select a profile on the left to edit.
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div
                      className="flex items-center justify-between border-b pb-3"
                      style={{ borderColor: 'var(--border-subtle)' }}
                    >
                      <div>
                        <h3 className="text-[15px] font-semibold">
                          {activeProfile.display_name || activeProfile.id}
                        </h3>
                        <p className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                          {activeProfile.id}
                        </p>
                      </div>
                      <button
                        onClick={() => deleteProfile(activeProfile.id)}
                        className="h-btn h-btn-danger px-2.5 py-1.5 text-[12px]"
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Delete
                      </button>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Model ID</span>
                        <input
                          value={activeProfile.id}
                          onChange={(e) => updateProfile({ id: e.target.value })}
                          className="h-input w-full px-2.5 py-1.5 font-mono"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Display name</span>
                        <input
                          value={activeProfile.display_name}
                          onChange={(e) => updateProfile({ display_name: e.target.value })}
                          className="h-input w-full px-2.5 py-1.5"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Runner</span>
                        <select
                          value={activeProfile.runner}
                          onChange={(e) => updateProfile({ runner: e.target.value as ModelProfile['runner'] })}
                          className="h-input w-full px-2.5 py-1.5"
                        >
                          <option value="helios">helios (Native GPU engine)</option>
                          <option value="command">command (External binary)</option>
                          <option value="proxy">proxy (External HTTP service)</option>
                          <option value="npu">npu (Embedded NPU)</option>
                        </select>
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Memory tier</span>
                        <select
                          value={activeProfile.tier}
                          onChange={(e) => updateProfile({ tier: e.target.value as ModelProfile['tier'] })}
                          className="h-input w-full px-2.5 py-1.5"
                        >
                          <option value="heavy">heavy (Exclusive large GPU model)</option>
                          <option value="standard">standard (Primary GPU model)</option>
                          <option value="light">light (Coexists when RAM allows)</option>
                          <option value="cpu_npu">cpu_npu (Never evicted)</option>
                        </select>
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Aliases (comma-separated)</span>
                        <input
                          value={(activeProfile.aliases || []).join(', ')}
                          onChange={(e) =>
                            updateProfile({
                              aliases: e.target.value
                                .split(',')
                                .map((s) => s.trim())
                                .filter(Boolean),
                            })
                          }
                          placeholder="default, helios, qwen3.8-fn"
                          className="h-input w-full px-2.5 py-1.5 font-mono"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Exclusive group</span>
                        <input
                          value={activeProfile.exclusive_group}
                          onChange={(e) => updateProfile({ exclusive_group: e.target.value })}
                          placeholder="chat-llm"
                          className="h-input w-full px-2.5 py-1.5 font-mono"
                        />
                      </label>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Est. RAM (GiB)</span>
                        <input
                          type="number"
                          step="1"
                          value={activeProfile.estimated_ram_gb}
                          onChange={(e) => updateProfile({ estimated_ram_gb: Number(e.target.value) })}
                          className="h-input w-full px-2.5 py-1.5 font-mono tabular-nums"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Context</span>
                        <input
                          type="number"
                          step="8192"
                          value={activeProfile.context_length}
                          onChange={(e) => updateProfile({ context_length: Number(e.target.value) })}
                          className="h-input w-full px-2.5 py-1.5 font-mono tabular-nums"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Idle TTL (s)</span>
                        <input
                          type="number"
                          value={activeProfile.ttl_seconds}
                          onChange={(e) => updateProfile({ ttl_seconds: Number(e.target.value) })}
                          className="h-input w-full px-2.5 py-1.5 font-mono tabular-nums"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Timeout (s)</span>
                        <input
                          type="number"
                          value={activeProfile.startup_timeout_s}
                          onChange={(e) => updateProfile({ startup_timeout_s: Number(e.target.value) })}
                          className="h-input w-full px-2.5 py-1.5 font-mono tabular-nums"
                        />
                      </label>
                    </div>

                    {activeProfile.runner === 'helios' && (() => {
                      const sidecarCount = [
                        activeProfile.ple_path,
                        activeProfile.mtp_path,
                        activeProfile.mmproj_path,
                        activeProfile.dflash_dir,
                      ].filter((v) => Boolean(v && v.trim())).length;
                      const expanded = showAdvancedPaths || sidecarCount > 0;
                      return (
                      <div
                        className="space-y-3 rounded-md border p-3.5"
                        style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                      >
                        <div className="text-[13px] font-semibold">Helios engine options</div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                          <label className="space-y-1 sm:col-span-2">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Main GGUF path</span>
                            <input
                              value={activeProfile.model_path || ''}
                              onChange={(e) => updateProfile({ model_path: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Quant profile</span>
                            <select
                              value={activeProfile.quant_profile || 'q4-fast'}
                              onChange={(e) => updateProfile({ quant_profile: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5"
                            >
                              <option value="q4-fast">q4-fast</option>
                              <option value="q4">q4</option>
                              <option value="hybrid">hybrid</option>
                              <option value="q8">q8</option>
                            </select>
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>KV quant / PLE mode</span>
                            <div className="grid grid-cols-2 gap-2">
                              <select
                                value={activeProfile.kv_quant || 'q8_0'}
                                onChange={(e) => updateProfile({ kv_quant: e.target.value })}
                                className="h-input px-2 py-1.5"
                              >
                                <option value="q8_0">kv=q8_0</option>
                                <option value="fp16">kv=fp16</option>
                              </select>
                              <select
                                value={activeProfile.ple_mode || 'nvme'}
                                onChange={(e) => updateProfile({ ple_mode: e.target.value })}
                                className="h-input px-2 py-1.5"
                              >
                                <option value="nvme">ple=nvme</option>
                                <option value="ram">ple=ram</option>
                                <option value="lazy">ple=lazy</option>
                              </select>
                            </div>
                          </label>
                        </div>

                        <div className="border-t pt-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                          <button
                            type="button"
                            onClick={() => setShowAdvancedPaths((v) => !v)}
                            aria-expanded={expanded}
                            className="flex w-full items-center justify-between text-[12.5px] font-medium cursor-pointer"
                            style={{ color: 'var(--ink-secondary)' }}
                          >
                            <span className="inline-flex items-center gap-1.5">
                              {expanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                              Advanced &amp; Sidecar Paths
                            </span>
                            <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                              {sidecarCount > 0 ? `${sidecarCount} configured` : 'Optional'}
                            </span>
                          </button>

                          {expanded && (
                            <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-3">
                              <label className="space-y-1">
                                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>PLE / Engram GGUF</span>
                                <input
                                  value={activeProfile.ple_path || ''}
                                  onChange={(e) => updateProfile({ ple_path: e.target.value })}
                                  placeholder="Optional path..."
                                  className="h-input w-full px-2.5 py-1.5 font-mono"
                                />
                              </label>
                              <label className="space-y-1">
                                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>MTP sidecar GGUF</span>
                                <input
                                  value={activeProfile.mtp_path || ''}
                                  onChange={(e) => updateProfile({ mtp_path: e.target.value })}
                                  placeholder="Optional path..."
                                  className="h-input w-full px-2.5 py-1.5 font-mono"
                                />
                              </label>
                              <label className="space-y-1">
                                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Vision mmproj GGUF</span>
                                <input
                                  value={activeProfile.mmproj_path || ''}
                                  onChange={(e) =>
                                    updateProfile({
                                      mmproj_path: e.target.value,
                                      capabilities: { ...activeProfile.capabilities, vision: !!e.target.value.trim() },
                                    })
                                  }
                                  placeholder="Optional path..."
                                  className="h-input w-full px-2.5 py-1.5 font-mono"
                                />
                              </label>
                              <label className="space-y-1">
                                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>DFlash2 directory</span>
                                <input
                                  value={activeProfile.dflash_dir || ''}
                                  onChange={(e) => updateProfile({ dflash_dir: e.target.value })}
                                  placeholder="Optional directory..."
                                  className="h-input w-full px-2.5 py-1.5 font-mono"
                                />
                              </label>
                            </div>
                          )}
                        </div>
                      </div>
                      );
                    })()}

                    {activeProfile.runner === 'command' && (
                      <label className="block space-y-1">
                        <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                          Command (use <code>{'${PORT}'}</code>)
                        </span>
                        <input
                          value={activeProfile.command || ''}
                          onChange={(e) => updateProfile({ command: e.target.value })}
                          placeholder="/usr/local/bin/llama-server -m /models/foo.gguf --host 127.0.0.1 --port ${PORT}"
                          className="h-input w-full px-2.5 py-2 font-mono"
                        />
                      </label>
                    )}

                    {activeProfile.runner === 'proxy' && (
                      <div className="space-y-3">
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Primary proxy URL</span>
                            <input
                              value={activeProfile.proxy_url || ''}
                              onChange={(e) => updateProfile({ proxy_url: e.target.value })}
                              placeholder="http://node1:8080"
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Health check path</span>
                            <input
                              value={activeProfile.health_path || '/health'}
                              onChange={(e) => updateProfile({ health_path: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                        </div>
                        <label className="block space-y-1">
                          <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                            Multi-node worker pool URLs (one per line, round-robin with health failover)
                          </span>
                          <textarea
                            rows={3}
                            value={(activeProfile.proxy_urls || []).join('\n')}
                            onChange={(e) =>
                              updateProfile({
                                proxy_urls: e.target.value
                                  .split('\n')
                                  .map((s) => s.trim())
                                  .filter(Boolean),
                              })
                            }
                            placeholder={'http://100.64.0.10:8080\nhttp://100.64.0.11:8080'}
                            className="h-input w-full px-2.5 py-1.5 font-mono text-[12.5px]"
                          />
                        </label>
                      </div>
                    )}

                    <label className="block space-y-1">
                      <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                        Fallback models (comma-separated IDs tried in order if this model fails to load)
                      </span>
                      <input
                        value={(activeProfile.fallback_models || []).join(', ')}
                        onChange={(e) =>
                          updateProfile({
                            fallback_models: e.target.value
                              .split(',')
                              .map((s) => s.trim())
                              .filter(Boolean),
                          })
                        }
                        placeholder="qwen3.5-2b, backup-model-id"
                        className="h-input w-full px-2.5 py-1.5 font-mono text-[12.5px]"
                      />
                    </label>

                    <div className="flex flex-wrap gap-5 pt-1 text-[13px]">
                      {(
                        [
                          ['preload', 'Preload on start'],
                          ['pinned', 'Pinned'],
                          ['compact_before_load', 'Compact RAM before load'],
                        ] as const
                      ).map(([k, lbl]) => (
                        <label key={k} className="inline-flex items-center gap-2 cursor-pointer" style={{ color: 'var(--ink-secondary)' }}>
                          <input
                            type="checkbox"
                            checked={Boolean(activeProfile[k])}
                            onChange={(e) => updateProfile({ [k]: e.target.checked })}
                            style={{ accentColor: 'var(--accent)' }}
                          />
                          {lbl}
                        </label>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* SUBTAB 2: VIRTUAL ROUTES & MULTI-NODE POOLS */}
      {subTab === 'routes' && (
        <div className="space-y-5">
          {/* Virtual Model Routes */}
          <div className="h-panel p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[15px] font-semibold flex items-center gap-2">
                  <GitBranch className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                  Virtual Model Routes &amp; Failover Chains
                </h2>
                <p className="text-[12.5px] mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
                  Map friendly names (e.g. <code>default</code>, <code>coding</code>, <code>fast</code>,{' '}
                  <code>claude-sonnet-4-5</code>) to ordered fallback chains or round-robin pools.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {(['default', 'coding', 'fast', 'claude-sonnet-4-5'] as const).map((preset) => (
                  <button
                    key={preset}
                    onClick={() => addRoutePreset(preset, preset === 'fast' ? 'round_robin' : 'fallback')}
                    disabled={routes.some((r) => r.name === preset)}
                    className="h-btn h-btn-ghost px-2.5 py-1 text-[12px] font-mono"
                  >
                    + {preset}
                  </button>
                ))}
                <button
                  onClick={() => {
                    const firstM = (config?.models || []).find((m) => m.runner !== 'npu')?.id || '';
                    setRoutes((prev) => [
                      ...prev,
                      { name: `route-${prev.length + 1}`, strategy: 'fallback', targets: firstM ? [firstM] : [] },
                    ]);
                  }}
                  className="h-btn h-btn-secondary px-3 py-1.5 text-[12.5px]"
                >
                  <Plus className="h-3.5 w-3.5" />
                  New route
                </button>
              </div>
            </div>

            {routes.length === 0 ? (
              <div
                className="rounded-md border border-dashed p-8 text-center text-[13px]"
                style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-muted)' }}
              >
                No virtual routes configured yet. Click a preset above (like <code>coding</code> or{' '}
                <code>default</code>) to create one.
              </div>
            ) : (
              <div className="space-y-3">
                {routes.map((route, rIdx) => {
                  const allIds = (config?.models || []).map((m) => m.id);
                  const availableToAdd = allIds.filter((id) => !route.targets.includes(id));
                  return (
                    <div
                      key={rIdx}
                      className="rounded-md border p-3.5 space-y-3"
                      style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                    >
                      <div className="flex flex-wrap items-center gap-3">
                        <input
                          value={route.name}
                          onChange={(e) =>
                            setRoutes((prev) =>
                              prev.map((r, i) => (i === rIdx ? { ...r, name: e.target.value } : r))
                            )
                          }
                          placeholder="Route alias (e.g. coding)"
                          className="h-input px-2.5 py-1.5 font-mono text-[13px] w-56"
                        />
                        <select
                          value={route.strategy || 'fallback'}
                          onChange={(e) =>
                            setRoutes((prev) =>
                              prev.map((r, i) => (i === rIdx ? { ...r, strategy: e.target.value } : r))
                            )
                          }
                          className="h-input px-2.5 py-1.5 text-[13px]"
                        >
                          <option value="fallback">Ordered Fallback</option>
                          <option value="round_robin">Round-Robin Pool</option>
                        </select>
                        <div className="flex-1" />
                        <button
                          onClick={() => setRoutes((prev) => prev.filter((_, i) => i !== rIdx))}
                          className="h-btn h-btn-ghost px-2 py-1 text-[12px]"
                          style={{ color: 'var(--status-err-text)' }}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          Delete
                        </button>
                      </div>

                      <div className="space-y-1.5">
                        <div className="text-[12px] font-medium" style={{ color: 'var(--ink-muted)' }}>
                          Target chain (tried in order)
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          {route.targets.map((tid, tIdx) => (
                            <div
                              key={`${tid}-${tIdx}`}
                              className="inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-[12.5px]"
                              style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
                            >
                              <span style={{ color: 'var(--ink-muted)' }}>{tIdx + 1}.</span>
                              <span>{tid}</span>
                              {tIdx > 0 && (
                                <button
                                  title="Move up"
                                  onClick={() =>
                                    setRoutes((prev) =>
                                      prev.map((r, i) => {
                                        if (i !== rIdx) return r;
                                        const arr = [...r.targets];
                                        [arr[tIdx - 1], arr[tIdx]] = [arr[tIdx], arr[tIdx - 1]];
                                        return { ...r, targets: arr };
                                      })
                                    )
                                  }
                                  className="cursor-pointer opacity-70 hover:opacity-100"
                                >
                                  <ArrowUp className="h-3 w-3" />
                                </button>
                              )}
                              {tIdx + 1 < route.targets.length && (
                                <button
                                  title="Move down"
                                  onClick={() =>
                                    setRoutes((prev) =>
                                      prev.map((r, i) => {
                                        if (i !== rIdx) return r;
                                        const arr = [...r.targets];
                                        [arr[tIdx + 1], arr[tIdx]] = [arr[tIdx], arr[tIdx + 1]];
                                        return { ...r, targets: arr };
                                      })
                                    )
                                  }
                                  className="cursor-pointer opacity-70 hover:opacity-100"
                                >
                                  <ArrowDown className="h-3 w-3" />
                                </button>
                              )}
                              <button
                                title="Remove target"
                                onClick={() =>
                                  setRoutes((prev) =>
                                    prev.map((r, i) =>
                                      i === rIdx
                                        ? { ...r, targets: r.targets.filter((_, k) => k !== tIdx) }
                                        : r
                                    )
                                  )
                                }
                                className="cursor-pointer opacity-70 hover:opacity-100 ml-0.5"
                              >
                                ×
                              </button>
                            </div>
                          ))}

                          {availableToAdd.length > 0 && (
                            <select
                              value=""
                              onChange={(e) => {
                                const val = e.target.value;
                                if (!val) return;
                                setRoutes((prev) =>
                                  prev.map((r, i) =>
                                    i === rIdx ? { ...r, targets: [...r.targets, val] } : r
                                  )
                                );
                              }}
                              className="h-input px-2 py-1 text-[12px] font-mono"
                            >
                              <option value="">+ Add target model…</option>
                              {availableToAdd.map((id) => (
                                <option key={id} value={id}>
                                  {id}
                                </option>
                              ))}
                            </select>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Multi-Node Remote Worker Pools & Live Health */}
          <div className="h-panel p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[15px] font-semibold flex items-center gap-2">
                  <Server className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                  Multi-Node Remote Pools &amp; Live Health
                </h2>
                <p className="text-[12.5px] mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
                  Health status and failover cooldowns for all <code>proxy</code> runner models with{' '}
                  <code>proxy_url</code> / <code>proxy_urls</code>.
                </p>
              </div>
              <button
                onClick={() => handleProbePools()}
                disabled={probing || remotePools.length === 0}
                className="h-btn h-btn-secondary px-3 py-1.5 text-[12.5px]"
              >
                {probing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Activity className="h-3.5 w-3.5" />}
                Probe all nodes
              </button>
            </div>

            {remotePools.length === 0 ? (
              <div
                className="rounded-md border border-dashed p-6 text-center text-[13px]"
                style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-muted)' }}
              >
                No remote proxy pools configured. Create a <code>proxy</code> profile in the Profiles tab with one or
                more <code>proxy_urls</code> to monitor and load-balance remote Helios or OpenAI-compatible nodes.
              </div>
            ) : (
              <div className="space-y-3">
                {remotePools.map((pool) => (
                  <div
                    key={pool.model_id}
                    className="rounded-md border p-3.5 space-y-2.5"
                    style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-[13.5px]">{pool.display_name}</span>
                        <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                          {pool.model_id} · {pool.nodes.length} node(s) · {pool.health_path}
                        </span>
                      </div>
                      <button
                        onClick={() => handleProbePools(pool.model_id)}
                        disabled={probing}
                        className="h-btn h-btn-ghost px-2.5 py-1 text-[12px]"
                      >
                        Probe
                      </button>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      {pool.nodes.map((node) => (
                        <div
                          key={node.url}
                          className="flex items-center justify-between gap-2 rounded border px-3 py-2 text-[12.5px]"
                          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span
                              className="h-2 w-2 rounded-full shrink-0"
                              style={{
                                backgroundColor: node.healthy ? 'var(--status-ok)' : 'var(--status-err)',
                              }}
                            />
                            <span className="font-mono truncate">{node.url}</span>
                          </div>
                          <div className="flex items-center gap-2 shrink-0 font-mono text-[12px]">
                            {node.latency_ms >= 0 && (
                              <span style={{ color: 'var(--ink-muted)' }}>{node.latency_ms.toFixed(0)}ms</span>
                            )}
                            {node.cooldown_remaining_s > 0 ? (
                              <span
                                className="rounded px-1.5 py-0.5"
                                style={{
                                  backgroundColor: 'var(--status-err-soft)',
                                  color: 'var(--status-err-text)',
                                }}
                              >
                                Cooldown {node.cooldown_remaining_s}s
                              </span>
                            ) : node.healthy ? (
                              <span
                                className="rounded px-1.5 py-0.5"
                                style={{
                                  backgroundColor: 'var(--status-ok-soft)',
                                  color: 'var(--status-ok-text)',
                                }}
                              >
                                Healthy
                              </span>
                            ) : (
                              <span
                                className="rounded px-1.5 py-0.5"
                                style={{
                                  backgroundColor: 'var(--status-err-soft)',
                                  color: 'var(--status-err-text)',
                                }}
                              >
                                {node.last_error || 'Unhealthy'}
                              </span>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* SUBTAB 3: HUGGING FACE GGUF MODEL PULLER */}
      {subTab === 'pull' && (
        <div className="space-y-5">
          {/* Disk space + Search bar */}
          <div className="h-panel p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Download className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                <h2 className="text-[15px] font-semibold">Hugging Face GGUF Puller</h2>
              </div>
              {pullDisk && (
                <div className="inline-flex items-center gap-2 font-mono text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                  <HardDrive className="h-3.5 w-3.5" />
                  <span>
                    {pullDisk.dir}: <strong style={{ color: 'var(--ink)' }}>{pullDisk.available_gb.toFixed(1)} GiB free</strong> /{' '}
                    {pullDisk.total_gb.toFixed(0)} GiB
                  </span>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                value={hfQuery}
                onChange={(e) => setHfQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void handleHfSearch();
                }}
                placeholder="Search Hugging Face GGUF repos (e.g. unsloth Qwen3, bartowski Llama)..."
                className="h-input flex-1 min-w-[240px] px-3 py-2"
              />
              <button onClick={() => void handleHfSearch()} disabled={hfSearching} className="h-btn h-btn-primary px-4 py-2">
                {hfSearching ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
                Search HF
              </button>
              <button
                onClick={() => {
                  if (hfQuery.includes('/')) void handleSelectHfRepo(hfQuery.trim());
                }}
                disabled={!hfQuery.includes('/') || hfFilesLoading}
                className="h-btn h-btn-secondary px-3 py-2 text-[12.5px]"
                title="Load files directly from an exact org/repo"
              >
                Open org/repo
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 text-[12px]">
              <div className="flex flex-wrap items-center gap-1.5">
                {(
                  [
                    ['Muse Glimmer 1.5', 'unsloth/Muse-Glimmer-1.5-30B-GGUF'],
                    ['Mistral 5 Nano', 'unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF'],
                    ['Mistral 5 Nano Uncensored', 'AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF'],
                  ] as const
                ).map(([label, repo]) => (
                  <button
                    key={repo}
                    onClick={() => {
                      setHfQuery(repo);
                      void handleSelectHfRepo(repo);
                    }}
                    className="h-btn h-btn-secondary px-2 py-0.5 text-[12px] font-mono"
                    title={`Open ${repo}`}
                  >
                    ★ {label}
                  </button>
                ))}
                {(['unsloth Qwen', 'bartowski', 'ggml-org', 'Qwen3-Embedding'] as const).map((q) => (
                  <button
                    key={q}
                    onClick={() => {
                      setHfQuery(q);
                      void handleHfSearch(q);
                    }}
                    className="h-btn h-btn-ghost px-2 py-0.5 text-[12px] font-mono"
                  >
                    {q}
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <label className="inline-flex items-center gap-1.5 cursor-pointer" style={{ color: 'var(--ink-secondary)' }}>
                  <input
                    type="checkbox"
                    checked={hfAutoReg}
                    onChange={(e) => setHfAutoReg(e.target.checked)}
                    style={{ accentColor: 'var(--accent)' }}
                  />
                  Auto-create profile on finish
                </label>
                <input
                  type="password"
                  value={hfToken}
                  onChange={(e) => setHfToken(e.target.value)}
                  placeholder="Optional HF_TOKEN (gated repos)"
                  className="h-input px-2.5 py-1 text-[12px] font-mono w-56"
                />
              </div>
            </div>
          </div>

          {/* Search results & GGUF file picker */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-5 h-panel p-3 space-y-2 max-h-[420px] overflow-y-auto">
              <div className="text-[12px] font-semibold px-1" style={{ color: 'var(--ink-secondary)' }}>
                Repositories ({hfRepos.length})
              </div>
              {hfRepos.length === 0 ? (
                <div className="py-12 text-center text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
                  Search Hugging Face or enter an exact <code>org/repo</code> above.
                </div>
              ) : (
                hfRepos.map((r) => {
                  const active = hfSelectedRepo === r.id;
                  return (
                    <button
                      key={r.id}
                      onClick={() => void handleSelectHfRepo(r.id)}
                      className="w-full text-left rounded-md border px-3 py-2 transition-colors cursor-pointer"
                      style={{
                        backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                        borderColor: active ? 'var(--accent)' : 'var(--border-subtle)',
                      }}
                    >
                      <div className="font-mono text-[12.5px] font-medium truncate">{r.id}</div>
                      <div className="text-[12px] font-mono mt-0.5" style={{ color: 'var(--ink-muted)' }}>
                        {r.downloads.toLocaleString()} pulls · {r.likes.toLocaleString()} likes
                      </div>
                    </button>
                  );
                })
              )}
            </div>

            <div className="lg:col-span-7 h-panel p-3 space-y-2 max-h-[420px] overflow-y-auto">
              {(() => {
                const detectArch = (s: string) => {
                  const l = s.toLowerCase();
                  if (l.includes('qwen4') || l.includes('qwen3.8') || l.includes('qwen38')) return 'qwen4exp';
                  if (l.includes('glimmer') || l.includes('muse-glimmer') || l.includes('muse_glimmer')) return 'muse-glimmer';
                  if (l.includes('nemochonk') || l.includes('mistral-5') || l.includes('mistral5')) return 'nemochonk';
                  if (l.includes('dory2') || l.includes('dory-2') || l.includes('dory_2')) return 'dory2';
                  return 'gguf';
                };
                const classify = (repoId: string, f: { path: string; is_mmproj?: boolean }) => {
                  const low = f.path.toLowerCase();
                  const isSidecar = Boolean(f.is_mmproj) || low.includes('mmproj') || low.includes('dflash') || low.includes('mtp') || low.includes('engram');
                  if (isSidecar) return { recommended: false, incompatible: false, note: '' };
                  const arch = detectArch(`${repoId}/${f.path}`);
                  if (arch === 'nemochonk') {
                    if (low.includes('mxfp4') || low.includes('ud-q4_k_xl')) {
                      return { recommended: true, incompatible: false, note: 'Ideal · native MXFP4' };
                    }
                    return { recommended: false, incompatible: true, note: 'Incompatible · requires MXFP4 experts' };
                  }
                  if (arch === 'qwen4exp' || arch === 'muse-glimmer') {
                    if (low.includes('ud-q4_k_xl')) {
                      return { recommended: true, incompatible: false, note: 'Ideal · native q4' };
                    }
                  }
                  if (arch === 'dory2') {
                    if (low.includes('q8_0')) {
                      return { recommended: true, incompatible: false, note: 'Ideal · lossless Q8_0' };
                    }
                  }
                  return { recommended: false, incompatible: false, note: '' };
                };

                const annotated = hfFiles.map((f) => ({ f, meta: classify(hfSelectedRepo, f) }));
                const incompatibleCount = annotated.filter((x) => x.meta.incompatible).length;
                const visible = annotated
                  .filter((x) => hfShowIncompatible || !x.meta.incompatible)
                  .sort((a, b) => Number(b.meta.recommended) - Number(a.meta.recommended) || Number(a.meta.incompatible) - Number(b.meta.incompatible));

                return (
                  <>
                    <div className="flex items-center justify-between gap-2 px-1">
                      <span className="text-[12px] font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                        {hfSelectedRepo ? `GGUF files in ${hfSelectedRepo}` : 'GGUF files'}
                      </span>
                      <div className="flex items-center gap-2">
                        {incompatibleCount > 0 && (
                          <label className="flex items-center gap-1.5 text-[11.5px] cursor-pointer" style={{ color: 'var(--ink-muted)' }}>
                            <input
                              type="checkbox"
                              checked={hfShowIncompatible}
                              onChange={(e) => setHfShowIncompatible(e.target.checked)}
                            />
                            Show incompatible ({incompatibleCount})
                          </label>
                        )}
                        {hfFilesLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: 'var(--accent)' }} />}
                      </div>
                    </div>
                    {hfFiles.length === 0 && !hfFilesLoading ? (
                      <div className="py-12 text-center text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
                        Select a repository on the left to inspect available GGUF quants and sizes.
                      </div>
                    ) : visible.length === 0 ? (
                      <div className="py-10 text-center text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
                        All {incompatibleCount} GGUF file(s) in this repo are incompatible with the native engine.
                      </div>
                    ) : (
                      visible.map(({ f, meta }) => (
                        <div
                          key={f.path}
                          className="flex items-center justify-between gap-3 rounded-md border px-3 py-2 text-[12.5px]"
                          style={{
                            backgroundColor: 'var(--bg-elevated)',
                            borderColor: meta.recommended ? 'var(--accent)' : 'var(--border-subtle)',
                            opacity: meta.incompatible ? 0.65 : 1,
                          }}
                        >
                          <div className="min-w-0">
                            <div className="font-mono truncate">{f.path}</div>
                            <div className="flex flex-wrap items-center gap-2 text-[12px] font-mono mt-0.5" style={{ color: 'var(--ink-muted)' }}>
                              <span>{f.size_gb.toFixed(2)} GiB</span>
                              {meta.recommended && (
                                <span className="rounded px-1.5 py-0.2 font-semibold" style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent-text)' }}>
                                  ★ {meta.note}
                                </span>
                              )}
                              {meta.incompatible && (
                                <span className="rounded px-1.5 py-0.2" style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--err)' }}>
                                  {meta.note}
                                </span>
                              )}
                              {f.is_mmproj && (
                                <span className="rounded px-1.5 py-0.2" style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent-text)' }}>
                                  vision mmproj
                                </span>
                              )}
                              {f.path.toLowerCase().includes('dflash') && (
                                <span className="rounded px-1.5 py-0.2" style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--ok)' }}>
                                  dflash drafter
                                </span>
                              )}
                              {f.path.toLowerCase().includes('mtp') && (
                                <span className="rounded px-1.5 py-0.2" style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--ok)' }}>
                                  mtp drafter
                                </span>
                              )}
                            </div>
                          </div>
                          <button
                            onClick={() => void handleStartPull(hfSelectedRepo, f)}
                            disabled={meta.incompatible}
                            className="h-btn h-btn-primary px-3 py-1 text-[12px] shrink-0 disabled:opacity-40"
                          >
                            <Download className="h-3.5 w-3.5" />
                            Pull
                          </button>
                        </div>
                      ))
                    )}
                  </>
                );
              })()}
            </div>
          </div>

          {/* Active & Recent Pull Jobs */}
          <div className="h-panel p-4 space-y-3">
            <h3 className="text-[14px] font-semibold">Downloads ({pullJobs.length})</h3>
            {pullJobs.length === 0 ? (
              <div className="text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
                No downloads started in this session yet. Downloads resume cleanly via <code>.part</code> files.
              </div>
            ) : (
              <div className="space-y-2.5">
                {pullJobs.map((j) => (
                  <div
                    key={j.id}
                    className="rounded-md border p-3 space-y-2"
                    style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[12.5px]">
                      <span className="font-mono font-medium truncate">
                        {j.repo_id}/{j.filename}
                      </span>
                      <div className="flex items-center gap-2 font-mono text-[12px]">
                        <span style={{ color: 'var(--ink-secondary)' }}>
                          {(j.bytes_downloaded / 1073741824).toFixed(2)}
                          {j.total_bytes > 0 ? ` / ${(j.total_bytes / 1073741824).toFixed(2)} GiB` : ' GiB'}
                        </span>
                        {j.status === 'downloading' && j.speed_mbps > 0 && (
                          <span style={{ color: 'var(--accent-text)' }}>{j.speed_mbps.toFixed(1)} MiB/s</span>
                        )}
                        <span
                          className="rounded px-1.5 py-0.5 uppercase"
                          style={{
                            backgroundColor:
                              j.status === 'completed'
                                ? 'var(--status-ok-soft)'
                                : j.status === 'error'
                                  ? 'var(--status-err-soft)'
                                  : 'var(--bg-surface)',
                            color:
                              j.status === 'completed'
                                ? 'var(--status-ok-text)'
                                : j.status === 'error'
                                  ? 'var(--status-err-text)'
                                  : 'var(--ink-secondary)',
                          }}
                        >
                          {j.status} {j.status === 'downloading' ? `${j.pct.toFixed(0)}%` : ''}
                        </span>
                        {j.status === 'downloading' && (
                          <button
                            onClick={() => void heliosApi.cancelPull(j.id).then(loadPulls)}
                            className="h-btn h-btn-danger px-2 py-0.5 text-[12px]"
                          >
                            Cancel
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: 'var(--bg-canvas)' }}>
                      <div
                        className="h-full transition-all duration-300"
                        style={{
                          width: `${Math.min(100, Math.max(0, j.pct))}%`,
                          backgroundColor: j.status === 'error' ? 'var(--status-err)' : 'var(--accent)',
                        }}
                      />
                    </div>
                    {j.error && (
                      <div className="text-[12px] font-mono" style={{ color: 'var(--status-err-text)' }}>
                        {j.error}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* SUBTAB 2: AUTO-SCANNER (secondary view from Profiles) */}
      {subTab === 'scanner' && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <button onClick={() => setSubTab('profiles')} className="h-btn h-btn-ghost px-2 py-1 text-[12.5px]">
              ← Back to Profiles
            </button>
            <span className="text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
              Auto-discover GGUF, mmproj, dflash &amp; MTP bundles
            </span>
          </div>
          <div className="h-panel flex flex-wrap items-center gap-3 p-4">
            <input
              value={scanDir}
              onChange={(e) => setScanDir(e.target.value)}
              aria-label="Directory to scan"
              placeholder="/models"
              className="h-input flex-1 min-w-[240px] px-3 py-2 font-mono"
            />
            <button onClick={handleScan} disabled={scanning} className="h-btn h-btn-primary px-4 py-2">
              {scanning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FolderSearch className="h-3.5 w-3.5" />}
              Scan directory
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {discovered.map((b) => {
              const exists = config?.models.some((m) => m.model_path === b.model_path || m.id === b.suggested_id);
              return (
                <div key={b.model_path} className="h-panel p-4 flex flex-col justify-between gap-3">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="font-semibold text-[14px] truncate">{b.suggested_id}</h3>
                      <span className="font-mono text-[12px] tabular-nums" style={{ color: 'var(--accent-text)' }}>
                        {b.total_size_gb.toFixed(1)} GB · {b.suggested_tier}
                      </span>
                    </div>
                    <p className="font-mono text-[12px] break-all" style={{ color: 'var(--ink-muted)' }}>
                      {b.model_path}
                    </p>
                    <div className="flex flex-wrap gap-1.5 pt-1 font-mono text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                      <span className="rounded px-1.5 py-0.5" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                        {b.arch_hint}
                      </span>
                      {b.ple_path && (
                        <span className="rounded px-1.5 py-0.5" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                          + PLE
                        </span>
                      )}
                      {b.mtp_path && (
                        <span className="rounded px-1.5 py-0.5" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                          + MTP
                        </span>
                      )}
                      {b.mmproj_path && (
                        <span className="rounded px-1.5 py-0.5" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                          + Vision
                        </span>
                      )}
                      {b.dflash_dir && (
                        <span className="rounded px-1.5 py-0.5" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                          + DFlash2
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex justify-end">
                    <button
                      onClick={() => addNewProfile(b.profile)}
                      className={`h-btn px-3 py-1.5 text-[12px] ${exists ? 'h-btn-secondary' : 'h-btn-primary'}`}
                    >
                      {exists ? <Check className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
                      {exists ? 'Add copy' : 'Add to registry'}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* SUBTAB 3: YAML IMPORTER (secondary view from Profiles) */}
      {subTab === 'import' && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <button onClick={() => setSubTab('profiles')} className="h-btn h-btn-ghost px-2 py-1 text-[12.5px]">
              ← Back to Profiles
            </button>
            <span className="text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
              Import models, aliases, proxy &amp; TTL from llama-swap YAML
            </span>
          </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="h-panel p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-[14px] font-semibold">llama-swap config.yaml</h3>
              <span className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                Maps models, aliases, proxy & TTL
              </span>
            </div>
            <textarea
              value={yamlText}
              onChange={(e) => setYamlText(e.target.value)}
              aria-label="Paste llama-swap YAML"
              placeholder={'models:\n  qwen3.8-flash-next:\n    proxy: http://helios:8096\n    aliases:\n      - default\n    ttl: 0'}
              spellCheck={false}
              className="h-input h-80 w-full p-3 font-mono text-[12.5px]"
            />
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => handleImportYaml(false)}
                disabled={saving || !yamlText.trim()}
                className="h-btn h-btn-secondary px-3.5 py-2"
              >
                Preview JSON
              </button>
              {hubMode && (
                <button
                  onClick={() => handleImportYaml(true, true)}
                  disabled={saving || !yamlText.trim()}
                  className="h-btn h-btn-primary px-3.5 py-2"
                >
                  Merge & apply
                </button>
              )}
            </div>
          </div>

          <div className="h-panel p-4 space-y-3">
            <h3 className="text-[14px] font-semibold">Converted config preview</h3>
            <pre
              className="h-80 overflow-auto rounded-md border p-3 font-mono text-[12px]"
              style={{
                backgroundColor: 'var(--code-bg)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
            >
              {yamlPreview ? JSON.stringify(yamlPreview, null, 2) : 'Click "Preview JSON" to inspect converted profiles.'}
            </pre>
          </div>
        </div>
        </div>
      )}
    </div>
  );
};
