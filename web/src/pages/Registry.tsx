import React, { useEffect, useState } from 'react';
import {
  Check,
  Code2,
  FolderSearch,
  Loader2,
  Plus,
  Save,
  Sliders,
  Trash2,
  Upload,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import type { DiscoveredBundle, HubConfig, ModelProfile } from '../types/helios';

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
  const [subTab, setSubTab] = useState<'profiles' | 'scanner' | 'import'>('profiles');
  const [config, setConfig] = useState<HubConfig | null>(null);
  const [configPath, setConfigPath] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [rawJson, setRawJson] = useState('');
  const [rawMode, setRawMode] = useState(false);

  // Scanner state
  const [scanDir, setScanDir] = useState('/models');
  const [scanning, setScanning] = useState(false);
  const [discovered, setDiscovered] = useState<DiscoveredBundle[]>([]);

  // YAML Importer state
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

  useEffect(() => {
    loadConfig();
  }, []);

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
      setToast({ kind: 'ok', text: 'Configuration validated, atomically saved, and hot-reloaded!' });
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
      setToast({ kind: 'ok', text: `Found ${res.discovered.length} model bundle(s) in ${res.dir}` });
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
        setToast({ kind: 'ok', text: `Imported & applied ${res.imported_count} model(s) from llama-swap YAML!` });
      } else {
        setToast({ kind: 'ok', text: `Parsed ${res.imported_count} model(s) — review below and click Merge & Apply.` });
      }
    } catch (e) {
      setToast({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1440px] px-4 sm:px-6 py-6 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-white">Models & Config Registry</h1>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            {hubMode
              ? `Live registry backed by ${configPath || 'helios.json'} — atomic save + instant hot-reload.`
              : 'Running in single-model --serve mode. Start Helios with --config helios.json to enable live hot-swapping & persistence.'}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-xl border border-white/[0.08] bg-white/[0.03] p-1 text-xs">
            <button
              onClick={() => setSubTab('profiles')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 transition ${
                subTab === 'profiles' ? 'bg-sky-500/20 text-sky-200 font-medium' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Sliders className="h-3.5 w-3.5" /> Profiles
            </button>
            <button
              onClick={() => setSubTab('scanner')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 transition ${
                subTab === 'scanner' ? 'bg-sky-500/20 text-sky-200 font-medium' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <FolderSearch className="h-3.5 w-3.5" /> Auto-Scan /models
            </button>
            <button
              onClick={() => setSubTab('import')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 transition ${
                subTab === 'import' ? 'bg-sky-500/20 text-sky-200 font-medium' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Upload className="h-3.5 w-3.5" /> Import llama-swap YAML
            </button>
          </div>

          {hubMode && subTab === 'profiles' && (
            <button
              onClick={handleSave}
              disabled={saving}
              className="inline-flex items-center gap-1.5 rounded-xl bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50 transition shadow-[0_0_24px_rgba(56,189,248,0.25)]"
            >
              {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
              Save & Hot-Reload
            </button>
          )}
        </div>
      </div>

      {toast && (
        <div
          className={`flex items-center justify-between rounded-xl border px-4 py-2.5 text-xs ${
            toast.kind === 'err'
              ? 'border-rose-500/35 bg-rose-500/10 text-rose-200'
              : 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
          }`}
        >
          <span>{toast.text}</span>
          <button onClick={() => setToast(null)} className="opacity-70 hover:opacity-100">
            Dismiss
          </button>
        </div>
      )}

      {/* SUBTAB 1: PROFILES & RAW JSON */}
      {subTab === 'profiles' && config && (
        <div className="space-y-4">
          {/* Global Hub settings bar */}
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400">RAM Headroom (GiB)</span>
              <input
                type="number"
                step="0.5"
                value={config.ram_headroom_gb}
                onChange={(e) => {
                  const next = { ...config, ram_headroom_gb: Number(e.target.value) };
                  setConfig(next);
                  setRawJson(JSON.stringify(next, null, 2));
                }}
                className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100 outline-none focus:border-sky-400/50"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Default Scan Directory</span>
              <input
                value={config.models_scan_dir}
                onChange={(e) => {
                  const next = { ...config, models_scan_dir: e.target.value };
                  setConfig(next);
                  setRawJson(JSON.stringify(next, null, 2));
                }}
                className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100 outline-none focus:border-sky-400/50"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Compaction Socket Dir</span>
              <input
                value={config.compact_dir}
                onChange={(e) => {
                  const next = { ...config, compact_dir: e.target.value };
                  setConfig(next);
                  setRawJson(JSON.stringify(next, null, 2));
                }}
                className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100 outline-none focus:border-sky-400/50"
              />
            </label>
            <div className="flex items-end justify-end">
              <button
                onClick={() => setRawMode((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  rawMode
                    ? 'border-sky-400/40 bg-sky-500/15 text-sky-200'
                    : 'border-white/[0.1] bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
                }`}
              >
                <Code2 className="h-3.5 w-3.5" />
                {rawMode ? 'Visual Editor' : 'Raw JSON'}
              </button>
            </div>
          </div>

          {rawMode ? (
            <div className="rounded-2xl border border-white/[0.08] bg-[#0a0d15] p-4">
              <textarea
                value={rawJson}
                onChange={(e) => setRawJson(e.target.value)}
                spellCheck={false}
                className="h-[520px] w-full rounded-xl border border-white/[0.08] bg-black/40 p-4 font-mono text-xs text-sky-100 outline-none focus:border-sky-400/50"
              />
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* Profile List */}
              <div className="lg:col-span-4 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-3 space-y-2">
                <div className="flex items-center justify-between px-1 pb-1">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Profiles ({config.models.length})
                  </span>
                  <button
                    onClick={() => addNewProfile()}
                    className="inline-flex items-center gap-1 rounded-lg bg-sky-500/15 border border-sky-400/30 px-2.5 py-1 text-xs font-medium text-sky-300 hover:bg-sky-500/25"
                  >
                    <Plus className="h-3.5 w-3.5" /> Add
                  </button>
                </div>
                <div className="space-y-1 max-h-[540px] overflow-y-auto">
                  {config.models.map((m) => (
                    <button
                      key={m.id}
                      onClick={() => setSelectedId(m.id)}
                      className={`w-full rounded-xl px-3 py-2.5 text-left transition flex items-center justify-between ${
                        selectedId === m.id
                          ? 'bg-sky-500/18 border border-sky-400/30 text-white'
                          : 'border border-transparent text-slate-300 hover:bg-white/[0.04]'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="truncate text-sm font-medium">{m.display_name || m.id}</div>
                        <div className="font-mono text-[10px] text-slate-500 truncate">
                          {m.id} · {m.runner} · {m.tier}
                        </div>
                      </div>
                      <span className="shrink-0 font-mono text-[11px] text-slate-400">
                        {m.estimated_ram_gb}G
                      </span>
                    </button>
                  ))}
                  {config.models.length === 0 && (
                    <div className="py-10 text-center text-xs text-slate-500">
                      No profiles yet. Click Add or run Auto-Scan.
                    </div>
                  )}
                </div>
              </div>

              {/* Profile Form Editor */}
              <div className="lg:col-span-8 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5">
                {!activeProfile ? (
                  <div className="py-20 text-center text-sm text-slate-500">
                    Select a model profile on the left to edit its configuration.
                  </div>
                ) : (
                  <div className="space-y-4 text-xs">
                    <div className="flex items-center justify-between border-b border-white/[0.07] pb-3">
                      <div>
                        <h3 className="text-base font-semibold text-white">{activeProfile.display_name || activeProfile.id}</h3>
                        <p className="font-mono text-[11px] text-slate-500">{activeProfile.id}</p>
                      </div>
                      <button
                        onClick={() => deleteProfile(activeProfile.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/25 bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-300 hover:bg-rose-500/20"
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Delete
                      </button>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <label className="space-y-1">
                        <span className="text-slate-400">Model ID</span>
                        <input
                          value={activeProfile.id}
                          onChange={(e) => updateProfile({ id: e.target.value })}
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100 outline-none focus:border-sky-400/50"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Display Name</span>
                        <input
                          value={activeProfile.display_name}
                          onChange={(e) => updateProfile({ display_name: e.target.value })}
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 text-slate-100 outline-none focus:border-sky-400/50"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Runner</span>
                        <select
                          value={activeProfile.runner}
                          onChange={(e) => updateProfile({ runner: e.target.value as ModelProfile['runner'] })}
                          className="w-full rounded-lg border border-white/[0.1] bg-[#0a0e17] px-2.5 py-1.5 text-slate-100 outline-none focus:border-sky-400/50"
                        >
                          <option value="helios">helios (Native Helios GPU Engine)</option>
                          <option value="command">command (External llama-server / sd-server / CLI)</option>
                          <option value="proxy">proxy (External HTTP service e.g. ComfyUI)</option>
                          <option value="npu">npu (Always-on Embedded NPU)</option>
                        </select>
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Memory Tier</span>
                        <select
                          value={activeProfile.tier}
                          onChange={(e) => updateProfile({ tier: e.target.value as ModelProfile['tier'] })}
                          className="w-full rounded-lg border border-white/[0.1] bg-[#0a0e17] px-2.5 py-1.5 text-slate-100 outline-none focus:border-sky-400/50"
                        >
                          <option value="heavy">heavy (Exclusive large GPU model, e.g. 60-90G)</option>
                          <option value="standard">standard (Primary GPU model, e.g. 20-40G)</option>
                          <option value="light">light (Coexists when RAM allows)</option>
                          <option value="cpu_npu">cpu_npu (Never evicted)</option>
                        </select>
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Aliases (comma-separated)</span>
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
                          placeholder="qwen4, default, coding"
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100 outline-none focus:border-sky-400/50"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Exclusive Group</span>
                        <input
                          value={activeProfile.exclusive_group}
                          onChange={(e) => updateProfile({ exclusive_group: e.target.value })}
                          placeholder="chat-llm"
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100 outline-none focus:border-sky-400/50"
                        />
                      </label>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      <label className="space-y-1">
                        <span className="text-slate-400">Est. RAM (GiB)</span>
                        <input
                          type="number"
                          step="1"
                          value={activeProfile.estimated_ram_gb}
                          onChange={(e) => updateProfile({ estimated_ram_gb: Number(e.target.value) })}
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Context Length</span>
                        <input
                          type="number"
                          step="8192"
                          value={activeProfile.context_length}
                          onChange={(e) => updateProfile({ context_length: Number(e.target.value) })}
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Idle TTL (sec, 0=off)</span>
                        <input
                          type="number"
                          value={activeProfile.ttl_seconds}
                          onChange={(e) => updateProfile({ ttl_seconds: Number(e.target.value) })}
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                        />
                      </label>
                      <label className="space-y-1">
                        <span className="text-slate-400">Startup Timeout (s)</span>
                        <input
                          type="number"
                          value={activeProfile.startup_timeout_s}
                          onChange={(e) => updateProfile({ startup_timeout_s: Number(e.target.value) })}
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                        />
                      </label>
                    </div>

                    {/* Runner-specific fields */}
                    {activeProfile.runner === 'helios' && (
                      <div className="space-y-3 rounded-xl border border-sky-500/20 bg-sky-500/[0.04] p-3.5">
                        <div className="text-[11px] font-semibold uppercase tracking-wider text-sky-300">
                          Native Helios Engine Options
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                          <label className="space-y-1 sm:col-span-2">
                            <span className="text-slate-400">Main GGUF Path</span>
                            <input
                              value={activeProfile.model_path || ''}
                              onChange={(e) => updateProfile({ model_path: e.target.value })}
                              className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-slate-400">PLE / Engram GGUF (optional)</span>
                            <input
                              value={activeProfile.ple_path || ''}
                              onChange={(e) => updateProfile({ ple_path: e.target.value })}
                              className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-slate-400">MTP Sidecar GGUF (optional)</span>
                            <input
                              value={activeProfile.mtp_path || ''}
                              onChange={(e) => updateProfile({ mtp_path: e.target.value })}
                              className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-slate-400">Vision mmproj GGUF (optional)</span>
                            <input
                              value={activeProfile.mmproj_path || ''}
                              onChange={(e) =>
                                updateProfile({
                                  mmproj_path: e.target.value,
                                  capabilities: { ...activeProfile.capabilities, vision: !!e.target.value.trim() },
                                })
                              }
                              className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-slate-400">DFlash2 Drafter Dir (optional)</span>
                            <input
                              value={activeProfile.dflash_dir || ''}
                              onChange={(e) => updateProfile({ dflash_dir: e.target.value })}
                              className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-slate-400">Quant Profile</span>
                            <select
                              value={activeProfile.quant_profile || 'q4-fast'}
                              onChange={(e) => updateProfile({ quant_profile: e.target.value })}
                              className="w-full rounded-lg border border-white/[0.1] bg-[#0a0e17] px-2.5 py-1.5 text-slate-100"
                            >
                              <option value="q4-fast">q4-fast (Fastest decode)</option>
                              <option value="hybrid">hybrid (Balanced quality/speed)</option>
                              <option value="q8">q8 (Maximum fidelity)</option>
                            </select>
                          </label>
                          <label className="space-y-1">
                            <span className="text-slate-400">KV Cache Quant / PLE Mode</span>
                            <div className="grid grid-cols-2 gap-2">
                              <select
                                value={activeProfile.kv_quant || 'q8_0'}
                                onChange={(e) => updateProfile({ kv_quant: e.target.value })}
                                className="rounded-lg border border-white/[0.1] bg-[#0a0e17] px-2 py-1.5 text-slate-100"
                              >
                                <option value="q8_0">kv=q8_0</option>
                                <option value="fp16">kv=fp16</option>
                              </select>
                              <select
                                value={activeProfile.ple_mode || 'nvme'}
                                onChange={(e) => updateProfile({ ple_mode: e.target.value })}
                                className="rounded-lg border border-white/[0.1] bg-[#0a0e17] px-2 py-1.5 text-slate-100"
                              >
                                <option value="nvme">ple=nvme</option>
                                <option value="ram">ple=ram</option>
                                <option value="lazy">ple=lazy</option>
                              </select>
                            </div>
                          </label>
                        </div>
                      </div>
                    )}

                    {activeProfile.runner === 'command' && (
                      <label className="block space-y-1">
                        <span className="text-slate-400">Command (use <code>{'${PORT}'}</code> placeholder)</span>
                        <input
                          value={activeProfile.command || ''}
                          onChange={(e) => updateProfile({ command: e.target.value })}
                          placeholder="/usr/local/bin/llama-server -m /models/foo.gguf --host 127.0.0.1 --port ${PORT}"
                          className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-2 font-mono text-slate-100"
                        />
                      </label>
                    )}

                    {activeProfile.runner === 'proxy' && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <label className="space-y-1">
                          <span className="text-slate-400">Upstream Proxy URL</span>
                          <input
                            value={activeProfile.proxy_url || ''}
                            onChange={(e) => updateProfile({ proxy_url: e.target.value })}
                            placeholder="http://comfyui:8188"
                            className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                          />
                        </label>
                        <label className="space-y-1">
                          <span className="text-slate-400">Health Check Path</span>
                          <input
                            value={activeProfile.health_path || '/health'}
                            onChange={(e) => updateProfile({ health_path: e.target.value })}
                            className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
                          />
                        </label>
                      </div>
                    )}

                    {/* Toggles */}
                    <div className="flex flex-wrap gap-4 pt-1">
                      {(
                        [
                          ['preload', 'Preload on Hub start'],
                          ['pinned', 'Pinned (protect from LRU eviction)'],
                          ['compact_before_load', 'Compact host RAM before load'],
                        ] as const
                      ).map(([k, lbl]) => (
                        <label key={k} className="inline-flex items-center gap-2 cursor-pointer text-slate-300">
                          <input
                            type="checkbox"
                            checked={Boolean(activeProfile[k])}
                            onChange={(e) => updateProfile({ [k]: e.target.checked })}
                            className="rounded border-white/20 bg-black/40 accent-sky-400"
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

      {/* SUBTAB 2: AUTO-SCANNER */}
      {subTab === 'scanner' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4">
            <input
              value={scanDir}
              onChange={(e) => setScanDir(e.target.value)}
              placeholder="/models"
              className="flex-1 min-w-[240px] rounded-xl border border-white/[0.1] bg-black/35 px-3.5 py-2 font-mono text-xs text-slate-100 outline-none focus:border-sky-400/50"
            />
            <button
              onClick={handleScan}
              disabled={scanning}
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
            >
              {scanning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FolderSearch className="h-3.5 w-3.5" />}
              Scan Directory
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {discovered.map((b) => {
              const exists = config?.models.some((m) => m.model_path === b.model_path || m.id === b.suggested_id);
              return (
                <div
                  key={b.model_path}
                  className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 flex flex-col justify-between gap-3"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="font-semibold text-sm text-white truncate">{b.suggested_id}</h3>
                      <span className="rounded bg-white/[0.06] px-2 py-0.5 font-mono text-[11px] text-sky-300">
                        {b.total_size_gb.toFixed(1)} GB · {b.suggested_tier}
                      </span>
                    </div>
                    <p className="mt-1 font-mono text-[11px] text-slate-500 break-all">{b.model_path}</p>
                    <div className="mt-2.5 flex flex-wrap gap-1.5 text-[10px] font-mono">
                      <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-sky-300">{b.arch_hint}</span>
                      {b.ple_path && <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300">+ PLE/Engram</span>}
                      {b.mtp_path && <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-violet-300">+ MTP Drafter</span>}
                      {b.mmproj_path && <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300">+ Vision mmproj</span>}
                      {b.dflash_dir && <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-cyan-300">+ DFlash2</span>}
                    </div>
                  </div>
                  <div className="flex justify-end">
                    <button
                      onClick={() => addNewProfile(b.profile)}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                        exists
                          ? 'border border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                          : 'bg-sky-500/20 border border-sky-400/35 text-sky-200 hover:bg-sky-500/30'
                      }`}
                    >
                      {exists ? <Check className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
                      {exists ? 'Add Copy' : 'Add to Registry'}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* SUBTAB 3: LLAMA-SWAP YAML IMPORTER */}
      {subTab === 'import' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Paste llama-swap config.yaml</h3>
              <span className="text-[11px] text-slate-500">Auto-maps models, aliases, cmd, proxy, ttl & hooks</span>
            </div>
            <textarea
              value={yamlText}
              onChange={(e) => setYamlText(e.target.value)}
              placeholder={"models:\n  qwen4-helios:\n    proxy: http://helios:8090\n    aliases:\n      - qwen4\n    ttl: 0"}
              spellCheck={false}
              className="h-80 w-full rounded-xl border border-white/[0.08] bg-black/40 p-3.5 font-mono text-xs text-slate-200 outline-none focus:border-sky-400/50"
            />
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => handleImportYaml(false)}
                disabled={saving || !yamlText.trim()}
                className="rounded-xl border border-white/[0.12] bg-white/[0.05] px-4 py-2 text-xs font-medium text-slate-200 hover:bg-white/[0.1] disabled:opacity-40"
              >
                Preview Parsed JSON
              </button>
              {hubMode && (
                <button
                  onClick={() => handleImportYaml(true, true)}
                  disabled={saving || !yamlText.trim()}
                  className="rounded-xl bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40"
                >
                  Merge & Apply to Hub
                </button>
              )}
            </div>
          </div>

          <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-4 space-y-3">
            <h3 className="text-sm font-semibold text-white">Converted Helios Config Preview</h3>
            <pre className="h-80 overflow-auto rounded-xl border border-white/[0.08] bg-black/40 p-3.5 font-mono text-[11px] text-sky-200">
              {yamlPreview ? JSON.stringify(yamlPreview, null, 2) : '// Click "Preview Parsed JSON" to inspect converted profiles.'}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
