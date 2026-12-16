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
    <div className="mx-auto max-w-[1320px] px-4 sm:px-6 py-6 space-y-5">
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
                ['scanner', 'Scan /models', FolderSearch],
                ['import', 'Import YAML', Upload],
              ] as const
            ).map(([id, label, Icon]) => {
              const active = subTab === id;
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
            <div className="flex items-end justify-end">
              <button
                onClick={() => setRawMode((v) => !v)}
                className="h-btn h-btn-secondary px-3 py-1.5"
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
                {rawMode ? 'Visual editor' : 'Raw JSON'}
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
                    return (
                      <button
                        key={m.id}
                        onClick={() => setSelectedId(m.id)}
                        className="w-full rounded-md px-3 py-2 text-left transition-colors flex items-center justify-between border cursor-pointer"
                        style={{
                          backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                          borderColor: active ? 'var(--accent-border)' : 'transparent',
                          color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                        }}
                      >
                        <div className="min-w-0">
                          <div className="truncate text-[13.5px] font-medium">{m.display_name || m.id}</div>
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

                    {activeProfile.runner === 'helios' && (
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
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>PLE / Engram GGUF</span>
                            <input
                              value={activeProfile.ple_path || ''}
                              onChange={(e) => updateProfile({ ple_path: e.target.value })}
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>MTP sidecar GGUF</span>
                            <input
                              value={activeProfile.mtp_path || ''}
                              onChange={(e) => updateProfile({ mtp_path: e.target.value })}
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
                              className="h-input w-full px-2.5 py-1.5 font-mono"
                            />
                          </label>
                          <label className="space-y-1">
                            <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>DFlash2 directory</span>
                            <input
                              value={activeProfile.dflash_dir || ''}
                              onChange={(e) => updateProfile({ dflash_dir: e.target.value })}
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
                      </div>
                    )}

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
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <label className="space-y-1">
                          <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Upstream proxy URL</span>
                          <input
                            value={activeProfile.proxy_url || ''}
                            onChange={(e) => updateProfile({ proxy_url: e.target.value })}
                            placeholder="http://comfyui:8188"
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
                    )}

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

      {/* SUBTAB 2: AUTO-SCANNER */}
      {subTab === 'scanner' && (
        <div className="space-y-4">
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

      {/* SUBTAB 3: YAML IMPORTER */}
      {subTab === 'import' && (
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
      )}
    </div>
  );
};
