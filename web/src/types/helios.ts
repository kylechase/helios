export interface SystemTelemetry {
  ts_ms: number;
  hostname: string;
  version: string;
  backend: 'hip' | 'sycl' | 'cpu' | string;
  hub_mode: boolean;
  uptime_s: number;
  cpu: {
    model: string;
    cores: number;
    percent: number;
    load_1m: number;
  };
  memory: {
    total_gb: number;
    used_gb: number;
    available_gb: number;
    cached_gb: number;
    swap_total_gb: number;
    swap_used_gb: number;
  };
  gpu: {
    detected: boolean;
    vendor: string;
    name: string;
    busy_pct: number;
    gtt_used_gb: number;
    gtt_total_gb: number;
    vram_used_gb: number;
    vram_total_gb: number;
    temp_c: number;
    power_w: number;
    freq_mhz: number;
    fclk: string;
  };
  npu?: {
    enabled?: boolean;
    device?: string;
    device_open?: boolean;
    worker_ready?: boolean;
    hardware_ready?: boolean;
    backend?: string;
    fw_version?: string;
    fclk_locked?: boolean;
    fclk_mhz?: number;
    circuit_open?: boolean;
    models?: string[] | Record<string, unknown>;
    model_states?: Record<string, { loaded: boolean; ttl_sec: number; lazy: boolean; idle_sec: number }>;
  };
}

export type ModelState =
  | 'unloaded'
  | 'evicting'
  | 'compacting'
  | 'loading'
  | 'ready'
  | 'unloading'
  | 'error';

export interface ModelCapabilities {
  vision: boolean;
  tools: boolean;
  reasoning: boolean;
  image_gen: boolean;
  audio: boolean;
  embed: boolean;
}

export interface ManagedModel {
  id: string;
  display_name: string;
  description: string;
  runner: 'helios' | 'command' | 'proxy' | 'npu' | string;
  tier: 'heavy' | 'standard' | 'light' | 'cpu_npu' | string;
  exclusive_group: string;
  state: ModelState;
  load_pct: number;
  load_stage: string;
  last_error: string;
  pid: number;
  port: number;
  estimated_ram_gb: number;
  rss_gb: number;
  pinned: boolean;
  preload: boolean;
  ttl_seconds: number;
  ttl_remaining_s: number;
  active_requests: number;
  total_requests: number;
  context_length: number;
  quant_profile: string;
  kv_quant: string;
  ple_mode: string;
  reasoning_effort: string;
  decode_tps?: number;
  draft_accept_pct?: number;
  disk_cache_entries?: number;
  disk_cache_hits?: number;
  disk_cache_gb?: number;
  aliases: string[];
  capabilities: ModelCapabilities;
  memory?: Record<string, unknown>;
}

export interface LogEntry {
  seq: number;
  ts_ms: number;
  source: string;
  level: 'info' | 'warn' | 'error' | string;
  line: string;
}

export interface HttpHookSpec {
  method?: string;
  url?: string;
  body?: string;
}

export interface ModelProfile {
  id: string;
  display_name: string;
  description: string;
  aliases: string[];
  runner: 'helios' | 'command' | 'proxy' | 'npu';
  tier: 'heavy' | 'standard' | 'light' | 'cpu_npu';
  exclusive_group: string;
  estimated_ram_gb: number;
  ttl_seconds: number;
  pinned: boolean;
  preload: boolean;
  compact_before_load: boolean;
  startup_timeout_s: number;
  stop_grace_s: number;
  context_length: number;
  capabilities: ModelCapabilities;
  model_path?: string;
  ple_path?: string;
  mtp_path?: string;
  mmproj_path?: string;
  dflash_dir?: string;
  quant_profile?: string;
  ple_mode?: string;
  ple_cache_mb?: number;
  kv_quant?: string;
  reasoning_effort?: string;
  cache_disk_dir?: string;
  cache_disk_gb?: number;
  cache_ram_mb?: number;
  repack_cache_dir?: string;
  loras?: string[];
  extra_args?: string[];
  command?: string;
  cwd?: string;
  env?: Record<string, string>;
  proxy_url?: string;
  health_path?: string;
  start_hook?: HttpHookSpec;
  evict_hook?: HttpHookSpec;
}

export interface HubConfig {
  version: number;
  ram_headroom_gb: number;
  default_ttl_seconds: number;
  compact_dir: string;
  models_scan_dir: string;
  models: ModelProfile[];
}

export interface DiscoveredBundle {
  suggested_id: string;
  arch_hint: string;
  model_path: string;
  ple_path: string;
  mtp_path: string;
  mmproj_path: string;
  dflash_dir: string;
  total_size_gb: number;
  suggested_tier: 'heavy' | 'standard' | 'light';
  profile: ModelProfile;
}

export type WorkspaceTab = 'models' | 'playground' | 'studio' | 'registry' | 'diagnostics';
