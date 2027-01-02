// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Say-A Server Console — Domain types.

export type Lang = "ko" | "en";
export type Theme = "light" | "dark";
export type SynthMode = "single" | "dialogue" | "auto";
export type StatusTone = "" | "ok" | "warn" | "err";

export interface ModelCatalogItem {
  id: string;
  loaded?: boolean;
  missing?: boolean;
}

export interface GpuDeviceInfo {
  index: number;
  name: string;
  arch?: string;
  vram_total_gib: number;
  vram_free_gib?: number;
  shared?: boolean;
  supported?: boolean;
  active?: boolean;
}

export interface ServerRefPreset {
  name: string;
  transcript?: string;
}

export interface TunnelInfo {
  enabled?: boolean;
  url?: string;
  status?: string;
  error?: string;
  can_manage?: boolean;
  auth_auto?: boolean;
}

export interface IpWhitelistInfo {
  enabled?: boolean;
  ips?: string[];
  auto_ips?: string[];
  can_manage?: boolean;
}

export interface ServerInfo {
  version?: string;
  model?: string;
  loaded: boolean;
  dtype?: string;
  gpu?: string;
  device_index?: number;
  gpus?: GpuDeviceInfo[];
  plan?: string;
  dac?: string;
  cuda_graph?: boolean;
  max_seq_len?: number;
  max_refs_per_speaker?: number;
  max_total_refs?: number;
  max_http_body_bytes?: number;
  vram_used_gib: number;
  vram_total_gib: number;
  process_vram_gib?: number;
  vram_cap_mib?: number;
  vram_min_mib?: number;
  vram_full_mib?: number;
  vram_est_mib?: number;
  resident_moe_layers?: number;
  total_moe_layers?: number;
  offloaded_tower_layers?: number;
  total_tower_layers?: number;
  offloaded_core_layers?: number;
  ram_used_gib?: number;
  ram_total_gib?: number;
  process_ram_gib?: number;
  cache_ram_mb?: number;
  cache_entries?: number;
  queue_depth?: number;
  tunnel?: TunnelInfo;
  ip_whitelist?: IpWhitelistInfo;
  models?: ModelCatalogItem[];
  refs?: ServerRefPreset[];
}

export interface RefClip {
  id: number;
  speakerId: number; // -1 for single, 0..3 for dialogue
  preset: string;
  name: string;
  rawInt16: Int16Array | null;
  wavB64: string;
  previewUrl: string;
  sec: number;
  startSec: number;
  endSec: number;
  text: string;
  transcriptOrigin: "preset" | "user" | "cleared";
}

export interface Metrics {
  ttfa: string;
  rtx: string;
  dur: string;
  pre: string;
  lru: string;
  seed: string;
}
