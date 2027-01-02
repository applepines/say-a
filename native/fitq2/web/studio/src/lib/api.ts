// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Say-A Server Console — Typed REST API client with strict /api/info validation.

import type { ServerInfo } from "../types";

export interface HttpError extends Error {
  status?: number;
  code?: string;
}

async function postJson<T = Record<string, unknown>>(url: string, body: unknown = {}): Promise<T> {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data: Record<string, unknown> | null = null;
  try {
    data = (await resp.json()) as Record<string, unknown>;
  } catch {}
  if (!resp.ok) {
    const err = new Error(data && typeof data.error === "string" ? data.error : `HTTP ${resp.status}`) as HttpError;
    err.status = resp.status;
    if (data && typeof data.code === "string") err.code = data.code;
    throw err;
  }
  return (data || {}) as T;
}

export async function apiGetInfo(): Promise<ServerInfo> {
  const r = await fetch("/api/info");
  if (!r.ok) {
    const txt = await r.text().catch(() => `HTTP ${r.status}`);
    throw new Error(`HTTP ${r.status}: ${txt.slice(0, 140)}`);
  }
  const d = (await r.json()) as Record<string, unknown>;
  const validModels =
    d &&
    (d.models === undefined ||
      (Array.isArray(d.models) &&
        d.models.every(
          (m) =>
            m &&
            typeof m === "object" &&
            !Array.isArray(m) &&
            typeof (m as Record<string, unknown>).id === "string" &&
            ((m as Record<string, unknown>).loaded === undefined ||
              typeof (m as Record<string, unknown>).loaded === "boolean")
        )));
  const validRefs =
    d &&
    (d.refs === undefined ||
      (Array.isArray(d.refs) &&
        d.refs.every(
          (rf) =>
            rf &&
            typeof rf === "object" &&
            !Array.isArray(rf) &&
            typeof (rf as Record<string, unknown>).name === "string"
        )));
  const validTunnel =
    d &&
    (d.tunnel === undefined ||
      (d.tunnel &&
        typeof d.tunnel === "object" &&
        !Array.isArray(d.tunnel) &&
        ((d.tunnel as Record<string, unknown>).enabled === undefined ||
          typeof (d.tunnel as Record<string, unknown>).enabled === "boolean")));

  if (
    !d ||
    typeof d !== "object" ||
    Array.isArray(d) ||
    !Number.isFinite(d.vram_used_gib) ||
    !Number.isFinite(d.vram_total_gib) ||
    typeof d.loaded !== "boolean" ||
    !validModels ||
    !validRefs ||
    !validTunnel
  ) {
    throw new Error("Invalid /api/info payload");
  }
  return d as unknown as ServerInfo;
}

export function apiSwitchModel(model: string) {
  return postJson<{
    ok?: boolean;
    model?: string;
    dtype?: string;
    plan?: string;
    vram_used_gib?: number;
    vram_total_gib?: number;
  }>("/api/model/switch", { model });
}

export function apiSwitchDevice(device: number) {
  return postJson<{
    ok?: boolean;
    device_index?: number;
    gpu?: string;
    model?: string;
    dtype?: string;
    plan?: string;
    dac?: string;
    vram_used_gib?: number;
    vram_total_gib?: number;
  }>("/api/device/switch", { device });
}

export function apiReloadVramCap(vramCapMib: number, reload = true) {
  return postJson<{
    ok?: boolean;
    reloaded?: boolean;
    vram_cap_mib?: number;
    vram_cap_gib?: number;
    vram_min_mib?: number;
    vram_full_mib?: number;
    vram_est_mib?: number;
    device_index?: number;
    gpu?: string;
    model?: string;
    dtype?: string;
    plan?: string;
    dac?: string;
    max_seq_len?: number;
    vram_used_gib?: number;
    vram_total_gib?: number;
    process_vram_gib?: number;
  }>("/api/vram/cap", { vram_cap_mib: Math.max(0, Math.round(vramCapMib)), reload });
}

export function apiStartTunnel() {
  return postJson<{
    ok?: boolean;
    enabled?: boolean;
    status?: string;
    url?: string;
    password?: string;
    auth_auto?: boolean;
  }>("/api/tunnel/start", {});
}

export function apiStopTunnel() {
  return postJson("/api/tunnel/stop", {});
}

export function apiClearCache() {
  return postJson<{
    ok?: boolean;
    freed_cache_mb?: number;
    cache_ram_mb?: number;
    cache_entries?: number;
    process_ram_gib?: number;
  }>("/api/cache/clear", {});
}

export function apiUpdateIpWhitelist(payload: { enabled?: boolean; ips?: string }) {
  return postJson<{
    ok?: boolean;
    enabled?: boolean;
    count?: number;
    ips?: string[];
    auto_ips?: string[];
  }>("/api/security/ip-whitelist", payload);
}

export async function apiCancelRequest(requestId: number): Promise<void> {
  if (!requestId) return;
  try {
    await postJson("/api/cancel", { request_id: requestId });
  } catch {}
}
