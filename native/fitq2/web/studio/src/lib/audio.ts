// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Say-A Server Console — Compact audio decoding, WAV encoding & Web Audio real-time stream player.

import { CODEC_SR, MAX_REF_SEC, MAX_WAV_DECODE_SEC, MIN_REF_SEC } from "./i18n";
import type { RefClip } from "../types";

export function utf8ByteLength(str: string): number {
  return new TextEncoder().encode(str || "").length;
}

export function shortenGpuName(name: string | undefined): string {
  return String(name || "-")
    .replace(/^NVIDIA\s+GeForce\s+/i, "")
    .replace(/^NVIDIA\s+/i, "")
    .replace(/^AMD\s+Radeon\s+/i, "Radeon ");
}

export function buildWavBlob(chunks: Int16Array[]): Blob {
  let totalSamples = 0;
  for (const c of chunks) totalSamples += c.length;
  const dataBytes = totalSamples * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const ws = (off: number, str: string) => {
    for (let i = 0; i < str.length; i++) v.setUint8(off + i, str.charCodeAt(i));
  };
  ws(0, "RIFF");
  v.setUint32(4, 36 + dataBytes, true);
  ws(8, "WAVE");
  ws(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, CODEC_SR, true);
  v.setUint32(28, CODEC_SR * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  ws(36, "data");
  v.setUint32(40, dataBytes, true);
  const dst = new Int16Array(buf, 44);
  let off = 0;
  for (const c of chunks) {
    dst.set(c, off);
    off += c.length;
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function bytesToBase64(u8: Uint8Array): string {
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < u8.length; i += step) {
    bin += String.fromCharCode.apply(null, Array.from(u8.subarray(i, i + step)));
  }
  return btoa(bin);
}

export function int16ToLittleEndianBytes(i16: Int16Array): Uint8Array {
  const buf = new ArrayBuffer(i16.length * 2);
  const dv = new DataView(buf);
  for (let i = 0; i < i16.length; i++) dv.setInt16(i * 2, i16[i], true);
  return new Uint8Array(buf);
}

export function clipSelectedSec(c: RefClip): number {
  if (c.sec <= 0) return 0;
  const end = c.endSec > c.startSec ? Math.min(c.endSec, c.sec) : Math.min(c.sec, 25.0);
  return Math.max(0, Math.min(MAX_REF_SEC, end - (c.startSec || 0)));
}

export async function decodeAudioFile(
  file: File,
  tooShortMsg: string
): Promise<{ rawInt16: Int16Array | null; wavB64: string; previewUrl: string; sec: number; startSec: number; endSec: number }> {
  const ab = await file.arrayBuffer();
  const u8 = new Uint8Array(ab);
  const isRiffWav =
    u8.length >= 44 &&
    u8[0] === 0x52 && u8[1] === 0x49 && u8[2] === 0x46 && u8[3] === 0x46 &&
    u8[8] === 0x57 && u8[9] === 0x41 && u8[10] === 0x56 && u8[11] === 0x45;
  try {
    const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const tmpCtx = new AC();
    let rendered: AudioBuffer;
    try {
      const decoded = await tmpCtx.decodeAudioData(ab.slice(0));
      if (!isFinite(decoded.duration) || decoded.duration < MIN_REF_SEC) {
        throw new Error(tooShortMsg);
      }
      const maxSec = Math.min(decoded.duration, MAX_WAV_DECODE_SEC);
      const frames = Math.max(1, Math.ceil(maxSec * CODEC_SR));
      const offCtx = new OfflineAudioContext(1, frames, CODEC_SR);
      const src = offCtx.createBufferSource();
      src.buffer = decoded;
      src.connect(offCtx.destination);
      src.start(0);
      rendered = await offCtx.startRendering();
    } finally {
      try { tmpCtx.close(); } catch {}
    }
    const f32 = rendered.getChannelData(0);
    const i16 = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) {
      const x = Math.max(-1, Math.min(1, f32[i]));
      i16[i] = x < 0 ? Math.round(x * 32768) : Math.round(x * 32767);
    }
    const sec = i16.length / CODEC_SR;
    if (sec < MIN_REF_SEC) throw new Error(tooShortMsg);
    return {
      rawInt16: i16,
      wavB64: "",
      previewUrl: URL.createObjectURL(buildWavBlob([i16])),
      sec,
      startSec: 0,
      endSec: Math.min(sec, 25.0),
    };
  } catch (e) {
    if (String((e as Error)?.message || "").includes("0.2")) throw e;
    if (isRiffWav && u8.length <= 15 * 1024 * 1024) {
      return {
        rawInt16: null,
        wavB64: bytesToBase64(u8),
        previewUrl: URL.createObjectURL(file),
        sec: 0,
        startSec: 0,
        endSec: 0,
      };
    }
    throw e;
  }
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {}
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = !!document.execCommand("copy"); } catch {}
  document.body.removeChild(ta);
  return ok;
}

export function estimateScriptAudioSec(txt: string): number {
  const clean = (txt || "").replace(/\[[^\]]+\]/g, "").replace(/<\|[^|]+\|>/g, "").trim();
  if (!clean) return 3.0;
  const cjk = (clean.match(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g) || []).length;
  const latin = clean.replace(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g, " ").trim().split(/\s+/).filter(Boolean).length;
  return Math.max(3.0, Math.min(45.0, cjk * 0.165 + latin * 0.42 + 0.8));
}

interface ScheduledSource {
  node: AudioBufferSourceNode;
  ctxStart: number;
  ctxEnd: number;
  audioStart: number;
  audioEnd: number;
}

class RealtimeStreamPlayer {
  private ctx: AudioContext | null = null;
  private sources: ScheduledSource[] = [];
  private nextTime = 0;
  private totalQueuedSec = 0;
  private completedAudioSec = 0;
  private queue: Int16Array[] = [];
  private prebufSec = 0;
  private started = false;
  private latestRtX: number | null = null;
  private estSec = 6.0;
  private onStateChange: ((playing: boolean) => void) | null = null;

  setStateListener(cb: ((playing: boolean) => void) | null): void {
    this.onStateChange = cb;
  }

  private notifyState(): void {
    this.onStateChange?.(this.isPlaying());
  }

  reset(estSec: number): void {
    this.stop();
    this.estSec = estSec;
    this.latestRtX = null;
  }

  setRtX(rtx: number): void {
    this.latestRtX = rtx;
  }

  isStarted(): boolean {
    return this.started;
  }

  isPlaying(): boolean {
    return this.sources.length > 0;
  }

  getPlayedSec(): number {
    if (!this.ctx || this.sources.length === 0) return this.completedAudioSec;
    const now = this.ctx.currentTime;
    for (const s of this.sources) {
      if (now < s.ctxStart) {
        return Math.max(this.completedAudioSec, s.audioStart);
      }
      if (now <= s.ctxEnd) {
        return Math.min(s.audioEnd, s.audioStart + Math.max(0, now - s.ctxStart));
      }
    }
    const last = this.sources[this.sources.length - 1];
    return Math.max(this.completedAudioSec, last.audioEnd);
  }

  getBufferedSec(): number {
    return this.totalQueuedSec + this.prebufSec;
  }

  getPrebufSec(): number {
    return this.prebufSec;
  }

  hasPending(): boolean {
    return this.queue.length > 0;
  }

  computeTargetSec(): number {
    const rtx = this.latestRtX;
    if (rtx === null || !isFinite(rtx) || rtx <= 0) return 0.75;
    if (rtx >= 1.05) return 0.0;
    const eff = Math.max(0.25, Math.min(1.02, rtx * 0.96));
    const need = this.estSec * (1.0 - eff) + 0.85;
    return Math.max(1.2, Math.min(Math.min(this.estSec * 0.88, 14.0), need));
  }

  ensureCtx(): AudioContext | null {
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC({ sampleRate: CODEC_SR });
    }
    if (this.ctx.state === "suspended") this.ctx.resume().catch(() => {});
    return this.ctx;
  }

  private enqueue(i16: Int16Array): void {
    if (!i16.length) return;
    const ctx = this.ensureCtx();
    if (!ctx) return;
    const buf = ctx.createBuffer(1, i16.length, CODEC_SR);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768.0;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const now = ctx.currentTime;
    if (this.nextTime < now + 0.015) this.nextTime = now + 0.04;
    const ctxStart = this.nextTime;
    const ctxEnd = ctxStart + buf.duration;
    const audioStart = this.totalQueuedSec;
    const audioEnd = audioStart + buf.duration;
    const entry: ScheduledSource = { node: src, ctxStart, ctxEnd, audioStart, audioEnd };
    const wasEmpty = this.sources.length === 0;
    src.start(ctxStart);
    this.nextTime = ctxEnd;
    this.totalQueuedSec = audioEnd;
    this.sources.push(entry);
    if (wasEmpty) this.notifyState();
    src.onended = () => {
      this.completedAudioSec = Math.max(this.completedAudioSec, entry.audioEnd);
      this.sources = this.sources.filter((x) => x !== entry);
      if (this.sources.length === 0) {
        this.notifyState();
      }
    };
  }

  flush(): void {
    if (!this.queue.length) return;
    this.started = true;
    for (const q of this.queue) this.enqueue(q);
    this.queue = [];
    this.prebufSec = 0;
  }

  push(i16: Int16Array, tStart: number, allowAutoplay: boolean, onStart?: (ttfaMs: number) => void): void {
    if (!allowAutoplay || !i16.length) return;
    if (this.started) {
      this.enqueue(i16);
      return;
    }
    this.queue.push(i16);
    this.prebufSec += i16.length / CODEC_SR;
    if (this.prebufSec >= this.computeTargetSec()) {
      this.flush();
      onStart?.(performance.now() - tStart);
    }
  }

  stop(): void {
    const hadSources = this.sources.length > 0;
    for (const s of this.sources) {
      try { s.node.onended = null; s.node.stop(); } catch {}
    }
    this.sources = [];
    this.nextTime = 0;
    this.totalQueuedSec = 0;
    this.completedAudioSec = 0;
    this.queue = [];
    this.prebufSec = 0;
    this.started = false;
    if (hadSources) this.notifyState();
  }
}

export const streamPlayer = new RealtimeStreamPlayer();
