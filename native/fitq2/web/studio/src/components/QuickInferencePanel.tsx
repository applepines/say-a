// SPDX-License-Identifier: CC-BY-NC-SA-4.0
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  CODEC_FPS,
  CODEC_SR,
  MAX_REF_SEC,
  MAX_REF_TEXT_BYTES,
  MAX_SINGLE_AUDIO_BYTES,
  MAX_STREAM_PACKET_BYTES,
  MAX_TAKES,
  MAX_TEXT_BYTES,
  MIN_REF_SEC,
  SPEAKER_TAG_RE,
  SPK_COLORS,
  getT,
  safeStorageGet,
  safeStorageSet,
} from "../lib/i18n";
import { apiCancelRequest } from "../lib/api";
import {
  buildWavBlob,
  bytesToBase64,
  clipSelectedSec,
  decodeAudioFile,
  estimateScriptAudioSec,
  int16ToLittleEndianBytes,
  streamPlayer,
  utf8ByteLength,
} from "../lib/audio";
import type { Lang, Metrics, RefClip, ServerInfo, StatusTone, SynthMode } from "../types";

interface QuickInferencePanelProps {
  lang: Lang;
  info: ServerInfo | null;
  selectedModel: string;
  busyExternal: boolean;
  isGenerating: boolean;
  setIsGenerating: (v: boolean) => void;
  statusMsg: string;
  statusTone: StatusTone;
  setStatus: (msg: string, tone?: StatusTone) => void;
}

let nextClipId = 1;

const EMPTY_METRICS: Metrics = { ttfa: "-", rtx: "-", dur: "-", pre: "-", lru: "-", seed: "-" };

function formatClock(sec: number): string {
  const s = Math.max(0, Math.floor(Number.isFinite(sec) ? sec : 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r < 10 ? "0" : ""}${r}`;
}

function estimateDialogueTakeCount(text: string): number {
  if (!SPEAKER_TAG_RE.test(text) && !text.includes("<|audio_separator|>")) return 1;
  let takes = 0;
  let curSpk = 0;
  let lastSpk = -1;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const m = line.match(/^<\|speaker:(\d+)\|>\s*(.*)$/);
    if (m) {
      curSpk = parseInt(m[1], 10);
      if (!m[2].trim()) continue;
    }
    if (curSpk !== lastSpk) {
      takes++;
      lastSpk = curSpk;
    }
  }
  return Math.max(1, takes);
}

export const QuickInferencePanel: React.FC<QuickInferencePanelProps> = ({
  lang,
  info,
  selectedModel,
  busyExternal,
  isGenerating,
  setIsGenerating,
  statusMsg,
  statusTone,
  setStatus,
}) => {
  const t = getT(lang);

  const [mode, setMode] = useState<SynthMode>("single");
  const [speakerCount, setSpeakerCount] = useState(2);
  const [scripts, setScripts] = useState<Record<SynthMode, string>>(() => ({
    single: t.defaultScript,
    dialogue: t.dlgDemo,
    auto: t.defaultScript,
  }));
  const [touched, setTouched] = useState<Record<SynthMode, boolean>>({ single: false, dialogue: false, auto: false });
  const [clips, setClips] = useState<RefClip[]>([]);
  const [temp, setTemp] = useState("0.8");
  const [topP, setTopP] = useState("0.8");
  const [seed, setSeed] = useState("");
  const [streamAutoplay, setStreamAutoplay] = useState(() => safeStorageGet("say_a_stream_autoplay") !== "0");
  const [progPct, setProgPct] = useState(0);
  const [metrics, setMetrics] = useState<Metrics>({ ...EMPTY_METRICS });
  const [audioUrl, setAudioUrl] = useState("");
  const [audioPartial, setAudioPartial] = useState(false);
  const [isStreamPlaying, setIsStreamPlaying] = useState(false);
  const [livePlayedSec, setLivePlayedSec] = useState(0);
  const [liveReceivedSec, setLiveReceivedSec] = useState(0);

  const fileInpRef = useRef<HTMLInputElement | null>(null);
  const uploadTargetSpkRef = useRef<number>(-1);
  const scriptTaRef = useRef<HTMLTextAreaElement | null>(null);
  const outAudRef = useRef<HTMLAudioElement | null>(null);
  const previewAudRef = useRef<HTMLAudioElement | null>(null);
  const abortCtrlRef = useRef<AbortController | null>(null);
  const activeReqIdRef = useRef<number | null>(null);
  const stopReqRef = useRef(false);
  const handoffPendingRef = useRef(false);
  const prevLangRef = useRef<Lang>(lang);
  const prevBusyExtRef = useRef<boolean>(busyExternal);
  const clipsRef = useRef<RefClip[]>(clips);
  const audioUrlRef = useRef<string>(audioUrl);
  clipsRef.current = clips;
  audioUrlRef.current = audioUrl;

  const clearOutputAudio = useCallback(() => {
    handoffPendingRef.current = false;
    if (audioUrlRef.current && audioUrlRef.current.startsWith("blob:")) {
      try { URL.revokeObjectURL(audioUrlRef.current); } catch {}
    }
    setAudioUrl("");
    setAudioPartial(false);
    setLivePlayedSec(0);
    setLiveReceivedSec(0);
    const aud = outAudRef.current;
    if (aud) {
      try {
        aud.pause();
        aud.removeAttribute("src");
        aud.load();
      } catch {}
    }
  }, []);

  // Reset stale audio/metrics when switching model, GPU, or reloading VRAM limit
  useEffect(() => {
    if (busyExternal && !prevBusyExtRef.current) {
      streamPlayer.stop();
      clearOutputAudio();
      setProgPct(0);
      setMetrics({ ...EMPTY_METRICS });
    }
    prevBusyExtRef.current = busyExternal;
  }, [busyExternal, clearOutputAudio]);

  // Smoothly update live streaming playback position while WebAudio is streaming
  useEffect(() => {
    if (!isGenerating && !isStreamPlaying) return;
    const tick = () => {
      setLivePlayedSec(streamPlayer.getPlayedSec());
    };
    tick();
    const id = window.setInterval(tick, 100);
    return () => window.clearInterval(id);
  }, [isGenerating, isStreamPlaying]);

  // Sync untouched default scripts on language toggle
  useEffect(() => {
    if (prevLangRef.current === lang) return;
    prevLangRef.current = lang;
    const nt = getT(lang);
    setScripts((prev) => ({
      single: touched.single ? prev.single : nt.defaultScript,
      dialogue: touched.dialogue ? prev.dialogue : nt.dlgDemo,
      auto: touched.auto ? prev.auto : nt.defaultScript,
    }));
  }, [lang, touched]);

  // Track WebAudio live stream playback state & revoke all blob URLs on unmount
  useEffect(() => {
    streamPlayer.setStateListener((playing) => setIsStreamPlaying(playing));
    return () => {
      streamPlayer.setStateListener(null);
      streamPlayer.stop();
      if (abortCtrlRef.current) abortCtrlRef.current.abort();
      if (audioUrlRef.current.startsWith("blob:")) {
        try { URL.revokeObjectURL(audioUrlRef.current); } catch {}
      }
      for (const c of clipsRef.current) {
        if (c.previewUrl.startsWith("blob:")) {
          try { URL.revokeObjectURL(c.previewUrl); } catch {}
        }
      }
    };
  }, []);

  const maxRefsPerSpk =
    info && Number.isInteger(info.max_refs_per_speaker) && info.max_refs_per_speaker! >= 1
      ? info.max_refs_per_speaker!
      : 4;
  const maxBodyBytes =
    info && Number.isFinite(info.max_http_body_bytes) && info.max_http_body_bytes! >= 1024 * 1024
      ? info.max_http_body_bytes!
      : 64 * 1024 * 1024;
  const safeRefBudget = Math.max(15, Math.floor(((info?.max_seq_len || 2048) - 450) / CODEC_FPS));

  const presets = info?.refs || [];
  const activeClipsFor = (sid: number) => clips.filter((c) => c.speakerId === sid);

  const addPreset = (sid: number, value: string) => {
    if (!value) return;
    const cur = activeClipsFor(sid);
    if (cur.length >= maxRefsPerSpk) {
      setStatus(t.refLimit(maxRefsPerSpk), "err");
      return;
    }
    if (value.startsWith("preset:")) {
      const pname = value.slice(7);
      const p = presets.find((x) => x.name === pname);
      const tr = p?.transcript || "";
      setClips((prev) => [
        ...prev,
        {
          id: nextClipId++,
          speakerId: sid,
          preset: pname,
          name: pname,
          rawInt16: null,
          wavB64: "",
          previewUrl: `/api/ref-audio?name=${encodeURIComponent(pname)}`,
          sec: 0,
          startSec: 0,
          endSec: 0,
          text: tr,
          transcriptOrigin: tr ? "preset" : "user",
        },
      ]);
    }
  };

  const handleUploadFiles = async (sid: number, fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (!files.length) return;
    const free = Math.max(0, maxRefsPerSpk - activeClipsFor(sid).length);
    if (free === 0) {
      setStatus(t.refLimit(maxRefsPerSpk), "err");
      return;
    }
    const accepted = files.slice(0, free);
    for (const file of accepted) {
      setStatus(`${t.decodingRef} (${file.name})`);
      try {
        const dec = await decodeAudioFile(file, t.refTooShort);
        setClips((prev) => [
          ...prev,
          {
            id: nextClipId++,
            speakerId: sid,
            preset: "",
            name: file.name,
            rawInt16: dec.rawInt16,
            wavB64: dec.wavB64,
            previewUrl: dec.previewUrl,
            sec: dec.sec,
            startSec: dec.startSec,
            endSec: dec.endSec,
            text: "",
            transcriptOrigin: "user",
          },
        ]);
        setStatus(`${file.name} (${dec.sec.toFixed(1)}s)`, "ok");
      } catch (e) {
        setStatus(t.errPrefix((e as Error)?.message || t.refLoadErr), "err");
      }
    }
  };

  const removeClip = (clipId: number) => {
    setClips((prev) => {
      const victim = prev.find((c) => c.id === clipId);
      if (victim?.previewUrl.startsWith("blob:")) {
        try { URL.revokeObjectURL(victim.previewUrl); } catch {}
      }
      return prev.filter((c) => c.id !== clipId);
    });
  };

  const clearSpeakerClips = (sid: number) => {
    setClips((prev) => {
      for (const c of prev) {
        if (c.speakerId === sid && c.previewUrl.startsWith("blob:")) {
          try { URL.revokeObjectURL(c.previewUrl); } catch {}
        }
      }
      return prev.filter((c) => c.speakerId !== sid);
    });
  };

  const updateClip = (clipId: number, patch: Partial<RefClip>) => {
    setClips((prev) => prev.map((c) => (c.id === clipId ? { ...c, ...patch } : c)));
  };

  const previewClip = (clip: RefClip) => {
    const aud = previewAudRef.current;
    if (!aud || !clip.previewUrl) return;
    if (aud.src.endsWith(clip.previewUrl) && !aud.paused) {
      aud.pause();
      return;
    }
    aud.src = clip.previewUrl;
    aud.currentTime = Math.max(0, clip.startSec || 0);
    aud.play().catch(() => {});
  };

  const insertSpeakerTag = (sid: number) => {
    const ta = scriptTaRef.current;
    const cur = scripts[mode] || "";
    const caret = ta?.selectionStart ?? cur.length;
    const tag = `<|speaker:${sid}|> `;
    const prefix = caret > 0 && cur[caret - 1] !== "\n" ? "\n" : "";
    const next = cur.slice(0, caret) + prefix + tag + cur.slice(caret);
    setScripts((p) => ({ ...p, [mode]: next }));
    setTouched((p) => ({ ...p, [mode]: true }));
    requestAnimationFrame(() => {
      if (ta) {
        const pos = caret + prefix.length + tag.length;
        ta.focus();
        ta.setSelectionRange(pos, pos);
      }
    });
  };

  const handleStop = async () => {
    handoffPendingRef.current = false;
    if (!isGenerating) {
      streamPlayer.stop();
      outAudRef.current?.pause();
      return;
    }
    stopReqRef.current = true;
    const reqId = activeReqIdRef.current;
    if (abortCtrlRef.current) abortCtrlRef.current.abort();
    streamPlayer.stop();
    if (reqId) await apiCancelRequest(reqId);
  };

  const handleGenerate = async () => {
    if (isGenerating || busyExternal) return;
    const text = (scripts[mode] || "").trim();
    if (!text) {
      setStatus(t.emptyText, "err");
      return;
    }
    if (utf8ByteLength(text) > MAX_TEXT_BYTES) {
      setStatus(t.errPrefix(`Text > ${MAX_TEXT_BYTES} bytes`), "err");
      return;
    }

    // Strict numeric sampling validation
    const tNum = Number(temp.trim());
    if (temp.trim() === "" || !Number.isFinite(tNum) || tNum < 0.05 || tNum > 1.5) {
      setStatus(t.errPrefix(t.invalidTemp), "err");
      return;
    }
    const pNum = Number(topP.trim());
    if (topP.trim() === "" || !Number.isFinite(pNum) || pNum < 0.05 || pNum > 1.0) {
      setStatus(t.errPrefix(t.invalidTopP), "err");
      return;
    }
    let seedNum = -1;
    if (seed.trim() !== "") {
      if (!/^-?\d+$/.test(seed.trim())) {
        setStatus(t.errPrefix(t.invalidSeed), "err");
        return;
      }
      const n = Number(seed.trim());
      if (!Number.isSafeInteger(n) || n < -1 || n > 2147483647) {
        setStatus(t.errPrefix(t.invalidSeed), "err");
        return;
      }
      seedNum = n;
    }

    const activeClips =
      mode === "single"
        ? activeClipsFor(-1)
        : mode === "dialogue"
          ? clips.filter((c) => c.speakerId >= 0 && c.speakerId < speakerCount)
          : [];

    if (mode === "single") {
      if (SPEAKER_TAG_RE.test(text) || text.includes("<|audio_separator|>")) {
        setStatus(t.singleSpeakerTagErr, "err");
        return;
      }
      const secSum = activeClips.reduce((acc, c) => acc + clipSelectedSec(c), 0);
      if (secSum > safeRefBudget) {
        setStatus(t.refCtxWarn(t.modeSingle, secSum, safeRefBudget), "err");
        return;
      }
    } else if (mode === "dialogue") {
      const assignedSpks = new Set(activeClips.map((c) => c.speakerId)).size;
      if (assignedSpks >= 2 && !SPEAKER_TAG_RE.test(text) && !text.includes("<|audio_separator|>")) {
        setStatus(t.dlgPlainTextErr, "err");
        return;
      }
      const estTakes = estimateDialogueTakeCount(text);
      if (estTakes > MAX_TAKES) {
        setStatus(t.tooManyTakesErr(estTakes), "err");
        return;
      }
      for (let s = 0; s < speakerCount; s++) {
        const secSum = activeClipsFor(s).reduce((acc, c) => acc + clipSelectedSec(c), 0);
        if (secSum > safeRefBudget) {
          setStatus(t.refCtxWarn(t.spkName(s), secSum, safeRefBudget), "err");
          return;
        }
      }
    }

    for (const c of activeClips) {
      if (utf8ByteLength(c.text || "") > MAX_REF_TEXT_BYTES) {
        setStatus(t.errPrefix(`${c.name}: transcript > ${MAX_REF_TEXT_BYTES} bytes`), "err");
        return;
      }
    }

    // Build references payload
    let refsPayload: Record<string, unknown>[] = [];
    try {
      refsPayload = activeClips.map((c) => {
        const sid = mode === "dialogue" ? c.speakerId : -1;
        let tr = (c.text || "").trim();
        const cleared = !!(c.preset && c.transcriptOrigin === "cleared" && !tr);
        if (sid >= 0) {
          const stripped = tr.replace(/^\s*<\|speaker:\d+\|>\s*/, "").trim();
          tr = stripped ? `<|speaker:${sid}|> ${stripped}` : "";
        }
        const base: Record<string, unknown> = {
          ...(sid >= 0 ? { speaker_id: sid } : {}),
          ...(cleared ? { no_preset_transcript: true } : {}),
        };
        if (c.rawInt16) {
          const i0 = Math.max(0, Math.min(c.rawInt16.length, Math.round((c.startSec || 0) * CODEC_SR)));
          const rawEnd = c.endSec > c.startSec ? Math.round(c.endSec * CODEC_SR) : c.rawInt16.length;
          const i1 = Math.max(i0, Math.min(c.rawInt16.length, Math.min(rawEnd, i0 + CODEC_SR * MAX_REF_SEC)));
          if (i1 - i0 < Math.round(MIN_REF_SEC * CODEC_SR)) throw new Error(t.refTooShort);
          const sliced = c.rawInt16.subarray(i0, i1);
          return { ...base, pcm16_b64: bytesToBase64(int16ToLittleEndianBytes(sliced)), text: tr };
        }
        if (c.wavB64) {
          return { ...base, wav_b64: c.wavB64, start_sec: Number(c.startSec || 0), end_sec: Number(c.endSec || 0), text: tr };
        }
        return { ...base, preset: c.preset, start_sec: Number(c.startSec || 0), end_sec: Number(c.endSec || 0), text: tr };
      });
    } catch (e) {
      setStatus(t.errPrefix((e as Error)?.message || String(e)), "err");
      return;
    }

    const rawModels = info?.models || [];
    const missingActive = !!(info?.model && info.loaded && !rawModels.some((m) => m.id === info.model));
    const reqModel = selectedModel && !(missingActive && selectedModel === info?.model) ? selectedModel : "";

    const payloadJson = JSON.stringify({
      model: reqModel,
      text,
      references: refsPayload,
      temperature: tNum,
      top_p: pNum,
      seed: seedNum,
      max_frames: 0,
    });
    const bodyBytes = utf8ByteLength(payloadJson);
    if (bodyBytes > maxBodyBytes) {
      setStatus(t.bodyTooLargeErr(bodyBytes / (1024 * 1024)), "err");
      return;
    }

    // Begin streaming synthesis — unload previous <audio> resource immediately so stale duration never lingers
    clearOutputAudio();
    previewAudRef.current?.pause();
    streamPlayer.reset(estimateScriptAudioSec(text));
    if (streamAutoplay) {
      try { streamPlayer.ensureCtx(); } catch {}
    }

    setIsGenerating(true);
    stopReqRef.current = false;
    setProgPct(8);
    setMetrics({ ...EMPTY_METRICS });
    setStatus(t.sending, "");

    const tStart = performance.now();
    let ttfaMs: number | null = null;
    let totalSamples = 0;
    let terminalDone: Record<string, unknown> | null = null;
    const pcmChunks: Int16Array[] = [];
    abortCtrlRef.current = new AbortController();
    activeReqIdRef.current = null;

    try {
      const resp = await fetch("/api/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payloadJson,
        signal: abortCtrlRef.current.signal,
      });
      if (!resp.ok) {
        let errMsg = `HTTP ${resp.status}`;
        try {
          const rawErr = await resp.text();
          const parsed = JSON.parse(rawErr) as { error?: string };
          if (parsed?.error) errMsg = `HTTP ${resp.status}: ${parsed.error}`;
          else if (rawErr) errMsg = `HTTP ${resp.status}: ${rawErr.slice(0, 180)}`;
        } catch {}
        throw new Error(errMsg);
      }

      const reader = resp.body!.getReader();
      let pending = new Uint8Array(0);
      const concatU8 = (a: Uint8Array, b: Uint8Array) => {
        const c = new Uint8Array(a.length + b.length);
        c.set(a, 0);
        c.set(b, a.length);
        return c;
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (value) pending = concatU8(pending, value);
        while (pending.length >= 5) {
          const tag = String.fromCharCode(pending[0]);
          if (tag !== "J" && tag !== "P" && tag !== "D" && tag !== "E") throw new Error(t.streamMalformed);
          const dv = new DataView(pending.buffer, pending.byteOffset, pending.byteLength);
          const len = dv.getUint32(1, true);
          if (len > MAX_STREAM_PACKET_BYTES) throw new Error(t.streamMalformed);
          if (pending.length < 5 + len) break;
          const body = pending.slice(5, 5 + len);
          pending = pending.slice(5 + len);
          if (terminalDone !== null) throw new Error(t.streamMalformed);

          if (tag === "J") {
            let msg: Record<string, unknown>;
            try { msg = JSON.parse(new TextDecoder().decode(body)) as Record<string, unknown>; } catch { throw new Error(t.streamMalformed); }
            if (msg.request_id !== undefined) {
              activeReqIdRef.current = Number(msg.request_id);
              if (stopReqRef.current && activeReqIdRef.current) apiCancelRequest(activeReqIdRef.current);
            }
            if (msg.seed !== undefined) setMetrics((m) => ({ ...m, seed: String(msg.seed) }));
            if (msg.stage === "encoding_ref") setStatus(t.encodingRef);
            else if (msg.stage === "prefill") {
              setStatus(t.prefilling(Number(msg.prompt_rows ?? 0)));
              setProgPct(20);
            } else if (msg.stage === "chunk") {
              const rtx = Number(msg.realtime_x ?? 0);
              const msF = Number(msg.ms_per_frame ?? 0);
              const cIdx = Number(msg.chunk_idx ?? 0);
              if (typeof msg.realtime_x === "number") streamPlayer.setRtX(rtx);
              setMetrics((m) => ({
                ...m,
                ...(typeof msg.prefill_ms === "number" ? { pre: `${(msg.prefill_ms / 1000).toFixed(2)}s` } : {}),
                ...(typeof msg.realtime_x === "number" ? { rtx: `${rtx.toFixed(2)}×` } : {}),
                dur: `${(totalSamples / CODEC_SR).toFixed(2)}s`,
              }));
              setProgPct(Math.min(95, 22 + cIdx * 4));
              if (!streamPlayer.isStarted() && streamAutoplay && streamPlayer.hasPending()) {
                const target = streamPlayer.computeTargetSec();
                if (streamPlayer.getPrebufSec() >= target) {
                  streamPlayer.flush();
                  if (ttfaMs === null) {
                    ttfaMs = performance.now() - tStart;
                    setMetrics((m) => ({ ...m, ttfa: `${(ttfaMs! / 1000).toFixed(2)}s` }));
                  }
                  setStatus(t.streamingPlay(cIdx, rtx, msF));
                } else {
                  setStatus(t.buffering(streamPlayer.getPrebufSec(), target, rtx));
                }
              } else if (streamPlayer.isStarted() && streamAutoplay) {
                setStatus(t.streamingPlay(cIdx, rtx, msF));
              } else {
                setStatus(t.streaming(cIdx, rtx, msF));
              }
            }
          } else if (tag === "P") {
            if ((body.byteLength & 1) !== 0 || totalSamples * 2 + body.byteLength > MAX_SINGLE_AUDIO_BYTES) {
              throw new Error(t.streamMalformed);
            }
            const copy = new Int16Array(body.byteLength / 2);
            const pdv = new DataView(body.buffer, body.byteOffset, body.byteLength);
            for (let i = 0; i < copy.length; i++) copy[i] = pdv.getInt16(i * 2, true);
            pcmChunks.push(copy);
            totalSamples += copy.length;
            setLiveReceivedSec(totalSamples / CODEC_SR);
            if (!streamAutoplay && ttfaMs === null && totalSamples > 0) {
              ttfaMs = performance.now() - tStart;
              setMetrics((m) => ({ ...m, ttfa: `${(ttfaMs! / 1000).toFixed(2)}s` }));
            }
            setMetrics((m) => ({ ...m, dur: `${(totalSamples / CODEC_SR).toFixed(2)}s` }));
            streamPlayer.push(copy, tStart, streamAutoplay, (ms) => {
              if (ttfaMs === null) {
                ttfaMs = ms;
                setMetrics((m) => ({ ...m, ttfa: `${(ms / 1000).toFixed(2)}s` }));
              }
            });
          } else if (tag === "D") {
            let d: Record<string, unknown>;
            try { d = JSON.parse(new TextDecoder().decode(body)) as Record<string, unknown>; } catch { throw new Error(t.streamMalformed); }
            if (!d || typeof d !== "object" || typeof d.cancelled !== "boolean" || typeof d.hit_eos !== "boolean") {
              throw new Error(t.streamMalformed);
            }
            terminalDone = d;
            if (!d.cancelled && !streamPlayer.isStarted() && streamAutoplay && streamPlayer.hasPending()) {
              streamPlayer.flush();
              if (ttfaMs === null) {
                ttfaMs = performance.now() - tStart;
                setMetrics((m) => ({ ...m, ttfa: `${(ttfaMs! / 1000).toFixed(2)}s` }));
              }
            } else if (d.cancelled) {
              streamPlayer.stop();
            }
          } else if (tag === "E") {
            let eObj: { error?: string } | null = null;
            try { eObj = JSON.parse(new TextDecoder().decode(body)) as { error?: string }; } catch {}
            throw new Error((eObj && eObj.error) || "server error");
          }
        }
      }

      if (terminalDone === null || pending.length > 0) throw new Error(t.streamTruncated);

      const d = terminalDone;
      const cancelled = !!d.cancelled;
      const hitEos = !!d.hit_eos;
      const audioSec = Number(d.audio_s ?? d.audio_sec ?? totalSamples / CODEC_SR);
      const totalSec = Number(d.total_s ?? d.total_sec ?? (performance.now() - tStart) / 1000);
      const prefillMs = Number(d.prefill_ms ?? 0);
      const rtx = Number(d.realtime_x ?? 0);
      const msF = Number(d.ms_per_frame ?? 0);
      const e2e = typeof d.e2e_x === "number" ? d.e2e_x : totalSec > 0 ? audioSec / totalSec : 0;
      const lruPct = typeof d.lru_hit_pct === "number" ? d.lru_hit_pct : -1;
      const emptyTakes = Number(d.empty_takes ?? 0);
      const missingTakes =
        typeof d.planned_takes === "number" &&
        typeof d.completed_takes === "number" &&
        d.completed_takes < d.planned_takes;
      const isComplete = !cancelled && hitEos && emptyTakes === 0 && !missingTakes && totalSamples > 0;

      if (!cancelled && totalSamples === 0) throw new Error(t.streamEmpty);

      setMetrics((m) => ({
        ...m,
        pre: `${(prefillMs / 1000).toFixed(2)}s`,
        rtx: `${rtx.toFixed(2)}×`,
        dur: `${audioSec.toFixed(2)}s`,
        lru: lruPct >= 0 ? `${lruPct.toFixed(1)}%` : t.residentAll,
        ...(d.seed !== undefined ? { seed: String(d.seed) } : {}),
      }));
      setProgPct(cancelled ? 0 : 100);
      setStatus(
        t.doneMsg(cancelled ? t.tagStopped : isComplete ? t.tagDone : t.tagIncomplete, audioSec, rtx, msF, totalSec, e2e),
        cancelled ? "" : isComplete ? "ok" : "warn"
      );

      if (pcmChunks.length > 0 && !cancelled) {
        const blob = buildWavBlob(pcmChunks);
        const url = URL.createObjectURL(blob);
        // Mark seamless handoff so <audio onLoadedMetadata> takes over at the exact live playback offset
        handoffPendingRef.current = streamPlayer.isPlaying();
        setAudioUrl(url);
        setAudioPartial(!isComplete);
      }
    } catch (e) {
      if (abortCtrlRef.current && !abortCtrlRef.current.signal.aborted) {
        try { abortCtrlRef.current.abort(); } catch {}
      }
      streamPlayer.stop();
      if ((e as Error)?.name === "AbortError") setStatus(t.aborted, "");
      else setStatus(t.errPrefix((e as Error)?.message || String(e)), "err");
      setProgPct(0);
    } finally {
      setIsGenerating(false);
      abortCtrlRef.current = null;
      activeReqIdRef.current = null;
    }
  };

  const renderRefGroup = (sid: number, label: string, color?: string) => {
    const list = activeClipsFor(sid);
    const hasChoices = presets.length > 0;
    return (
      <div key={sid} className="ref-group">
        <div className="ref-group-head">
          <div className="ref-group-title">
            {color && <span className="spk-dot" style={{ background: color }} />}
            <span>{label}</span>
            <span className="hint">
              {list.length}/{maxRefsPerSpk}
            </span>
          </div>
          <div className="ref-group-actions">
            {hasChoices && (
              <select
                className="select-input select-xs"
                value=""
                aria-label={label}
                onChange={(e) => addPreset(sid, e.target.value)}
              >
                <option value="">{t.pickSavedVoice}</option>
                {presets.map((p) => (
                  <option key={p.name} value={`preset:${p.name}`}>
                    {p.name}
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              className="btn btn-outline btn-xs"
              onClick={() => {
                uploadTargetSpkRef.current = sid;
                fileInpRef.current?.click();
              }}
            >
              {t.uploadFile}
            </button>
            {list.length > 0 && (
              <button type="button" className="btn btn-text btn-xs" onClick={() => clearSpeakerClips(sid)}>
                {t.clearRefs}
              </button>
            )}
          </div>
        </div>

        {list.length > 0 && (
          <div className="ref-chips">
            {list.map((c) => (
              <div key={c.id} className="ref-row">
                <div className="ref-row-top">
                  <button
                    type="button"
                    className="btn btn-outline btn-xs"
                    title="Preview"
                    onClick={() => previewClip(c)}
                  >
                    ▶
                  </button>
                  <strong className="ref-clip-name" title={c.name}>
                    {c.name}
                  </strong>
                  <span className="trim-inline">
                    <input
                      type="number"
                      className="num-mini"
                      min="0"
                      step="0.1"
                      aria-label="start sec"
                      value={c.startSec}
                      onChange={(e) => updateClip(c.id, { startSec: Math.max(0, Number(e.target.value) || 0) })}
                    />
                    <span>–</span>
                    <input
                      type="number"
                      className="num-mini"
                      min="0"
                      step="0.1"
                      aria-label="end sec"
                      value={c.endSec}
                      onChange={(e) => updateClip(c.id, { endSec: Math.max(0, Number(e.target.value) || 0) })}
                    />
                    <span>s</span>
                  </span>
                  <button type="button" className="btn btn-danger-text btn-xs" onClick={() => removeClip(c.id)}>
                    {t.remove}
                  </button>
                </div>
                <input
                  type="text"
                  className="text-input input-xs"
                  placeholder={t.refTrPlaceholder}
                  value={c.text}
                  onChange={(e) =>
                    updateClip(c.id, {
                      text: e.target.value,
                      transcriptOrigin: e.target.value.trim() ? "user" : "cleared",
                    })
                  }
                />
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  const scriptVal = scripts[mode] || "";
  const bytes = utf8ByteLength(scriptVal);
  const loaded = info ? !!info.loaded : true;
  const busy = isGenerating || busyExternal;

  return (
    <section className="console-col console-infer" id="quickInferencePanel">
      <div className="col-head">
        <h2>{t.inferenceSection}</h2>
        <div className="segmented" id="modeTabs" role="group" aria-label="Synthesis Mode">
          {(["single", "dialogue", "auto"] as SynthMode[]).map((m) => (
            <button
              key={m}
              type="button"
              id={m === "single" ? "tabSingle" : m === "dialogue" ? "tabDialogue" : "tabAuto"}
              className={`seg-btn${mode === m ? " active" : ""}`}
              aria-pressed={mode === m}
              onClick={() => setMode(m)}
            >
              {m === "single" ? t.modeSingle : m === "dialogue" ? t.modeDialogue : t.modeAuto}
            </button>
          ))}
        </div>
      </div>

      {/* Unified Inference Workspace Panel */}
      <div className="panel">
        {/* 1. Reference Audio */}
        <div className="field-block">
          {mode === "auto" ? (
            <p className="hint" id="autoVoiceNotice">
              {t.autoHint}
            </p>
          ) : mode === "single" ? (
            renderRefGroup(-1, t.refLabel)
          ) : (
            <div className="dlg-refs">
              <div className="field-top">
                <span className="field-label">{t.refLabel}</span>
                <div className="ref-group-actions">
                  <button
                    type="button"
                    id="addSpkBtn"
                    className="btn btn-outline btn-xs"
                    disabled={speakerCount >= 4}
                    onClick={() => setSpeakerCount((n) => Math.min(4, n + 1))}
                  >
                    {t.addSpk}
                  </button>
                  <button
                    type="button"
                    id="remSpkBtn"
                    className="btn btn-text btn-xs"
                    disabled={speakerCount <= 2}
                    onClick={() => {
                      const rem = speakerCount - 1;
                      clearSpeakerClips(rem);
                      setSpeakerCount(rem);
                    }}
                  >
                    {t.remSpk}
                  </button>
                </div>
              </div>
              {Array.from({ length: speakerCount }, (_, sid) =>
                renderRefGroup(sid, t.spkName(sid), SPK_COLORS[sid % SPK_COLORS.length])
              )}
            </div>
          )}

          <input
            ref={fileInpRef}
            type="file"
            id="refFile"
            className="hidden"
            accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a,.opus,.aac,.webm"
            multiple
            onChange={(e) => {
              const fl = e.target.files;
              if (fl && fl.length) handleUploadFiles(uploadTargetSpkRef.current, fl);
              e.target.value = "";
            }}
          />
          <audio ref={previewAudRef} className="hidden" preload="none" />
        </div>

        <div className="divider" />

        {/* 2. Script & Sampling */}
        <div className="field-block">
        <div className="field-top">
          <label className="field-label" htmlFor="script">
            {t.scriptLabel}
          </label>
          <span className="hint" id="charCount" style={bytes > MAX_TEXT_BYTES ? { color: "var(--err)" } : undefined}>
            {t.chars(scriptVal.length, bytes)}
          </span>
        </div>

        {mode === "dialogue" && (
          <div className="insert-row">
            <span className="hint">{t.spkInsertHint}</span>
            {Array.from({ length: speakerCount }, (_, sid) => (
              <button key={sid} type="button" className="chip-btn" onClick={() => insertSpeakerTag(sid)}>
                <span className="spk-dot" style={{ background: SPK_COLORS[sid % SPK_COLORS.length] }} />
                {t.spkName(sid)}
              </button>
            ))}
          </div>
        )}

        <textarea
          ref={scriptTaRef}
          id="script"
          className="script-area"
          rows={5}
          placeholder={t.scriptPh}
          value={scriptVal}
          onChange={(e) => {
            setScripts((p) => ({ ...p, [mode]: e.target.value }));
            setTouched((p) => ({ ...p, [mode]: true }));
          }}
        />

        <div className="sample-row">
          {mode === "dialogue" ? (
            <button
              type="button"
              className="chip-btn"
              onClick={() => {
                setScripts((p) => ({ ...p, dialogue: t.dlgDemo }));
                setTouched((p) => ({ ...p, dialogue: true }));
              }}
            >
              {t.sampleDlg}
            </button>
          ) : (
            <>
              <button
                type="button"
                className="chip-btn"
                onClick={() => {
                  setScripts((p) => ({ ...p, [mode]: "네, 알겠습니다. 바로 확인해 볼게요." }));
                  setTouched((p) => ({ ...p, [mode]: true }));
                }}
              >
                {t.sampleKo}
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() => {
                  setScripts((p) => ({
                    ...p,
                    [mode]: "[chuckles] 오늘 정말 고생 많으셨어요. [sighs] 잠깐 쉬면서 커피 한 잔 하실래요?",
                  }));
                  setTouched((p) => ({ ...p, [mode]: true }));
                }}
              >
                {t.sampleExpr}
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() => {
                  setScripts((p) => ({ ...p, [mode]: "こんにちは、先生！今日もいい天気ですね。" }));
                  setTouched((p) => ({ ...p, [mode]: true }));
                }}
              >
                {t.sampleJa}
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() => {
                  setScripts((p) => ({
                    ...p,
                    [mode]: "Say-A streams real-time speech directly from a standalone native binary.",
                  }));
                  setTouched((p) => ({ ...p, [mode]: true }));
                }}
              >
                {t.sampleEn}
              </button>
            </>
          )}
        </div>

        <div className="sampling-row">
          <label className="mini-field">
            <span>{t.lblTemp}</span>
            <input
              id="temp"
              type="number"
              className="num-input"
              min="0.05"
              max="1.5"
              step="0.05"
              value={temp}
              onChange={(e) => setTemp(e.target.value)}
            />
          </label>
          <label className="mini-field">
            <span>{t.lblTopP}</span>
            <input
              id="topP"
              type="number"
              className="num-input"
              min="0.05"
              max="1.0"
              step="0.05"
              value={topP}
              onChange={(e) => setTopP(e.target.value)}
            />
          </label>
          <label className="mini-field">
            <span>{t.lblSeed}</span>
            <input
              id="seed"
              type="number"
              className="num-input"
              step="1"
              placeholder={t.seedPh}
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
          </label>
          <button
            type="button"
            className="btn btn-text btn-xs"
            onClick={() => {
              setTemp("0.8");
              setTopP("0.8");
              setSeed("");
            }}
          >
            {t.resetSampling}
          </button>
        </div>

        <div className="action-bar">
          <label className="check-label">
            <input
              type="checkbox"
              id="streamToggle"
              checked={streamAutoplay}
              onChange={(e) => {
                setStreamAutoplay(e.target.checked);
                safeStorageSet("say_a_stream_autoplay", e.target.checked ? "1" : "0");
              }}
            />
            <span>{t.streamAutoplay}</span>
          </label>
          <div className="action-btns">
            <button
              type="button"
              id="genBtn"
              className="btn btn-primary"
              disabled={busy || !loaded}
              onClick={handleGenerate}
            >
              {t.genBtn}
            </button>
            {(isGenerating || isStreamPlaying) && (
              <button type="button" id="stopBtn" className="btn btn-danger" onClick={handleStop}>
                {t.stopBtn}
              </button>
            )}
          </div>
        </div>
        </div>

        <div className="divider" />

        {/* 3. Output & Telemetry */}
        <div className="output-block">
        <div className={`status-banner${statusTone ? " " + statusTone : ""}`} id="statusBox" role="status" aria-live="polite">
          {statusMsg}
        </div>
        <div className="prog-track">
          <div className="prog-fill" id="progBar" style={{ width: `${progPct}%` }} />
        </div>

        <div className="player-row">
          {isGenerating && !audioUrl && (
            <div className="live-audio-bar" id="liveStreamBar" role="status" aria-live="off">
              <span className={`live-pill${isStreamPlaying ? " playing" : ""}`}>
                <span className="live-dot" />
                {isStreamPlaying
                  ? t.livePlayingTag
                  : streamAutoplay && liveReceivedSec > 0
                    ? t.liveBufferingTag
                    : t.liveGeneratingTag}
              </span>
              <div className="live-track">
                <div
                  className="live-track-buf"
                  style={{ width: `${liveReceivedSec > 0 ? 100 : Math.min(100, progPct)}%` }}
                />
                <div
                  className="live-track-play"
                  style={{
                    width: `${
                      liveReceivedSec > 0
                        ? Math.max(0, Math.min(100, (livePlayedSec / liveReceivedSec) * 100)).toFixed(1)
                        : "0"
                    }%`,
                  }}
                />
              </div>
              <span className="mono-pill" id="liveTimeReadout">
                {`${formatClock(livePlayedSec)} / ${formatClock(liveReceivedSec)}`}
              </span>
            </div>
          )}
          <audio
            ref={outAudRef}
            id="outAudio"
            controls
            src={audioUrl || undefined}
            className={`native-audio${isGenerating && !audioUrl ? " hidden" : ""}`}
            onPlay={() => {
              handoffPendingRef.current = false;
              streamPlayer.stop();
            }}
            onLoadedMetadata={(e) => {
              if (!handoffPendingRef.current) return;
              handoffPendingRef.current = false;
              if (!streamPlayer.isPlaying()) return;
              const aud = e.currentTarget;
              const played = streamPlayer.getPlayedSec();
              const dur = Number.isFinite(aud.duration) && aud.duration > 0 ? aud.duration : 0;
              if (dur === 0 || played < dur - 0.12) {
                try { aud.currentTime = played; } catch {}
                streamPlayer.stop();
                aud.play().catch(() => {});
              } else {
                streamPlayer.stop();
              }
            }}
          />
          <a
            id="dlLink"
            className={`btn btn-outline btn-sm${audioUrl ? "" : " hidden"}`}
            href={audioUrl || undefined}
            download="say_a_output.wav"
          >
            {audioPartial ? t.dlWavPartial : t.dlWav}
          </a>
        </div>

        <div className="metrics-strip">
          <div className="metric-cell">
            <span>{t.kTtfa}</span>
            <strong id="mTtfa">{metrics.ttfa}</strong>
          </div>
          <div className="metric-cell">
            <span>{t.kRtx}</span>
            <strong id="mRtx">{metrics.rtx}</strong>
          </div>
          <div className="metric-cell">
            <span>{t.kDur}</span>
            <strong id="mDur">{metrics.dur}</strong>
          </div>
          <div className="metric-cell">
            <span>{t.kPre}</span>
            <strong id="mPre">{metrics.pre}</strong>
          </div>
          <div className="metric-cell">
            <span>{t.kLru}</span>
            <strong id="mLru">{metrics.lru}</strong>
          </div>
          <div className="metric-cell">
            <span>Seed</span>
            <strong id="mSeed">{metrics.seed}</strong>
          </div>
        </div>
        </div>
      </div>
    </section>
  );
};
