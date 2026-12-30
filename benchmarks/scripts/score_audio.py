#!/usr/bin/env python3
"""Say-A Engine-Agnostic Quantitative TTS Evaluation Scorer (CC BY-NC-SA 4.0).

Computes publication-grade Tier 1 + Tier 2 audio quality metrics with zero survivorship bias:
  - ASR: openai/whisper-large-v3-turbo (EN WER, KO CER, JA NFKC+Kana CER; unclipped; Plain vs Expressive)
  - Speaker Similarity: microsoft/wavlm-base-plus-sv SIM-o (same-lingual vs cross-lingual + Random Imposter floor)
  - Perceptual Quality: UTMOS (utmos22_strong) + Microsoft DNSMOS P.835 ONNX (OVRL, SIG, BAK) + HF energy ratio
  - True Completion Rate (denominator = ALL attempts incl. rc!=0) + 5-class Failure Taxonomy
  - Exact Matched-Subset comparison + Paired Bootstrap 95% CI (B=10,000) + Wilcoxon signed-rank p-value
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal, stats

TAG_RE = re.compile(r"\[[^\]]+\]")
DNSMOS_URL = "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
DNSMOS_SR = 16000
DNSMOS_LEN = int(9.01 * DNSMOS_SR)  # 144160 samples


# ---------------------------------------------------------------------------
# Audio loading & acoustic diagnostics (format-safe, zero 1024-reshape crash)
# ---------------------------------------------------------------------------

def load_wav_mono(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def resample_audio(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(x) == 0:
        return x.astype(np.float32, copy=False)
    g = math.gcd(src_sr, dst_sr)
    return signal.resample_poly(x, dst_sr // g, src_sr // g).astype(np.float32)


def compute_acoustics(x: np.ndarray, sr: int) -> Dict[str, float]:
    dur_s = len(x) / float(max(sr, 1))
    if len(x) == 0:
        return {"dur_s": 0.0, "rms_db": -120.0, "clip_pct": 0.0, "max_gap_s": 0.0, "hf_energy_ratio": 0.0}
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-6))
    clip_pct = float(np.mean(np.abs(x) >= 0.995) * 100.0)

    # Frame-level adaptive silence gap detection (50ms frames, interior gaps between active speech)
    hop = max(1, int(sr * 0.05))
    n_frames = len(x) // hop
    max_gap_s = 0.0
    if n_frames >= 4:
        frames = x[: n_frames * hop].reshape(n_frames, hop)
        frm_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        thresh = max(1e-3, float(np.percentile(frm_rms, 90)) * 0.03)
        active = frm_rms >= thresh
        idx = np.where(active)[0]
        if len(idx) >= 2:
            interior = active[idx[0] : idx[-1] + 1]
            cur = best = 0
            for v in interior:
                if not v:
                    cur += 1
                    if cur > best:
                        best = cur
                else:
                    cur = 0
            max_gap_s = round(best * 0.05, 2)

    # High-frequency energy ratio (8-22 kHz vs 0-8 kHz) catches metallic vocoder buzz UTMOS 16 kHz misses
    hf_ratio = 0.0
    if sr >= 22050 and len(x) >= 2048:
        freqs, psd = signal.welch(x, fs=sr, nperseg=min(2048, len(x)))
        lo = float(np.sum(psd[(freqs >= 50.0) & (freqs < 8000.0)]))
        hi = float(np.sum(psd[(freqs >= 8000.0) & (freqs <= min(22000.0, sr / 2.0))]))
        hf_ratio = hi / max(lo, 1e-12)

    return {
        "dur_s": round(dur_s, 3),
        "rms_db": round(rms_db, 2),
        "clip_pct": round(clip_pct, 4),
        "max_gap_s": round(max_gap_s, 2),
        "hf_energy_ratio": round(hf_ratio, 6),
    }


# ---------------------------------------------------------------------------
# Language-aware text normalization & unclipped Levenshtein (S/D/I)
# ---------------------------------------------------------------------------

def levenshtein_ops(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int, int]:
    """Return (distance, substitutions, deletions, insertions) — strictly unclipped."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=eq, 1=sub, 2=del, 3=ins
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 3
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                bt[i][j] = 0
            else:
                sub = dp[i - 1][j - 1] + 1
                dl = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dl, ins)
                dp[i][j] = best
                bt[i][j] = 1 if best == sub else (2 if best == dl else 3)
    i, j = n, m
    s = d = ins_c = 0
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0:
            i -= 1
            j -= 1
        elif op == 1:
            s += 1
            i -= 1
            j -= 1
        elif op == 2:
            d += 1
            i -= 1
        else:
            ins_c += 1
            j -= 1
    return dp[n][m], s, d, ins_c


class TextNormalizer:
    def __init__(self) -> None:
        self._en = None
        try:
            from whisper_normalizer.english import EnglishTextNormalizer  # type: ignore
            self._en = EnglishTextNormalizer()
        except Exception:
            pass

    @staticmethod
    def _ja_katakana_to_hiragana(text: str) -> str:
        import unicodedata

        norm = unicodedata.normalize("NFKC", text or "")
        out: List[str] = []
        for ch in norm:
            code = ord(ch)
            # Map standard Katakana (ァ..ヶ) to Hiragana (ぁ..ゖ) using pure stdlib (Zero-GPL)
            if 0x30A1 <= code <= 0x30F6:
                out.append(chr(code - 0x60))
            else:
                out.append(ch)
        return "".join(out)

    @staticmethod
    def strip_tags(text: str) -> str:
        return re.sub(r"\s+", " ", TAG_RE.sub(" ", text or "")).strip()

    @staticmethod
    def has_tags(text: str) -> bool:
        return bool(TAG_RE.search(text or ""))

    def normalize(self, text: str, lang: str) -> Tuple[List[str], str]:
        cleaned = self.strip_tags(text)
        if lang == "en":
            norm = self._en(cleaned) if self._en is not None else re.sub(r"[^a-z0-9'\s]", " ", cleaned.lower())
            tokens = [t for t in norm.split() if t]
            return tokens, "wer"
        if lang == "ja":
            kana = self._ja_katakana_to_hiragana(cleaned)
            # Keep Hiragana, CJK Kanji/iteration mark, and ASCII alphanumerics
            kana = re.sub(r"[^\u3040-\u309f\u4e00-\u9fff\u30050-9a-zA-Z]", "", kana.lower())
            return list(kana), "cer_ja_nfkc_kana"
        # Korean (and fallback): keep Hangul syllables + alphanumeric, strip whitespace/punctuation
        norm = re.sub(r"[^0-9a-zA-Z가-힣]", "", cleaned.lower())
        return list(norm), "cer_ko"


def has_ngram_loop(tokens: Sequence[str], n: int = 3, min_repeats: int = 3) -> bool:
    if len(tokens) < n * min_repeats:
        return False
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        counts[ng] = counts.get(ng, 0) + 1
        if counts[ng] >= min_repeats:
            return True
    return False


# ---------------------------------------------------------------------------
# Neural Scorers: Whisper-large-v3-turbo, WavLM-base-plus-sv, UTMOS, DNSMOS
# ---------------------------------------------------------------------------

class WhisperScorer:
    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.model_id = model_id
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, dtype=self.dtype, low_cpu_mem_usage=True
        ).to(device)
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.max_length = None
        self.model.eval()
        self.lang_map = {"ko": "korean", "ja": "japanese", "en": "english"}

    def transcribe(self, wav_16k: np.ndarray, lang: str) -> str:
        import torch

        if len(wav_16k) == 0:
            return ""
        # Handle >30s audio safely via chunking
        chunk_len = 29 * 16000
        parts: List[str] = []
        w_lang = self.lang_map.get(lang, "english")
        for start in range(0, len(wav_16k), chunk_len):
            seg = wav_16k[start : start + chunk_len]
            if len(seg) < 800:
                continue
            feats = self.processor(seg, sampling_rate=16000, return_tensors="pt").input_features.to(
                self.device, dtype=self.dtype
            )
            with torch.inference_mode():
                gen_ids = self.model.generate(
                    feats, language=w_lang, task="transcribe", max_new_tokens=256
                )
            parts.append(self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip())
        return " ".join(p for p in parts if p).strip()


class WavLMSpeakerScorer:
    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.model_id = model_id
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = WavLMForXVector.from_pretrained(model_id).to(device)
        self.model.eval()
        self._cache: Dict[str, np.ndarray] = {}

    def embed(self, wav_16k: np.ndarray, cache_key: Optional[str] = None) -> np.ndarray:
        import torch

        if cache_key and cache_key in self._cache:
            return self._cache[cache_key]
        # Cap at 20s to avoid excessive attention memory on very long clips
        seg = wav_16k[: 20 * 16000]
        inputs = self.fe(seg, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = self.model(**inputs).embeddings[0]
            emb = torch.nn.functional.normalize(emb, dim=-1).cpu().numpy().astype(np.float32)
        if cache_key:
            self._cache[cache_key] = emb
        return emb

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


class UTMOSScorer:
    def __init__(self, device: str) -> None:
        import torch

        self.device = device
        self.model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        self.model = self.model.to(device).eval()

    def score(self, wav_16k: np.ndarray) -> float:
        import torch

        if len(wav_16k) < 1600:
            return 0.0
        # Evaluate in <=15s windows to stay memory-safe on long audio
        win = 15 * 16000
        vals: List[float] = []
        for s in range(0, len(wav_16k), win):
            seg = wav_16k[s : s + win]
            if len(seg) < 1600:
                continue
            t = torch.from_numpy(seg).float().unsqueeze(0).to(self.device)
            with torch.inference_mode():
                vals.append(float(self.model(t, 16000).item()))
        return round(float(np.mean(vals)), 4) if vals else 0.0


class DNSMOSP835Scorer:
    """Official Microsoft DNSMOS P.835 ONNX scorer (SIG, BAK, OVRL)."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        if not onnx_path.is_file():
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(DNSMOS_URL, str(onnx_path))
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        self.p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        self.p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

    def score(self, wav_16k: np.ndarray) -> Dict[str, float]:
        if len(wav_16k) < 1600:
            return {"dnsmos_sig": 0.0, "dnsmos_bak": 0.0, "dnsmos_ovrl": 0.0}
        audio = wav_16k.astype(np.float32)
        while len(audio) < DNSMOS_LEN:
            audio = np.concatenate([audio, audio])
        num_hops = max(1, int(math.floor(len(audio) / DNSMOS_SR) - 9.01) + 1)
        sigs, baks, ovrs = [], [], []
        for idx in range(num_hops):
            s = idx * DNSMOS_SR
            seg = audio[s : s + DNSMOS_LEN]
            if len(seg) < DNSMOS_LEN:
                continue
            out = self.sess.run(None, {self.in_name: seg[np.newaxis, :]})[0][0]
            sigs.append(float(self.p_sig(out[0])))
            baks.append(float(self.p_bak(out[1])))
            ovrs.append(float(self.p_ovr(out[2])))
        return {
            "dnsmos_sig": round(float(np.mean(sigs)), 4),
            "dnsmos_bak": round(float(np.mean(baks)), 4),
            "dnsmos_ovrl": round(float(np.mean(ovrs)), 4),
        }


# ---------------------------------------------------------------------------
# Statistical aggregation (Bootstrap 95% CI + Paired Wilcoxon)
# ---------------------------------------------------------------------------

def bootstrap_ci(vals: Sequence[float], n_boot: int = 10000, seed: int = 2026) -> Optional[Dict[str, Any]]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return None
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    if len(arr) == 1:
        return {"n": 1, "mean": round(mean, 4), "median": round(median, 4), "ci95": [round(mean, 4), round(mean, 4)]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(arr)),
        "mean": round(mean, 4),
        "median": round(median, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def paired_delta_stats(
    model_rows: Sequence[Dict[str, Any]],
    base_map: Dict[Tuple[str, int], Dict[str, Any]],
    metric_key: str,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Optional[Dict[str, Any]]:
    diffs: List[float] = []
    m_vals: List[float] = []
    b_vals: List[float] = []
    for r in model_rows:
        if r.get("rc") != 0:
            continue
        b = base_map.get((str(r["case_id"]), int(r.get("seed", 42))))
        if not b or b.get("rc") != 0:
            continue
        mv, bv = r.get(metric_key), b.get(metric_key)
        if mv is None or bv is None or not (math.isfinite(mv) and math.isfinite(bv)):
            continue
        m_vals.append(float(mv))
        b_vals.append(float(bv))
        diffs.append(float(mv) - float(bv))
    if not diffs:
        return None
    ci = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    p_val: Optional[float] = None
    if len(diffs) >= 5 and any(abs(d) > 1e-12 for d in diffs):
        try:
            p_val = round(float(stats.wilcoxon(m_vals, b_vals, zero_method="wilcox").pvalue), 4)
        except Exception:
            p_val = None
    return {
        "n_pairs": len(diffs),
        "delta_mean": ci["mean"] if ci else 0.0,
        "delta_ci95": ci["ci95"] if ci else [0.0, 0.0],
        "wilcoxon_p": p_val,
    }


def infer_ref_lang(ref_name: str) -> str:
    low = (ref_name or "").lower()
    if "_ko" in low or "korean" in low:
        return "ko"
    if "_ja" in low or "japanese" in low:
        return "ja"
    if "_en" in low or "english" in low:
        return "en"
    return "unknown"


def classify_failure(
    rc: int,
    wav_exists: bool,
    err_rate: Optional[float],
    len_ratio: Optional[float],
    max_gap_s: Optional[float],
    has_loop: bool,
) -> Optional[str]:
    if rc != 0 or not wav_exists:
        return "crash_oom"
    if max_gap_s is not None and max_gap_s > 2.5:
        return "dead_air"
    if has_loop or (len_ratio is not None and len_ratio > 1.45):
        return "loop_tail"
    if len_ratio is not None and len_ratio < 0.70 and (err_rate is None or err_rate > 0.25):
        return "truncation"
    if err_rate is not None and err_rate > 0.25:
        return "gibberish"
    return None


def summarize_group(
    rows: Sequence[Dict[str, Any]],
    base_map: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    n_total = len(rows)
    n_rc_ok = sum(1 for r in rows if r.get("rc") == 0 and r.get("failure_tag") != "crash_oom")
    fail_counts = {"crash_oom": 0, "truncation": 0, "loop_tail": 0, "dead_air": 0, "gibberish": 0}
    for r in rows:
        ft = r.get("failure_tag")
        if ft in fail_counts:
            fail_counts[ft] += 1
    n_pass = sum(1 for r in rows if r.get("failure_tag") is None)
    ok_rows = [r for r in rows if r.get("rc") == 0 and r.get("failure_tag") != "crash_oom"]
    plain_rows = [r for r in ok_rows if r.get("category") == "plain"]
    expr_rows = [r for r in ok_rows if r.get("category") == "expressive"]

    def _vals(src, k):
        return [r[k] for r in src if r.get(k) is not None]

    out: Dict[str, Any] = {
        "n_total": n_total,
        "n_rc_ok": n_rc_ok,
        "n_pass": n_pass,
        "true_completion_rate": round(n_pass / max(n_total, 1), 4),
        "failure_counts": fail_counts,
        "error_all": bootstrap_ci(_vals(ok_rows, "error_rate")),
        "error_plain": bootstrap_ci(_vals(plain_rows, "error_rate")),
        "error_expressive": bootstrap_ci(_vals(expr_rows, "error_rate")),
        "error_by_lang": {
            lg: bootstrap_ci(_vals([r for r in ok_rows if r.get("lang") == lg], "error_rate"))
            for lg in ("ko", "ja", "en")
        },
        "sim_o_all": bootstrap_ci(_vals(ok_rows, "sim_o")),
        "sim_o_same_lang": bootstrap_ci(_vals([r for r in ok_rows if r.get("sim_regime") == "same_lang"], "sim_o")),
        "sim_o_cross_lang": bootstrap_ci(_vals([r for r in ok_rows if r.get("sim_regime") == "cross_lang"], "sim_o")),
        "utmos": bootstrap_ci(_vals(ok_rows, "utmos")),
        "dnsmos_ovrl": bootstrap_ci(_vals(ok_rows, "dnsmos_ovrl")),
        "dnsmos_sig": bootstrap_ci(_vals(ok_rows, "dnsmos_sig")),
        "dnsmos_bak": bootstrap_ci(_vals(ok_rows, "dnsmos_bak")),
        "hf_energy_ratio": bootstrap_ci(_vals(ok_rows, "hf_energy_ratio")),
        "clip_pct_mean": round(float(np.mean(_vals(ok_rows, "clip_pct"))), 4) if _vals(ok_rows, "clip_pct") else None,
        "max_gap_median_s": round(float(np.median(_vals(ok_rows, "max_gap_s"))), 2) if _vals(ok_rows, "max_gap_s") else None,
        "x_rt_median": round(float(np.median(_vals(ok_rows, "x_rt"))), 2) if _vals(ok_rows, "x_rt") else None,
        "peak_vram_max_gib": round(float(max(_vals(rows, "peak_vram_gib"))), 2) if _vals(rows, "peak_vram_gib") else None,
    }
    if base_map:
        out["deltas_vs_baseline"] = {
            k: paired_delta_stats(rows, base_map, k)
            for k in ("error_rate", "sim_o", "utmos", "dnsmos_ovrl")
        }
    return out


def compute_imposter_floor(wavlm: WavLMSpeakerScorer, ref_dir: Path) -> Optional[Dict[str, Any]]:
    if not ref_dir.is_dir():
        return None
    wavs = sorted(ref_dir.glob("*.wav"))
    if len(wavs) < 2:
        return None
    embs: List[Tuple[str, np.ndarray]] = []
    for p in wavs:
        x, sr = load_wav_mono(p)
        embs.append((p.name, wavlm.embed(resample_audio(x, sr, 16000), cache_key=str(p.resolve()))))
    sims: List[float] = []
    for i in range(len(embs)):
        for j in range(i + 1, len(embs)):
            sims.append(wavlm.cosine(embs[i][1], embs[j][1]))
    return {
        "n_speakers": len(embs),
        "n_pairs": len(sims),
        "mean": round(float(np.mean(sims)), 4),
        "max": round(float(np.max(sims)), 4),
        "min": round(float(np.min(sims)), 4),
    }


def _git_short_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=3,
        ).strip()
    except Exception:
        return "untracked"


def main() -> None:
    ap = argparse.ArgumentParser(description="Say-A Engine-Agnostic Quantitative Audio Evaluation Scorer")
    ap.add_argument("--input", required=True, help="Input JSON (list of sample dicts or {samples: [...]})")
    ap.add_argument("--ref-dir", default="", help="Directory containing reference .wav files for SIM-o")
    ap.add_argument("--baseline", default="", help="Model name to use as paired Delta/CI/Wilcoxon baseline")
    ap.add_argument("--asr-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--speaker-model", default="microsoft/wavlm-base-plus-sv")
    ap.add_argument("--dnsmos-onnx", default="", help="Path to cache/load Microsoft DNSMOS sig_bak_ovr.onnx")
    ap.add_argument("--no-utmos", action="store_true", help="Skip UTMOS scoring")
    ap.add_argument("--no-dnsmos", action="store_true", help="Skip DNSMOS scoring")
    ap.add_argument("--device", default="auto", help="cuda | cuda:0 | cpu | auto")
    ap.add_argument("--out-json", required=True, help="Output scored report JSON path")
    args = ap.parse_args()

    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    in_path = Path(args.input).resolve()
    raw_in = json.loads(in_path.read_text(encoding="utf-8"))
    raw_samples: List[Dict[str, Any]] = raw_in["samples"] if isinstance(raw_in, dict) and "samples" in raw_in else raw_in
    ref_dir = Path(args.ref_dir).resolve() if args.ref_dir else Path("")

    print(f"[score_audio] device={device} samples={len(raw_samples)} asr={args.asr_model}", flush=True)
    norm = TextNormalizer()
    whisper = WhisperScorer(args.asr_model, device=device)
    wavlm = WavLMSpeakerScorer(args.speaker_model, device=device)
    utmos = None if args.no_utmos else UTMOSScorer(device=device)
    dnsmos_path = (
        Path(args.dnsmos_onnx)
        if args.dnsmos_onnx
        else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "say-a-eval" / "sig_bak_ovr.onnx"
    )
    dnsmos = None if args.no_dnsmos else DNSMOSP835Scorer(dnsmos_path)

    imposter_floor = compute_imposter_floor(wavlm, ref_dir) if ref_dir and ref_dir.is_dir() else None
    if imposter_floor:
        print(f"[score_audio] WavLM Imposter Floor ({imposter_floor['n_speakers']} speakers): mean={imposter_floor['mean']} max={imposter_floor['max']}", flush=True)

    # Also score reference clips with UTMOS/DNSMOS as an empirical ceiling reference
    ref_quality: Dict[str, Any] = {}
    if ref_dir and ref_dir.is_dir():
        ref_utmos, ref_ovrl = [], []
        for rp in sorted(ref_dir.glob("*.wav")):
            rx, rsr = load_wav_mono(rp)
            rx16 = resample_audio(rx, rsr, 16000)
            if utmos is not None:
                ref_utmos.append(utmos.score(rx16))
            if dnsmos is not None:
                ref_ovrl.append(dnsmos.score(rx16)["dnsmos_ovrl"])
        ref_quality = {
            "n_refs": len(list(ref_dir.glob("*.wav"))),
            "utmos_mean": round(float(np.mean(ref_utmos)), 4) if ref_utmos else None,
            "dnsmos_ovrl_mean": round(float(np.mean(ref_ovrl)), 4) if ref_ovrl else None,
        }

    scored: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_samples, 1):
        model_name = str(row.get("model", "unknown"))
        case_id = str(row.get("case_id", f"case_{idx:03d}"))
        lang = str(row.get("lang", "ko")).lower()
        seed = int(row.get("seed", 42))
        text = str(row.get("text", ""))
        category = str(row.get("category") or ("expressive" if norm.has_tags(text) else "plain"))
        rc = int(row.get("rc", 0))
        wav_path = Path(str(row.get("wav", ""))) if row.get("wav") else Path("")
        wav_exists = bool(wav_path and wav_path.is_file() and wav_path.stat().st_size > 44)

        rec: Dict[str, Any] = {
            "model": model_name,
            "case_id": case_id,
            "lang": lang,
            "category": category,
            "seed": seed,
            "ref": str(row.get("ref") or ""),
            "text": text,
            "rc": rc,
            "x_rt": row.get("x_rt"),
            "peak_vram_gib": row.get("peak_vram_gib"),
            "asr_hyp": "",
            "error_rate": None,
            "error_metric": "wer" if lang == "en" else ("cer_ja_kana" if lang == "ja" else "cer_ko"),
            "edit_ops": None,
            "len_ratio": None,
            "sim_o": None,
            "sim_regime": "no_ref",
            "utmos": None,
            "dnsmos_ovrl": None,
            "dnsmos_sig": None,
            "dnsmos_bak": None,
            "dur_s": None,
            "rms_db": None,
            "clip_pct": None,
            "max_gap_s": None,
            "hf_energy_ratio": None,
            "failure_tag": None,
        }

        if rc == 0 and wav_exists:
            x, sr = load_wav_mono(wav_path)
            ac = compute_acoustics(x, sr)
            rec.update(ac)
            x16 = resample_audio(x, sr, 16000)

            hyp = whisper.transcribe(x16, lang)
            ref_toks, err_metric = norm.normalize(text, lang)
            hyp_toks, _ = norm.normalize(hyp, lang)
            dist, s_op, d_op, i_op = levenshtein_ops(ref_toks, hyp_toks)
            err_rate = round(dist / float(max(len(ref_toks), 1)), 4)  # Strictly unclipped!
            len_ratio = round(len(hyp_toks) / float(max(len(ref_toks), 1)), 4)
            loop_flag = has_ngram_loop(hyp_toks, n=3 if lang == "en" else 5, min_repeats=3)

            rec["asr_hyp"] = hyp
            rec["error_metric"] = err_metric
            rec["error_rate"] = err_rate
            rec["edit_ops"] = {"sub": s_op, "del": d_op, "ins": i_op, "ref_len": len(ref_toks)}
            rec["len_ratio"] = len_ratio

            if utmos is not None:
                rec["utmos"] = utmos.score(x16)
            if dnsmos is not None:
                rec.update(dnsmos.score(x16))

            ref_name = rec["ref"]
            if ref_name and ref_name.lower() != "none" and ref_dir and ref_dir.is_dir():
                rp = ref_dir / os.path.basename(ref_name)
                if rp.is_file():
                    rx, rsr = load_wav_mono(rp)
                    remb = wavlm.embed(resample_audio(rx, rsr, 16000), cache_key=str(rp.resolve()))
                    gemb = wavlm.embed(x16)
                    rec["sim_o"] = round(wavlm.cosine(gemb, remb), 4)
                    rlang = infer_ref_lang(ref_name)
                    rec["sim_regime"] = "same_lang" if rlang == lang else ("cross_lang" if rlang != "unknown" else "with_ref")

            rec["failure_tag"] = classify_failure(rc, True, err_rate, len_ratio, ac["max_gap_s"], loop_flag)
        else:
            rec["failure_tag"] = "crash_oom"

        scored.append(rec)
        if idx % 15 == 0 or idx == len(raw_samples):
            print(f"[score_audio] {idx}/{len(raw_samples)} scored", flush=True)

    # Group by model preserving encounter order
    models: List[str] = []
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for r in scored:
        m = r["model"]
        if m not in by_model:
            models.append(m)
            by_model[m] = []
        by_model[m].append(r)

    if args.baseline:
        if args.baseline not in by_model:
            raise SystemExit(
                f"Requested --baseline {args.baseline!r} not found in scored models: {models}"
            )
        baseline_model = args.baseline
    else:
        baseline_model = models[0] if models else ""
    base_map = {(str(r["case_id"]), int(r["seed"])): r for r in by_model.get(baseline_model, [])}

    # Full-suite summaries
    full_summaries = {
        m: summarize_group(by_model[m], base_map=None if m == baseline_model else base_map)
        for m in models
    }

    # Exact Matched-Subset summaries across ALL models (prevents apples-to-oranges prompt bias!)
    common_keys = set.intersection(*[{(str(r["case_id"]), int(r["seed"])) for r in by_model[m]} for m in models]) if models else set()
    matched_summaries = {}
    if common_keys:
        matched_base = {k: v for k, v in base_map.items() if k in common_keys}
        for m in models:
            sub = [r for r in by_model[m] if (str(r["case_id"]), int(r["seed"])) in common_keys]
            matched_summaries[m] = summarize_group(sub, base_map=None if m == baseline_model else matched_base)

    # Also compute exact 18-case GGUF-only matched subset if models differ in suite size
    max_n = max((len(by_model[m]) for m in models), default=0)
    full_set_models = [m for m in models if len(by_model[m]) == max_n]
    full_set_common = (
        set.intersection(*[{(str(r["case_id"]), int(r["seed"])) for r in by_model[m]} for m in full_set_models])
        if len(full_set_models) >= 2
        else set()
    )

    repo_root = Path(__file__).resolve().parents[2]
    payload = {
        "schema_version": "1.0",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "say_a_commit": _git_short_sha(repo_root),
        "input_sha256": hashlib.sha256(in_path.read_bytes()).hexdigest()[:16],
        "baseline_model": baseline_model,
        "scorer": {
            "asr": args.asr_model,
            "speaker": args.speaker_model,
            "utmos": None if args.no_utmos else "utmos22_strong",
            "dnsmos": None if args.no_dnsmos else "p835_sig_bak_ovr_onnx",
            "ja_normalizer": "stdlib_nfkc_kana",
            "en_normalizer": "whisper_english_wer" if norm._en else "regex_wer",
        },
        "reference_anchors": {
            "wavlm_imposter_floor": imposter_floor,
            "reference_audio_mos": ref_quality,
        },
        "models_order": models,
        "matched_common_count": len(common_keys),
        "matched_common_cases": sorted(f"{cid}#s{sd}" for cid, sd in common_keys),
        "full_set_models": full_set_models,
        "full_set_common_count": len(full_set_common),
        "summary_full": full_summaries,
        "summary_matched_all": matched_summaries,
        "samples": scored,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[score_audio] DONE -> {out_path} (models={models}, matched_all={len(common_keys)})", flush=True)


if __name__ == "__main__":
    main()
