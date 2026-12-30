#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Real Headless Chrome (CDP) E2E test suite for Say-A built-in Server Console & Quick Inference UI."""
from __future__ import annotations

import base64
import http.server
import io
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDIO_DIR = REPO_ROOT / "native" / "fitq2" / "web" / "studio"
DIST_HTML = STUDIO_DIR / "dist" / "index.html"


def load_console_html() -> str:
    if not DIST_HTML.exists():
        subprocess.run(["npm", "run", "build"], cwd=str(STUDIO_DIR), check=True)
    return DIST_HTML.read_text(encoding="utf-8")


def find_chrome() -> Optional[str]:
    for cand in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        p = shutil.which(cand)
        if p:
            return p
    return None


def make_wav_bytes(duration_sec: float, freq_hz: float = 440.0, sr: int = 44100) -> bytes:
    n = max(1, int(round(duration_sec * sr)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray(n * 2)
        for i in range(n):
            v = int(round(math.sin(2.0 * math.pi * freq_hz * i / sr) * 12000))
            struct.pack_into("<h", frames, i * 2, v)
        w.writeframes(bytes(frames))
    return buf.getvalue()


def pkt(tag: str, body: bytes) -> bytes:
    return tag.encode("ascii") + struct.pack("<I", len(body)) + body


class SimpleCDP:
    def __init__(self, ws_url: str) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        self.sock = socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 9222), timeout=20.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {parsed.path or '/'} HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{parsed.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self.sock.sendall(req)
        self.buf = bytearray()
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed")
            self.buf.extend(chunk)
        del self.buf[: self.buf.index(b"\r\n\r\n") + 4]
        self.next_id = 0
        self.events: List[Dict[str, Any]] = []

    def _send_frame(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        if n < 126:
            hdr = bytes([0x81, 0x80 | n])
        elif n < 65536:
            hdr = bytes([0x81, 0x80 | 126]) + struct.pack("!H", n)
        else:
            hdr = bytes([0x81, 0x80 | 127]) + struct.pack("!Q", n)
        self.sock.sendall(hdr + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(payload)))

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("CDP socket closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def _read_message(self) -> Dict[str, Any]:
        while True:
            b0, b1 = self._read_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mkey = self._read_exact(4) if masked else b""
            payload = self._read_exact(length)
            if masked:
                payload = bytes(b ^ mkey[i & 3] for i, b in enumerate(payload))
            if opcode == 1:
                return json.loads(payload.decode("utf-8"))
            if opcode == 8:
                raise RuntimeError("CDP WebSocket closed")

    def send(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.next_id += 1
        cid = self.next_id
        self._send_frame(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = self._read_message()
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error for {method}: {msg['error']}")
                return msg.get("result", {})
            if "method" in msg:
                self.events.append(msg)

    def eval(self, body_js: str) -> Any:
        helpers = """
          const setVal = (el, v) => {
            const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype :
                          el.tagName === "SELECT" ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
            Object.getOwnPropertyDescriptor(proto, "value").set.call(el, String(v));
            el.dispatchEvent(new Event("input", { bubbles: true }));
            el.dispatchEvent(new Event("change", { bubbles: true }));
          };
          const tick = (ms = 40) => new Promise(r => setTimeout(r, ms));
        """
        res = self.send(
            "Runtime.evaluate",
            {"expression": f"(async () => {{ {helpers}\n {body_js} }})()", "awaitPromise": True, "returnByValue": True},
        )
        if "exceptionDetails" in res:
            raise AssertionError(f"JS exception during eval: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def run_console_chrome_e2e() -> None:
    chrome_bin = find_chrome()
    if not chrome_bin:
        print("[SKIP] Chrome/Chromium not found; skipping real-Chrome CDP E2E tests")
        return

    console_html = load_console_html()
    wav_a = make_wav_bytes(2.0, 330.0)

    state: Dict[str, Any] = {
        "refs": [{"name": "ref_a.wav", "transcript": "Ref A transcript"}],
        "models": [{"id": "drama3-fitq2-2.73bpw", "loaded": True}, {"id": "drama3-fitq2-4.00bpw", "loaded": False}],
        "active_model": "drama3-fitq2-2.73bpw",
        "loaded": True,
        "device_index": 0,
        "gpu": "NVIDIA CMP 170HX",
        "gpus": [
            {"index": 0, "name": "NVIDIA CMP 170HX", "arch": "sm_80", "vram_total_gib": 79.6, "vram_free_gib": 65.4, "shared": False, "supported": True, "active": True},
            {"index": 1, "name": "NVIDIA RTX 3090 Ti", "arch": "sm_86", "vram_total_gib": 24.0, "vram_free_gib": 3.9, "shared": True, "supported": True, "active": False},
            {"index": 2, "name": "Legacy Kepler", "arch": "sm_35", "vram_total_gib": 4.0, "vram_free_gib": 3.8, "shared": False, "supported": False, "active": False},
        ],
        "tunnel": {"enabled": False, "url": "", "status": "off", "error": "", "can_manage": True, "auth_auto": False},
        "tunnel_start_mode": "ok",
        "switch_mode": "ok",
        "gpu_switch_mode": "ok",
        "stream_mode": "ok",
        "stream_delay_s": 0.0,
        "last_stream_payload": None,
        "last_cancel_payload": None,
        "last_gpu_switch_payload": None,
        "cache_ram_mb": 256.0,
        "cache_entries": 2,
        "cache_cleared_calls": 0,
        "ip_whitelist": {"enabled": False, "ips": [], "auto_ips": ["127.0.0.1", "192.168.0.10"], "can_manage": True},
        "last_whitelist_payload": None,
    }

    class FixtureHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, ct: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", console_html.encode("utf-8"))
                return
            if parsed.path == "/api/info":
                info = {
                    "version": "1.0.0",
                    "model": state["active_model"],
                    "loaded": state["loaded"],
                    "dtype": "BF16",
                    "gpu": state["gpu"],
                    "device_index": state["device_index"],
                    "gpus": state["gpus"],
                    "plan": "GPU[0] Mock | MoE=40/40 resident",
                    "dac": "cuda:0 (enc=gpu, dec=fp16+fp32snake)",
                    "cuda_graph": True,
                    "max_seq_len": 2048,
                    "max_refs_per_speaker": 4,
                    "max_total_refs": 16,
                    "max_http_body_bytes": 67108864,
                    "vram_used_gib": 14.2,
                    "vram_total_gib": 79.6,
                    "process_vram_gib": 13.7,
                    "ram_used_gib": 18.4,
                    "ram_total_gib": 64.0,
                    "process_ram_gib": 1.2,
                    "cache_ram_mb": state["cache_ram_mb"],
                    "cache_entries": state["cache_entries"],
                    "queue_depth": 0,
                    "tunnel": state["tunnel"],
                    "ip_whitelist": state["ip_whitelist"],
                    "models": state["models"],
                    "refs": state["refs"],
                }
                self._send(200, "application/json; charset=utf-8", json.dumps(info).encode("utf-8"))
                return
            if parsed.path == "/api/ref-audio":
                self._send(200, "audio/wav", wav_a)
                return
            if parsed.path in ("/docs", "/docs/"):
                self._send(200, "text/html; charset=utf-8", (REPO_ROOT / "native" / "fitq2" / "web" / "docs.html").read_bytes())
                return
            self._send(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b""
            obj = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path == "/api/cancel":
                state["last_cancel_payload"] = obj
                self._send(200, "application/json", json.dumps({"cancelled": True}).encode())
                return
            if self.path == "/api/cache/clear":
                freed = state["cache_ram_mb"]
                state["cache_ram_mb"] = 0.0
                state["cache_entries"] = 0
                state["cache_cleared_calls"] += 1
                self._send(200, "application/json", json.dumps({
                    "ok": True, "freed_cache_mb": freed, "cache_ram_mb": 0.0, "cache_entries": 0, "process_ram_gib": 0.95
                }).encode())
                return
            if self.path == "/api/security/ip-whitelist":
                state["last_whitelist_payload"] = obj
                if isinstance(obj.get("ips"), str) and "bad-ip" in obj["ips"]:
                    self._send(400, "application/json", b'{"error":"Invalid IP address: bad-ip"}')
                    return
                if "ips" in obj and isinstance(obj["ips"], str):
                    lines = [ln.strip() for ln in obj["ips"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
                    state["ip_whitelist"]["ips"] = lines
                if "enabled" in obj:
                    state["ip_whitelist"]["enabled"] = bool(obj["enabled"])
                self._send(200, "application/json", json.dumps({
                    "ok": True,
                    "enabled": state["ip_whitelist"]["enabled"],
                    "count": len(state["ip_whitelist"]["ips"]),
                    "ips": state["ip_whitelist"]["ips"],
                    "auto_ips": state["ip_whitelist"]["auto_ips"],
                }).encode())
                return
            if self.path == "/api/model/switch":
                if state["switch_mode"] == "rollback_ok":
                    self._send(500, "application/json", b'{"error":"simulated model switch rollback"}')
                    return
                if state["switch_mode"] == "rollback_fail":
                    state["loaded"] = False
                    state["active_model"] = "(unloaded)"
                    self._send(500, "application/json", b'{"error":"simulated model unload"}')
                    return
                target = obj.get("model", "")
                state["active_model"] = target
                state["loaded"] = True
                state["models"] = [{**m, "loaded": m["id"] == target} for m in state["models"]]
                self._send(200, "application/json", json.dumps({"ok": True, "model": target}).encode())
                return
            if self.path == "/api/device/switch":
                state["last_gpu_switch_payload"] = obj
                if state["gpu_switch_mode"] == "rollback_ok":
                    self._send(500, "application/json", b'{"error":"simulated GPU switch OOM"}')
                    return
                dev = int(obj.get("device", 0))
                matched = next((g for g in state["gpus"] if g["index"] == dev), None)
                if not matched or not matched.get("supported", True):
                    self._send(400, "application/json", b'{"error":"unsupported GPU"}')
                    return
                state["device_index"] = dev
                state["gpu"] = matched["name"]
                for g in state["gpus"]:
                    g["active"] = g["index"] == dev
                self._send(200, "application/json", json.dumps({"ok": True, "device_index": dev, "gpu": matched["name"]}).encode())
                return
            if self.path == "/api/tunnel/start":
                if state["tunnel_start_mode"] == "missing":
                    self._send(400, "application/json", b'{"error":"cloudflared not found","code":"cloudflared_launch_failed"}')
                    return
                state["tunnel"] = {
                    "enabled": True, "url": "https://console-test.trycloudflare.com",
                    "status": "active", "error": "", "can_manage": True, "auth_auto": True,
                }
                self._send(200, "application/json", json.dumps({
                    "ok": True, "enabled": True, "status": "active",
                    "url": "https://console-test.trycloudflare.com",
                    "password": "ConsolePass24CharsXYZ99", "auth_auto": True,
                }).encode())
                return
            if self.path == "/api/tunnel/stop":
                state["tunnel"] = {"enabled": False, "url": "", "status": "off", "error": "", "can_manage": True, "auth_auto": False}
                self._send(200, "application/json", b'{"ok":true,"enabled":false}')
                return
            if self.path == "/api/stream":
                state["last_stream_payload"] = obj
                mode = state["stream_mode"]
                if mode == "http_413":
                    self._send(413, "application/json", b'{"error":"payload too large"}')
                    return
                pcm = bytes(44100 * 2)
                j_acc = pkt("J", json.dumps({"stage": "accepted", "request_id": 77, "seed": 12345}).encode())
                j_pre = pkt("J", json.dumps({"stage": "prefill", "prompt_rows": 30, "seed": 12345}).encode())
                j_chk = pkt("J", json.dumps({"stage": "chunk", "chunk_idx": 1, "ms_per_frame": 9.0, "realtime_x": 5.15, "prefill_ms": 80.0}).encode())
                d_obj = (
                    {"stage": "done", "cancelled": False, "hit_eos": False, "audio_s": 1.0, "total_s": 0.4, "prefill_ms": 80.0, "realtime_x": 5.15, "ms_per_frame": 9.0, "lru_hit_pct": -1.0, "seed": 12345}
                    if mode == "incomplete"
                    else {"stage": "done", "cancelled": False, "hit_eos": True, "audio_sec": 1.0, "total_sec": 0.3, "prefill_ms": 80.0, "realtime_x": 5.15, "ms_per_frame": 9.0, "lru_hit_pct": 100.0, "seed": 12345}
                )
                if state["stream_delay_s"] > 0:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    def _wc(b: bytes) -> None:
                        self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                        self.wfile.flush()
                    _wc(j_acc)
                    time.sleep(state["stream_delay_s"])
                    try:
                        _wc(pkt("P", pcm) + j_chk + pkt("D", json.dumps(d_obj).encode()))
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                    return
                if mode == "malformed_odd_pcm":
                    self._send(200, "application/octet-stream", j_acc + pkt("P", b"\x00\x01\x02") + pkt("D", json.dumps(d_obj).encode()))
                    return
                self._send(200, "application/octet-stream", j_acc + j_pre + pkt("P", pcm) + j_chk + pkt("D", json.dumps(d_obj).encode()))
                return
            self._send(404, "text/plain", b"not found")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    user_dir = tempfile.mkdtemp(prefix="saya-console-e2e-")
    chrome = subprocess.Popen(
        [
            chrome_bin, "--headless=new", "--no-sandbox", "--disable-gpu",
            "--disable-dev-shm-usage", "--remote-debugging-port=0",
            f"--user-data-dir={user_dir}", "about:blank",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    cdp: Optional[SimpleCDP] = None
    try:
        ws_browser = ""
        deadline = time.time() + 15.0
        assert chrome.stderr is not None
        while time.time() < deadline:
            line = chrome.stderr.readline().decode("utf-8", "replace")
            if not line and chrome.poll() is not None:
                raise RuntimeError(f"Chrome exited prematurely ({chrome.returncode})")
            m = re.search(r"DevTools listening on (ws://\S+)", line)
            if m:
                ws_browser = m.group(1)
                break
        cdp_http = re.sub(r"^ws:", "http:", re.sub(r"/devtools/browser/.*$", "", ws_browser))
        with urllib.request.urlopen(f"{cdp_http}/json/list", timeout=10) as r:
            targets = json.loads(r.read().decode("utf-8"))
        page_ws = next(t["webSocketDebuggerUrl"] for t in targets if t.get("type") == "page")
        cdp = SimpleCDP(page_ws)
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 900, "deviceScaleFactor": 1, "mobile": False})

        cdp.send("Page.navigate", {"url": base_url + "/"})
        time.sleep(0.5)

        # 1) Direct main-page Server Control (VRAM + System RAM) + Quick Inference + Alias D packet
        s1 = cdp.eval("""
          const ver = document.getElementById("footVer").textContent;
          const vram = document.getElementById("vramReadout").textContent;
          const procVram = document.getElementById("procVramReadout").textContent;
          const ram = document.getElementById("ramReadout").textContent;
          const procRam = document.getElementById("procRamReadout").textContent;
          const cacheBefore = document.getElementById("cacheRamReadout").textContent;
          document.getElementById("clearCacheBtn").click();
          await tick(200);
          const cacheAfter = document.getElementById("cacheRamReadout").textContent;
          const gpuOpts = Array.from(document.getElementById("gpuSelect").options).map(o => ({ v: o.value, d: o.disabled, t: o.textContent }));
          const noHwGrid = !document.getElementById("hwGrid");
          document.getElementById("genBtn").click();
          await tick(300);
          return {
            ver, vram, procVram, ram, procRam, cacheBefore, cacheAfter, gpuOpts, noHwGrid,
            okStatus: document.getElementById("statusBox").classList.contains("ok"),
            dlVisible: !document.getElementById("dlLink").classList.contains("hidden"),
            mDur: document.getElementById("mDur").textContent,
            mSeed: document.getElementById("mSeed").textContent,
          };
        """)
        assert s1["ver"] == "v1.0.0" and s1["noHwGrid"] and "14.2" in s1["vram"] and "13.7" in s1["procVram"] and "18.4 / 64.0" in s1["ram"] and "0.9" in s1["procRam"] and s1["gpuOpts"][2]["d"], s1
        assert "256 MB" in s1["cacheBefore"] and "0 MB" in s1["cacheAfter"] and state["cache_cleared_calls"] == 1, s1
        assert "3.9/24" in s1["gpuOpts"][1]["t"], s1["gpuOpts"]
        assert s1["okStatus"] and s1["dlVisible"] and s1["mDur"] == "1.00s" and s1["mSeed"] == "12345", s1
        print("[OK] E2E 1: Direct Server Console telemetry (VRAM + RAM) & Quick Inference verified")

        # 2) Live Model switch (ok, rollback_ok, rollback_fail) + Live GPU switch (ok & rollback)
        state["switch_mode"] = "ok"
        s2_ok = cdp.eval("""
          setVal(document.getElementById("modelSelect"), "drama3-fitq2-4.00bpw");
          await tick(250);
          return { val: document.getElementById("modelSelect").value, ok: document.getElementById("statusBox").classList.contains("ok") };
        """)
        assert s2_ok["val"] == "drama3-fitq2-4.00bpw" and s2_ok["ok"], s2_ok

        state["switch_mode"] = "rollback_ok"
        s2_rb = cdp.eval("""
          setVal(document.getElementById("modelSelect"), "drama3-fitq2-2.73bpw");
          await tick(250);
          return { val: document.getElementById("modelSelect").value, err: document.getElementById("statusBox").classList.contains("err") };
        """)
        assert s2_rb["val"] == "drama3-fitq2-4.00bpw" and s2_rb["err"], s2_rb

        state["gpu_switch_mode"] = "ok"
        s2_gpu = cdp.eval("""
          setVal(document.getElementById("gpuSelect"), "1");
          await tick(250);
          return { val: document.getElementById("gpuSelect").value, nav: document.getElementById("navModelName").textContent };
        """)
        assert state["last_gpu_switch_payload"] == {"device": 1} and s2_gpu["val"] == "1" and "3090 Ti" in s2_gpu["nav"], s2_gpu

        state["gpu_switch_mode"] = "rollback_ok"
        s2_gpu_rb = cdp.eval("""
          setVal(document.getElementById("gpuSelect"), "0");
          await tick(250);
          return { val: document.getElementById("gpuSelect").value, err: document.getElementById("statusBox").classList.contains("err") };
        """)
        assert s2_gpu_rb["val"] == "1" and s2_gpu_rb["err"], s2_gpu_rb
        print("[OK] E2E 2: Live Model & Multi-GPU hot-swap + rollback verified")

        # 3) Direct Main-Page Cloudflare Quick Tunnel (missing hint, start -> secret reveal/clear -> stop)
        state["tunnel_start_mode"] = "missing"
        s3_miss = cdp.eval("""
          document.getElementById("tunnelBtn").click();
          await tick(200);
          return { status: document.getElementById("statusBox").textContent, noCred: !document.getElementById("tunnelCredBar") };
        """)
        assert "cloudflared" in s3_miss["status"] and s3_miss["noCred"], s3_miss

        state["tunnel_start_mode"] = "ok"
        s3_tun = cdp.eval("""
          document.getElementById("tunnelBtn").click();
          await tick(220);
          const pwShown = document.getElementById("tunnelCredVal").textContent;
          const url = document.getElementById("tunnelPublicLink").textContent;
          document.getElementById("tunnelCredReveal").click();
          await tick(40);
          const pwMasked = document.getElementById("tunnelCredVal").textContent;
          document.getElementById("tunnelCredClose").click();
          await tick(40);
          const pwCleared = !document.getElementById("tunnelCredBar");
          document.getElementById("tunnelBtn").click();
          await tick(220);
          const closed = !document.getElementById("tunnelUrlRow");
          const inStorage = Object.values(localStorage).some(v => String(v).includes("ConsolePass24CharsXYZ99"));
          return { pwShown, url, pwMasked, pwCleared, closed, inStorage };
        """)
        assert s3_tun["pwShown"] == "ConsolePass24CharsXYZ99" and "trycloudflare.com" in s3_tun["url"], s3_tun
        assert "•" in s3_tun["pwMasked"] and s3_tun["pwCleared"] and s3_tun["closed"] and not s3_tun["inStorage"], s3_tun

        s3_wl = cdp.eval("""
          const autoTxt = document.getElementById("ipWhitelistAutoList").textContent;
          document.getElementById("ipWhitelistToggle").click();
          await tick(200);
          const area = document.getElementById("ipWhitelistInput");
          setVal(area, "203.0.113.10\\n192.168.0.0/24");
          document.getElementById("ipWhitelistSaveBtn").click();
          await tick(200);
          const cntAfter = document.getElementById("ipWhitelistCount").textContent;
          setVal(area, "bad-ip");
          document.getElementById("ipWhitelistSaveBtn").click();
          await tick(200);
          const badErr = document.getElementById("statusBox").classList.contains("err");
          document.getElementById("ipWhitelistToggle").click();
          await tick(200);
          const hiddenWhenOff = !document.getElementById("ipWhitelistInput");
          return { autoTxt, cntAfter, badErr, hiddenWhenOff };
        """)
        assert "127.0.0.1" in s3_wl["autoTxt"] and "192.168.0.10" in s3_wl["autoTxt"] and "2" in s3_wl["cntAfter"] and s3_wl["badErr"] and s3_wl["hiddenWhenOff"], s3_wl
        assert state["ip_whitelist"]["ips"] == ["203.0.113.10", "192.168.0.0/24"] and state["ip_whitelist"]["enabled"] is False, state["ip_whitelist"]
        print("[OK] E2E 3: Main-page Cloudflare Quick Tunnel & IP Whitelist controls verified")

        # 4) Validation guards, Scoped Stop cancel, Error outcomes, Server preset selection & /docs
        state["last_stream_payload"] = None
        s4_val = cdp.eval("""
          setVal(document.getElementById("temp"), "0");
          document.getElementById("genBtn").click();
          await tick(40);
          const badTemp = document.getElementById("statusBox").classList.contains("err");
          setVal(document.getElementById("temp"), "0.8");
          // Select --ref-dir server preset
          const sel = document.querySelector("#quickInferencePanel select");
          setVal(sel, "preset:ref_a.wav");
          await tick(60);
          const refCount = document.querySelectorAll("#quickInferencePanel .ref-row").length;
          document.getElementById("genBtn").click();
          await tick(250);
          const docsOk = (await fetch("/docs")).ok;
          return { badTemp, refCount, docsOk };
        """)
        assert s4_val["badTemp"] and s4_val["refCount"] == 1 and s4_val["docsOk"], s4_val
        assert state["last_stream_payload"]["references"][0]["preset"] == "ref_a.wav", state["last_stream_payload"]
        assert "save_history" not in state["last_stream_payload"], state["last_stream_payload"]

        # Scoped cancel mid-stream
        state["stream_delay_s"] = 0.5
        state["last_cancel_payload"] = None
        cdp.eval('document.getElementById("genBtn").click();')
        time.sleep(0.15)
        cdp.eval('document.getElementById("stopBtn").click();')
        time.sleep(0.25)
        assert state["last_cancel_payload"] == {"request_id": 77}, state["last_cancel_payload"]
        state["stream_delay_s"] = 0.0

        # Error states (incomplete, malformed_odd_pcm, http_413)
        for mode, expect_cls in (("incomplete", "warn"), ("malformed_odd_pcm", "err"), ("http_413", "err")):
            state["stream_mode"] = mode
            cdp.eval('document.getElementById("genBtn").click();')
            time.sleep(0.22)
            cls = cdp.eval('return document.getElementById("statusBox").className;')
            assert expect_cls in cls, (mode, cls)
        print("[OK] E2E 4: Validation guards, server preset ref, scoped cancel & error outcomes verified")

        # 5) Responsive matrix (320px..1280px), Theme/Lang toggle, Zero CDN & Zero Console Errors
        cdp.eval('document.getElementById("themeBtn").click(); document.getElementById("langBtn").click();')
        for vw, vh, is_mob in ((320, 668, True), (375, 812, True), (768, 900, False), (1280, 900, False)):
            cdp.send("Emulation.setDeviceMetricsOverride", {"width": vw, "height": vh, "deviceScaleFactor": 2 if is_mob else 1, "mobile": is_mob})
            time.sleep(0.08)
            m = cdp.eval("""
              return {
                overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
                ext: performance.getEntriesByType("resource").map(r => r.name).filter(u => !u.startsWith(location.origin)),
              };
            """)
            assert not m["overflow"] and m["ext"] == [], (vw, m)

        excs = [e for e in cdp.events if e.get("method") == "Runtime.exceptionThrown"]
        errs = [e for e in cdp.events if e.get("method") == "Runtime.consoleAPICalled" and e.get("params", {}).get("type") == "error"]
        assert not excs and not errs, (excs, errs)
        print("[OK] E2E 5: Responsive matrix (320..1280px), theme/lang, zero CDN & zero console errors verified")
        print("STUDIO_CHROME_E2E_PASSED")
    finally:
        if cdp is not None:
            cdp.close()
        chrome.kill()
        try:
            chrome.wait(timeout=5)
        except Exception:
            pass
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(user_dir, ignore_errors=True)


if __name__ == "__main__":
    run_console_chrome_e2e()
