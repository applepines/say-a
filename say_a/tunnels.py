# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""Optional public tunnel helpers (Cloudflare Quick Tunnel & Gradio share) for Say-A."""
from __future__ import annotations

import atexit
import logging
import os
import re
import shutil
import subprocess
import threading
from typing import Optional

log = logging.getLogger("say_a.tunnels")

_TRYCLOUDFLARE_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)


def start_gradio_share_tunnel(local_port: int) -> None:
    """Wait for local uvicorn /health, then open an opt-in Gradio HTTPS share tunnel (e.g. for Colab)."""
    import secrets
    import time
    import urllib.request

    for _ in range(80):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{local_port}/health", timeout=1.0) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    try:
        from gradio import networking

        share_url = networking.setup_tunnel(
            local_host="127.0.0.1",
            local_port=int(local_port),
            share_token=secrets.token_urlsafe(32),
            share_server_address=None,
            share_server_tls_certificate=None,
        )
        print(
            f"\n[Say-A] Public Gradio Share URL: {share_url}\n"
            "[Say-A] 보안 안내: 이 링크는 임시(72시간) 공개 URL입니다. 제3자에게 공유하지 마세요.\n",
            flush=True,
        )
    except Exception as exc:
        log.warning("Gradio share tunnel failed: %s", exc)


def stop_tunnel_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def start_cloudflare_quick_tunnel(
    local_port: int,
    cloudflared_bin: str = "cloudflared",
) -> Optional[subprocess.Popen]:
    """Start an optional Cloudflare Quick Tunnel (`*.trycloudflare.com`) to 127.0.0.1:<local_port>."""
    resolved = shutil.which(cloudflared_bin) if not os.path.isabs(cloudflared_bin) else cloudflared_bin
    if not resolved or not os.path.isfile(resolved):
        log.warning(
            "Cloudflare Quick Tunnel requested (--cloudflare-tunnel), but '%s' was not found on PATH. "
            "Install cloudflared (https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) "
            "or pass --cloudflared-bin <path>.",
            cloudflared_bin,
        )
        return None
    try:
        proc = subprocess.Popen(
            [resolved, "tunnel", "--url", f"http://127.0.0.1:{int(local_port)}", "--no-autoupdate"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        log.warning("Cloudflare Quick Tunnel failed to launch: %s", exc)
        return None

    atexit.register(stop_tunnel_proc, proc)

    def _watch_stderr() -> None:
        announced = False
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                if not announced:
                    m = _TRYCLOUDFLARE_URL_RE.search(line)
                    if m:
                        announced = True
                        print(
                            f"\n[Say-A] Public Cloudflare Quick Tunnel URL: {m.group(0)}\n"
                            "[Say-A] 보안 안내: 임시 공개 터널이 열렸습니다(Bearer API 키 인증 적용). "
                            "로컬 전용으로 쓰려면 --no-cloudflare-tunnel (기본값: 꺼짐)로 실행하세요.\n",
                            flush=True,
                        )
        except Exception:
            pass

    threading.Thread(target=_watch_stderr, name="say-a-cloudflared", daemon=True).start()
    return proc
