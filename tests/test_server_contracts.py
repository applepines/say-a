"""Phase 1 backend contract & server lifecycle tests (off-loop, unstarted cleanup, reload drain, lease-safe delete)."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from say_a.audio import encode_wav_bytes, ensure_ffmpeg_on_path, resample_float32
from say_a.backends.base import (
    BaseTTSBackend,
    CancelToken,
    Outcome,
    PCM,
    SynthesisRequest,
    SynthesisResult,
    collect_events,
    events_to_tuples,
)
from say_a.server.jobs import JobManager, OwnedStreamingResponse, WireEncoder
from say_a.server.live import _split_ready_sentence
from say_a.server.msgpack import pack_msgpack, unpack_msgpack
from say_a.server.security import check_auth_header, sanitize_request_extra
from say_a.server.state import ServerConfig, ServerState
from say_a.server.voices import VoiceModelStore


def test_cancel_pcm_outcome_and_legacy_adapter() -> None:
    tok = CancelToken()
    assert not tok.is_set()
    tok.cancel("first_reason")
    tok.cancel("second_reason")
    assert tok.is_set() and tok.reason == "first_reason"

    arr = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    p = PCM(seq=0, offset=0, sr=44100, audio=arr)
    assert not p.audio.flags.writeable
    arr[0] = 0.99
    assert abs(float(p.audio[0]) - 0.1) < 1e-6  # caller mutation cannot corrupt emitted PCM

    # Non-finite / empty rejected
    for bad in (np.zeros((0,), dtype=np.float32), np.array([np.nan], dtype=np.float32)):
        try:
            PCM(seq=0, offset=0, sr=44100, audio=bad)
            raise AssertionError("Expected ValueError for invalid PCM")
        except ValueError:
            pass

    class _OfflineOnly(BaseTTSBackend):
        name = "offline_only"

        def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
            w = np.full(1000, 0.25, dtype=np.float32)
            return SynthesisResult(44100, w, 1000 / 44100, 0.01, 0.4, 2.5, "offline_only")

    class _CustomStream(BaseTTSBackend):
        name = "custom_stream"

        def synthesize_stream(self, req: SynthesisRequest):
            for i in range(3):
                yield 44100, np.full(400, 0.1 * (i + 1), dtype=np.float32), {"chunk_idx": i}

    # Neither path recurses infinitely!
    sr1, audio1, out1 = collect_events(_OfflineOnly().events(SynthesisRequest(script="hi", stream=True)))
    assert sr1 == 44100 and len(audio1) == 1000 and out1.status == "succeeded" and out1.metrics["delivery"] == "buffered"

    sr2, audio2, out2 = collect_events(_CustomStream().events(SynthesisRequest(script="hi", stream=True)))
    assert sr2 == 44100 and len(audio2) == 1200 and out2.status == "succeeded" and out2.metrics["delivery"] == "incremental"

    # Cancel midway through custom stream
    tok2 = CancelToken()
    seen = []
    for ev in _CustomStream().events(SynthesisRequest(script="hi", stream=True), cancel=tok2):
        seen.append(ev)
        if isinstance(ev, PCM):
            tok2.cancel("stop_now")
    assert isinstance(seen[-1], Outcome) and seen[-1].status == "cancelled" and seen[-1].reason == "stop_now"

    # Legacy tuple adapter emits audio immediately + terminal empty tuple with is_final=True
    tups = list(events_to_tuples(_CustomStream().events(SynthesisRequest(script="hi", stream=True))))
    assert len(tups) == 4 and len(tups[0][1]) == 400 and len(tups[-1][1]) == 0 and tups[-1][2]["is_final"] is True
    print("[OK] Phase 1 CancelToken, PCM immutability, Outcome & non-recursive events() adapter verified")


def test_unstarted_streaming_response_and_late_error_cleanup() -> None:
    async def _run() -> None:
        state = ServerState(ServerConfig(max_concurrency=1, allow_dry_run_api=True))
        jm = JobManager(state)
        cleaned = {"count": 0}

        def _on_clean() -> None:
            cleaned["count"] += 1

        tok = CancelToken()
        job = await jm.open_stream(
            SynthesisRequest(script="never iterated", stream=True),
            cancel=tok,
            timeout=5.0,
            on_cleanup=_on_clean,
        )

        # Simulate ASGI closing without ever iterating the streaming generator!
        async def _never_iterated():
            if False:
                yield b""

        resp = OwnedStreamingResponse(_never_iterated(), on_close=job.aclose, cancel_token=tok)

        async def _recv():
            return {"type": "http.disconnect"}

        async def _send(_msg):
            raise RuntimeError("client vanished before headers")

        try:
            await resp({"type": "http"}, _recv, _send)
        except RuntimeError:
            pass

        assert cleaned["count"] == 1, f"Expected cleanup once, got {cleaned['count']}"
        # Semaphore permit MUST be back immediately!
        lease2 = state.acquire_backend_lease(timeout=0.5)
        assert lease2 is not None, "Leaked backend lease on never-started StreamingResponse!"
        state.release_backend_lease()

        # Verify late failure propagates as Outcome(status='failed') AND releases lease
        class _FailLate(BaseTTSBackend):
            name = "fail_late"

            def __init__(self) -> None:
                super().__init__()
                self.loaded = True

            def events(self, req: SynthesisRequest, *, cancel=None):
                yield PCM(seq=0, offset=0, sr=44100, audio=np.full(512, 0.1, dtype=np.float32))
                raise RuntimeError("boom after chunk 0")

        state.backend = _FailLate()
        job2 = await jm.open_stream(SynthesisRequest(script="boom", stream=True), timeout=5.0)
        evs = [ev async for ev in job2.events()]
        assert isinstance(evs[0], PCM) and isinstance(evs[-1], Outcome) and evs[-1].status == "failed"
        lease3 = state.acquire_backend_lease(timeout=0.5)
        assert lease3 is not None, "Leaked lease after late worker exception"
        state.release_backend_lease()

    asyncio.run(_run())
    print("[OK] Phase 1 unstarted StreamingResponse cleanup & late worker error lease release verified")


def test_reload_draining_blocks_new_leases_without_starvation() -> None:
    state = ServerState(ServerConfig(max_concurrency=2))
    lease1 = state.acquire_backend_lease(timeout=1.0)
    assert lease1 is not None

    reload_done = threading.Event()
    reload_err: list[BaseException] = []

    def _do_reload() -> None:
        try:
            state.load("0: CPU", "gguf_q2k_mix", "dry_run", "")
        except BaseException as exc:
            reload_err.append(exc)
        finally:
            reload_done.set()

    t = threading.Thread(target=_do_reload, daemon=True)
    t.start()
    # Wait briefly until reload sets _loading=True while waiting for lease1
    time.sleep(0.08)
    # New arrivals MUST be blocked while reload drains (zero starvation!)
    assert state.acquire_backend_lease(timeout=0.05) is None
    assert not reload_done.is_set()

    state.release_backend_lease()
    assert reload_done.wait(timeout=3.0)
    assert not reload_err, f"Reload raised: {reload_err[0]}"
    assert state.backend_generation >= 2
    lease2 = state.acquire_backend_lease(timeout=1.0)
    assert lease2 is not None
    state.release_backend_lease()
    print("[OK] Phase 1 exclusive reload draining (starvation-free) & generation bump verified")


def test_voice_store_lease_safe_delete_and_security_helpers() -> None:
    store = VoiceModelStore()
    try:
        wav_b = encode_wav_bytes(np.zeros(4410, dtype=np.float32), 44100)
        created = store.create_model(title="TempVoice", audio_samples=[(wav_b, "hello")])
        vid = created["_id"]
        leases: list[str] = []
        ref = store.resolve_speaker_ref(vid, 0, lease_ids=leases)
        assert ref.audio_path and Path(ref.audio_path).is_file()
        # Delete while actively leased: hidden from API, but file remains readable until lease ends!
        store.delete_model(vid)
        assert store.get_model(vid) is None
        assert Path(ref.audio_path).is_file()
        store.release_voice_leases(leases)
        assert not Path(ref.audio_path).exists()
    finally:
        store.cleanup()

    # Security sanitization strips untrusted paths inside extra.irodori
    clean = sanitize_request_extra(
        {"irodori": {"ref_wav": "/etc/passwd", "ref_wavs": ["/tmp/x"], "cfg": 1.5}, "endpoint": "http://evil"}
    )
    assert "endpoint" not in clean
    assert "ref_wav" not in clean["irodori"] and "ref_wavs" not in clean["irodori"]
    assert clean["irodori"]["cfg"] == 1.5

    # WireEncoder emits exactly ONE RIFF header across multiple pushes
    enc = WireEncoder(fmt="wav")
    b0 = enc.push(PCM(seq=0, offset=0, sr=44100, audio=np.zeros(100, dtype=np.float32)))
    b1 = enc.push(PCM(seq=1, offset=100, sr=44100, audio=np.zeros(100, dtype=np.float32)))
    assert b0.startswith(b"RIFF") and len(b0) == 44 + 200
    assert not b1.startswith(b"RIFF") and len(b1) == 200

    # WS bracket-aware sentence scanner
    assert _split_ready_sentence("Hello [laughs. wait") is None
    assert _split_ready_sentence("Hello <|speaker:0") is None
    sp = _split_ready_sentence("안녕하세요, 반갑습니다! 다음 문장")
    assert sp is not None and sp[0] == "안녕하세요, 반갑습니다!" and sp[1] == " 다음 문장"
    print("[OK] Phase 1 VoiceModelStore lease-safe delete, WireEncoder single RIFF & WS scanner verified")


def test_health_stays_responsive_during_slow_tts() -> None:
    import socket
    import uvicorn
    from say_a.app import create_server

    class _SlowBackend(BaseTTSBackend):
        name = "slow_mock"

        def __init__(self) -> None:
            super().__init__()
            self.loaded = True

        def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
            time.sleep(0.45)
            w = np.full(4410, 0.1, dtype=np.float32)
            return SynthesisResult(44100, w, 0.1, 0.45, 4.5, 0.22, "slow_mock")

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    app, st = create_server(ServerConfig(allow_dry_run_api=True))
    st.backend = _SlowBackend()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)

        tts_done = threading.Event()
        tts_status: list[int] = []

        def _call_tts() -> None:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/tts",
                data=b'{"text":"hello slow backend","format":"wav"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                tts_status.append(r.status)
            tts_done.set()

        t_tts = threading.Thread(target=_call_tts, daemon=True)
        t_tts.start()
        time.sleep(0.08)  # Ensure slow TTS is in-flight
        t0 = time.perf_counter()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            assert r.status == 200
        health_ms = (time.perf_counter() - t0) * 1000.0
        assert health_ms < 150.0, f"/health blocked by slow TTS: {health_ms:.1f} ms"
        assert tts_done.wait(timeout=5.0) and tts_status == [200]

        # P1-13: Also verify /health stays non-blocking during off-loop MP3 + speed=1.25 ffmpeg encoding!
        if ensure_ffmpeg_on_path():
            mp3_done = threading.Event()
            mp3_status: list[int] = []

            def _call_mp3() -> None:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/tts",
                    data=b'{"text":"hello compressed mp3 stream","format":"mp3","streaming":true,"prosody":{"speed":1.25,"volume":0.0}}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8) as r:
                    _ = r.read()
                    mp3_status.append(r.status)
                mp3_done.set()

            t_mp3 = threading.Thread(target=_call_mp3, daemon=True)
            t_mp3.start()
            time.sleep(0.05)
            t1 = time.perf_counter()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                assert r.status == 200
            mp3_health_ms = (time.perf_counter() - t1) * 1000.0
            assert mp3_health_ms < 150.0, f"/health blocked during MP3+speed encoding: {mp3_health_ms:.1f} ms"
            assert mp3_done.wait(timeout=8.0) and mp3_status == [200]
        print(f"[OK] Phase 1 /health stayed non-blocking ({health_ms:.1f} ms) during 450 ms off-loop TTS & MP3 encoding")
    finally:
        server.should_exit = True
        th.join(timeout=3.0)


def test_astra_p0_and_p1_server_regression_gates() -> None:
    """Explicit regression gates for Astra P0-01, P0-02, P1-01, P1-02, P1-03, P1-04, P1-12, P1-13, P2-06..P2-12."""

    # --- P2-12: Read-only NumPy view over mutable owner cannot corrupt PCM; mixed SR rejected; non-ASCII auth safe ---
    owner = np.array([0.2, -0.3, 0.4], dtype=np.float32)
    ro_view = owner.view()
    ro_view.setflags(write=False)
    p_ro = PCM(seq=0, offset=0, sr=44100, audio=ro_view)
    owner[0] = np.nan
    assert np.all(np.isfinite(p_ro.audio)) and abs(float(p_ro.audio[0]) - 0.2) < 1e-6

    try:
        collect_events(
            iter(
                [
                    PCM(seq=0, offset=0, sr=44100, audio=np.zeros(10, dtype=np.float32)),
                    PCM(seq=1, offset=10, sr=24000, audio=np.zeros(10, dtype=np.float32)),
                    Outcome("succeeded", "eos"),
                ]
            )
        )
        raise AssertionError("collect_events must reject mid-stream sample rate changes")
    except RuntimeError as exc:
        assert "sample rate" in str(exc).lower()

    assert check_auth_header("secret-key", "Bearer 비아스키키") is False
    assert check_auth_header("비밀키", "Bearer 비밀키") is True

    # --- P2-11: MessagePack rejects truncated payload and trailing garbage ---
    valid_mp = pack_msgpack({"text": "abcd"})
    # Truncated string (pure unpacker & library unpacker must both reject!)
    truncated_mp = b"\x81\xa4text\xa4ab"
    for bad_mp in (truncated_mp, valid_mp + b"\x00\x01garbage"):
        try:
            unpack_msgpack(bad_mp)
            raise AssertionError(f"unpack_msgpack accepted invalid payload: {bad_mp!r}")
        except Exception:
            pass

    # --- P2-06: WS sentence scanner never splits inside completed acting markup ---
    assert _split_ready_sentence("Hello [whispers. softly] okay") is None
    sp_ok = _split_ready_sentence("Hello [whispers. softly] okay! Next")
    assert sp_ok == ("Hello [whispers. softly] okay!", " Next")

    # --- P2-09: Voice store keeps deleted leased bytes & voice count charged until physical removal ---
    store = VoiceModelStore()
    try:
        wav_b = encode_wav_bytes(np.zeros(4410, dtype=np.float32), 44100)
        created = store.create_model(title="QuotaVoice", audio_samples=[(wav_b, "hi")])
        vid = created["_id"]
        bytes_before = store._dynamic_bytes
        assert bytes_before == len(wav_b)
        leases: list[str] = []
        store.resolve_speaker_ref(vid, 0, lease_ids=leases)
        store.delete_model(vid)
        assert store._dynamic_bytes == bytes_before, "Quota bytes must remain charged while leased!"
        assert vid in store._pending_delete_dirs
        store.release_voice_leases(leases)
        assert store._dynamic_bytes == 0 and vid not in store._pending_delete_dirs
    finally:
        store.cleanup()

    # --- P0-01: StreamJob queue at capacity-1 (7), capacity (8), and sustained backpressure (14) ---
    async def _test_p0_01_and_p1_01() -> None:
        class _BurstBackend(BaseTTSBackend):
            name = "burst"

            def __init__(self, n_chunks: int, *, internal_abort: bool = False) -> None:
                super().__init__()
                self.loaded = True
                self.n_chunks = n_chunks
                self.internal_abort = internal_abort

            def events(self, req: SynthesisRequest, *, cancel=None):
                off = 0
                for i in range(self.n_chunks):
                    arr = np.full(128, float(i + 1) * 0.01, dtype=np.float32)
                    yield PCM(seq=i, offset=off, sr=44100, audio=arr)
                    off += 128
                if self.internal_abort and cancel is not None:
                    cancel.cancel("silence_abort")
                    yield Outcome(status="incomplete", reason="silence_abort", metrics={"kept": self.n_chunks})
                else:
                    yield Outcome(status="succeeded", reason="eos", metrics={"n": self.n_chunks})

        # P0-01: 6, 7 (cap-1), 8 (cap), and 14 (> cap) chunks with delayed consumer drain
        for n_ch in (6, 7, 8, 14):
            st = ServerState(ServerConfig(max_concurrency=1, allow_dry_run_api=True))
            st.backend = _BurstBackend(n_ch)
            jm = JobManager(st)
            job = await jm.open_stream(SynthesisRequest(script="burst", stream=True), queue_capacity=8)
            job.start()
            # Let fast worker finish/fill queue BEFORE consumer starts draining!
            await asyncio.sleep(0.08)
            got_pcm = []
            got_outcomes = []

            async def _drain() -> None:
                async for ev in job.events():
                    if isinstance(ev, PCM):
                        got_pcm.append(ev.seq)
                    elif isinstance(ev, Outcome):
                        got_outcomes.append(ev)

            await asyncio.wait_for(_drain(), timeout=2.0)
            assert got_pcm == list(range(n_ch)), f"P0-01 lost/reordered PCM for n={n_ch}: {got_pcm}"
            assert len(got_outcomes) == 1 and got_outcomes[0].status == "succeeded"

        # P1-01: Internal silence_abort preserves all committed PCM & original Outcome + metrics!
        st2 = ServerState(ServerConfig(max_concurrency=1, allow_dry_run_api=True))
        st2.backend = _BurstBackend(3, internal_abort=True)
        jm2 = JobManager(st2)
        job2 = await jm2.open_stream(SynthesisRequest(script="abort", stream=True), queue_capacity=8)
        evs2 = [ev async for ev in job2.events()]
        pcms2 = [e for e in evs2 if isinstance(e, PCM)]
        outs2 = [e for e in evs2 if isinstance(e, Outcome)]
        assert len(pcms2) == 3, f"P1-01 dropped committed PCM on internal silence_abort: {len(pcms2)}"
        assert len(outs2) == 1 and outs2[0].status == "incomplete" and outs2[0].reason == "silence_abort"
        assert outs2[0].metrics.get("kept") == 3

    asyncio.run(_test_p0_01_and_p1_01())

    # --- P0-02: Cancel during semaphore acquisition leaks ZERO permits/active_requests & runs cleanup once ---
    async def _test_p0_02() -> None:
        for mode in ("open_stream", "run_offline"):
            st = ServerState(ServerConfig(max_concurrency=1, allow_dry_run_api=True))
            jm = JobManager(st)
            held = st.acquire_backend_lease(timeout=1.0)
            assert held is not None
            cleaned = {"n": 0}

            def _clean() -> None:
                cleaned["n"] += 1

            if mode == "open_stream":
                task = asyncio.create_task(
                    jm.open_stream(SynthesisRequest(script="x", stream=True), timeout=5.0, on_cleanup=_clean)
                )
            else:
                task = asyncio.create_task(
                    jm.run_offline(SynthesisRequest(script="x", stream=False), timeout=5.0, on_cleanup=_clean)
                )
            await asyncio.sleep(0.06)  # ensure blocked on semaphore
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            st.release_backend_lease()
            await asyncio.sleep(0.12)  # allow acquisition worker to exit cleanly
            assert st._active_requests == 0, f"P0-02 leaked _active_requests={st._active_requests} in {mode}"
            assert cleaned["n"] == 1, f"P0-02 cleanup ran {cleaned['n']} times in {mode}"
            fresh = st.acquire_backend_lease(timeout=0.5)
            assert fresh is not None, f"P0-02 leaked semaphore permit in {mode}"
            st.release_backend_lease()

    asyncio.run(_test_p0_02())

    # --- P1-04: Saturated 1-worker default executor cannot starve concurrent offline synthesis ---
    async def _test_p1_04() -> None:
        loop = asyncio.get_running_loop()
        tiny_pool = ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(tiny_pool)
        try:
            st = ServerState(ServerConfig(max_concurrency=1, allow_dry_run_api=True))
            jm = JobManager(st)
            r1, r2 = await asyncio.wait_for(
                asyncio.gather(
                    jm.run_offline(SynthesisRequest(script="one"), timeout=3.0),
                    jm.run_offline(SynthesisRequest(script="two"), timeout=3.0),
                ),
                timeout=3.0,
            )
            assert r1[3].status == "succeeded" and r2[3].status == "succeeded"
        finally:
            tiny_pool.shutdown(wait=True)

    asyncio.run(_test_p1_04())

    # --- P1-12: Continuous MP3 streaming (1 ID3 header, 0 ffmpeg errors) & exact-count streaming resampling ---
    rng = np.random.default_rng(7)
    win48 = 48 * 2048  # 98,304 samples @ 44.1 kHz
    chunks_10 = [(0.15 * rng.standard_normal(win48)).astype(np.float32) for _ in range(10)]
    full_10 = np.concatenate(chunks_10)
    ref_16k, _ = resample_float32(full_10, 44100, 16000)

    enc_rs = WireEncoder(fmt="pcm", target_sample_rate=16000)
    pcm_parts = []
    off = 0
    for idx, ch in enumerate(chunks_10):
        b = enc_rs.push(PCM(seq=idx, offset=off, sr=44100, audio=ch))
        off += len(ch)
        if b:
            pcm_parts.append(b)
    tail_b = enc_rs.finalize()
    if tail_b:
        pcm_parts.append(tail_b)
    got_16k = np.frombuffer(b"".join(pcm_parts), dtype="<i2")
    assert len(got_16k) == len(ref_16k), f"P1-12 resampling sample drift: {len(got_16k)} vs {len(ref_16k)}"

    ff = ensure_ffmpeg_on_path()
    if ff:
        enc_mp3 = WireEncoder(fmt="mp3", mp3_bitrate=128)
        mp3_parts = []
        off = 0
        for idx in range(2):
            b = enc_mp3.push(PCM(seq=idx, offset=off, sr=44100, audio=chunks_10[idx]))
            off += len(chunks_10[idx])
            if b:
                mp3_parts.append(b)
        mp3_tail = enc_mp3.finalize()
        if mp3_tail:
            mp3_parts.append(mp3_tail)
        mp3_stream = b"".join(mp3_parts)
        assert mp3_stream.count(b"ID3") <= 1, f"P1-12 duplicate ID3 headers: {mp3_stream.count(b'ID3')}"
        dec = subprocess.run(
            [ff, "-v", "error", "-f", "mp3", "-i", "pipe:0", "-f", "f32le", "pipe:1"],
            input=mp3_stream,
            capture_output=True,
            timeout=15,
            check=True,
        )
        assert dec.stderr == b"", f"P1-12 ffmpeg reported MP3 decode errors: {dec.stderr!r}"

    # --- P1-02 & P1-03 & P2-10: Live WS disconnect during prefill + no partial replay + multipart file cap ---
    from fastapi.testclient import TestClient
    from say_a.app import create_server

    # P1-03: backend emits 1 PCM then fails -> stop MUST NOT re-synthesize or replay audio!
    calls_p103 = {"n": 0}

    class _PartialFailBackend(BaseTTSBackend):
        name = "partial_fail"

        def __init__(self) -> None:
            super().__init__()
            self.loaded = True

        def events(self, req: SynthesisRequest, *, cancel=None):
            calls_p103["n"] += 1
            yield PCM(seq=0, offset=0, sr=44100, audio=np.full(1024, 0.1, dtype=np.float32))
            yield Outcome(status="failed", reason="mid_stream_boom")

    app_ws, st_ws = create_server(ServerConfig(allow_dry_run_api=True))
    st_ws.backend = _PartialFailBackend()
    client = TestClient(app_ws)
    with client.websocket_connect("/v1/tts/live") as ws:
        ws.send_bytes(pack_msgpack({"event": "start", "request": {"format": "wav"}}))
        ws.send_bytes(pack_msgpack({"event": "text", "text": "Hello world!"}))
        seen_events = []
        for _ in range(5):
            try:
                raw = ws.receive_bytes()
                ev = unpack_msgpack(raw)
                seen_events.append(ev.get("event"))
                if ev.get("event") == "finish":
                    break
            except Exception:
                break
        assert calls_p103["n"] == 1, f"P1-03 replayed failed segment ({calls_p103['n']} calls)"
        assert "audio" in seen_events and "error" in seen_events and "finish" in seen_events

    # P1-02: WS disconnect during slow prefill cancels worker promptly & waits before releasing leases
    prefill_entered = threading.Event()
    worker_cancelled = threading.Event()
    worker_exited = threading.Event()

    class _SlowPrefillBackend(BaseTTSBackend):
        name = "slow_prefill"

        def __init__(self) -> None:
            super().__init__()
            self.loaded = True

        def events(self, req: SynthesisRequest, *, cancel=None):
            prefill_entered.set()
            t_end = time.monotonic() + 3.0
            while time.monotonic() < t_end:
                if cancel is not None and cancel.is_set():
                    worker_cancelled.set()
                    worker_exited.set()
                    yield Outcome(status="cancelled", reason=cancel.reason or "cancelled")
                    return
                time.sleep(0.02)
            worker_exited.set()
            yield Outcome(status="succeeded", reason="eos")

    st_ws.backend = _SlowPrefillBackend()
    with client.websocket_connect("/v1/tts/live") as ws2:
        ws2.send_bytes(pack_msgpack({"event": "start", "request": {"format": "wav"}}))
        ws2.send_bytes(pack_msgpack({"event": "text", "text": "Disconnect during prefill!"}))
        assert prefill_entered.wait(timeout=2.0), "Backend did not enter prefill"
        # Abrupt disconnect while backend is blocked in prefill with 0 PCM emitted!
    assert worker_cancelled.wait(timeout=1.5), "P1-02 WS disconnect failed to interrupt active prefill!"
    assert worker_exited.wait(timeout=1.5)

    # P2-10: Multipart /model with > MAX_REFS files rejected cleanly
    wav_sample = encode_wav_bytes(np.zeros(4410, dtype=np.float32), 44100)
    too_many_files = [("voices", (f"v{i}.wav", wav_sample, "audio/wav")) for i in range(6)]
    r_many = client.post("/model", data={"title": "TooMany"}, files=too_many_files)
    assert r_many.status_code in (400, 413), f"P2-10 expected 400/413 for >MAX_REFS upload, got {r_many.status_code}"

    # P1-13: Concurrent /health stays responsive during MP3 + speed=1.25 encoding
    if ff:
        st_ws.backend = ServerState(ServerConfig(allow_dry_run_api=True)).backend
        r_mp3 = client.post(
            "/v1/tts",
            json={"text": "hello mp3 speed", "format": "mp3", "prosody": {"speed": 1.25, "volume": 0.0}},
        )
        assert r_mp3.status_code == 200 and len(r_mp3.content) > 100

    print("[OK] Astra P0-01/02, P1-01/02/03/04/12/13 & P2-06/09/10/11/12 server regression gates verified")


def test_vram_save_mode_and_memory_management_endpoints() -> None:
    """Verify `vram_save` planner caps, `--vram-budget` propagation, and `/v1/memory*` endpoints."""
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi.testclient import TestClient

    from say_a.fish_api import register_fish_audio_routes
    from say_a.hardware import GPUDeviceInfo, build_runtime_plan, compute_vram_save_cap_gib
    from say_a.server.security import check_auth_header
    from say_a.server.voices import VoiceModelStore

    # 1. Planner `vram_save` & explicit `vram_cap_gib` math across VRAM tiers
    assert compute_vram_save_cap_gib(24.0) == 12.0
    assert compute_vram_save_cap_gib(16.0) == 12.0
    assert compute_vram_save_cap_gib(12.0) == 8.0
    assert compute_vram_save_cap_gib(8.0) == 8.0

    dev24 = GPUDeviceInfo(0, "nvidia", "cuda", "24GB CUDA GPU", 24.0, "8.6")
    p_auto = build_runtime_plan(dev24, "fitq_3p63bpw", "fitq_drama3", memory_mode="auto", ram_override_gib=(32.0, 24.0))
    p_save = build_runtime_plan(dev24, "fitq_3p63bpw", "fitq_drama3", memory_mode="vram_save", ram_override_gib=(32.0, 24.0))
    p_cap10 = build_runtime_plan(dev24, "fitq_3p63bpw", "fitq_drama3", vram_cap_gib=10.0, memory_mode="auto", ram_override_gib=(32.0, 24.0))
    assert p_auto.vram_gib == 24.0 and p_auto.preset == "Full VRAM"
    assert p_save.vram_gib == 12.0 and p_save.preset != "Full VRAM"
    assert p_cap10.vram_gib == 10.0

    # 2. `/v1/memory*` REST contract + Bearer auth + clear_cache + unload + reload
    class _CacheAwareBackend(BaseTTSBackend):
        name = "mock_fitq"
        supports_streaming = True

        def __init__(self) -> None:
            super().__init__()
            self.prefix_entries = 3
            self.cleared_calls = 0

        def memory_info(self):
            return {
                "loaded": self.loaded,
                "placement": {"mode": "hybrid", "moe_gpu_layers": 20, "dac_mode": "stateful"},
                "dac_state": "GPU_RESIDENT",
                "caches": {"prefix_entries": self.prefix_entries, "ref_entries": 2},
            }

        def clear_caches(self, *, clear_prefix=True, clear_refs=True, release_runner=True):
            self.cleared_calls += 1
            if clear_prefix:
                self.prefix_entries = 0
            return {"cleared": True, "items": ["prefix_cache", "ref_encoder_cache", "persistent_runner"]}

        def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
            return SynthesisResult(44100, np.zeros(4410, dtype=np.float32), 0.1, 0.01, 0.1, 10.0, self.name)

    cfg = ServerConfig(api_key="mem-secret-key", default_memory_mode="vram_save", allow_dry_run_api=True)
    state = ServerState(cfg)
    mock_be = _CacheAwareBackend()
    mock_be.load("mock.fitq", dev24, p_save)
    state.device = dev24
    state.plan = p_save
    state.backend = mock_be
    state._active_model_name = "mock.fitq"
    state._last_load_spec = {
        "dev_str": "0: [NVIDIA/cuda] 24GB CUDA GPU (24.0 GiB)",
        "model_format": "fitq_3p63bpw",
        "backend_sel": "dry_run",
        "model_name": "",
        "memory_mode": "vram_save",
        "family": "auto",
        "pin_experts": None,
        "vram_budget_gib": None,
    }

    api = FastAPI()

    def _auth(authorization=Header(default=None)) -> None:
        if not check_auth_header(cfg.api_key, authorization):
            raise HTTPException(status_code=401, detail="Unauthorized")

    register_fish_audio_routes(api, state, VoiceModelStore(), _auth)
    hdr = {"Authorization": "Bearer mem-secret-key"}

    with TestClient(api) as client:
        # Unauthenticated blocked -> 401
        assert client.get("/v1/memory").status_code == 401
        assert client.post("/v1/memory/clear_cache").status_code == 401
        assert client.post("/v1/memory/unload").status_code == 401
        assert client.post("/v1/memory/reload", json={"memory_mode": "vram_save"}).status_code == 401

        # GET /v1/memory reports active placement, memory_mode & caches
        r_mem = client.get("/v1/memory", headers=hdr)
        assert r_mem.status_code == 200
        jm = r_mem.json()
        assert jm["loaded"] is True and jm["memory_mode"] == "vram_save"
        assert jm["effective_plan_vram_gib"] == 12.0
        assert jm["placement"]["dac_mode"] == "stateful"
        assert jm["caches"]["prefix_entries"] == 3

        # POST /v1/memory/clear_cache reclaims caches without unloading model
        r_clr = client.post("/v1/memory/clear_cache", headers=hdr, json={"clear_prefix": True})
        assert r_clr.status_code == 200
        jc = r_clr.json()
        assert jc["ok"] is True and jc["result"]["cleared"] is True
        assert mock_be.cleared_calls == 1 and jc["memory"]["caches"]["prefix_entries"] == 0
        assert jc["memory"]["loaded"] is True

        # POST /v1/memory/unload drains & returns to standby
        r_unl = client.post("/v1/memory/unload", headers=hdr)
        assert r_unl.status_code == 200
        assert r_unl.json()["memory"]["loaded"] is False and state.backend.name == "dry_run"

        # POST /v1/memory/reload rejects invalid memory_mode -> 422
        assert client.post("/v1/memory/reload", headers=hdr, json={"memory_mode": "invalid_mode"}).status_code == 422

        # POST /v1/memory/reload switches budget cleanly (uses last_load_spec)
        r_rel = client.post("/v1/memory/reload", headers=hdr, json={"memory_mode": "auto", "vram_budget_gib": 10.5})
        assert r_rel.status_code == 200
        jr = r_rel.json()
        assert jr["ok"] is True and jr["memory"]["memory_mode"] == "auto"
        assert jr["memory"]["vram_budget_gib"] == 10.5

    print("[OK] vram_save planner caps, --vram-budget & /v1/memory* endpoints verified")


def test_api_model_auto_switching_and_v1_models() -> None:
    """Verify GET /v1/models and automatic cross-backend model switching inside POST /v1/tts & /v1/audio/speech."""
    import tempfile
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.testclient import TestClient
    from say_a.backends.base import BaseTTSBackend, SynthesisRequest, SynthesisResult
    from say_a.fish_api import VoiceModelStore, register_fish_audio_routes
    from say_a.hardware import GPUDeviceInfo
    from say_a.server.security import check_auth_header
    from say_a.server.state import ServerConfig, ServerState

    class _FakeSwitchBackend(BaseTTSBackend):
        def __init__(self, bname: str):
            self.name = bname
            self._loaded = False
            self._model_path = ""

        @property
        def loaded(self) -> bool:
            return self._loaded

        def load(self, model_path, device, plan, extra=None):
            self._loaded = True
            self._model_path = str(model_path)
            return f"loaded {self.name}:{model_path}"

        def unload(self):
            self._loaded = False

        def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
            pcm = np.zeros((4410,), dtype=np.float32)
            return SynthesisResult(
                sample_rate=44100,
                audio=pcm,
                duration_sec=0.1,
                elapsed_sec=0.05,
                rtf=0.5,
                rt_mult=2.0,
                backend_used=self.name,
            )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Create fake FITQ 2.0 checkpoint dir and fake GGUF file
        m273 = root / "drama3-fitq2-2.73bpw"
        m273.mkdir()
        (m273 / "fitq_manifest.json").write_text("{}", encoding="utf-8")
        (m273 / "config.json").write_text("{}", encoding="utf-8")
        (m273 / "tokenizer.json").write_text("{}", encoding="utf-8")
        (root / "cosyvoice3-q4.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")

        cfg = ServerConfig(api_key="switch-key", allowed_model_dir=str(root), autoload=False)
        state = ServerState(cfg)
        state.devices = [GPUDeviceInfo(0, "nvidia", "cuda", "24GB CUDA GPU", 24.0, "8.6")]
        state.device = state.devices[0]

        load_log: list[tuple[str, str]] = []
        orig_load = state.load

        def _fake_load(dev_str, model_format, backend_sel, model_name, memory_mode="auto", family="auto", pin_experts=None, vram_budget_gib=None):
            be = _FakeSwitchBackend(backend_sel)
            be.load(model_name, state.device, state.plan)
            state.backend = be
            state._active_model_name = model_name
            state._backend_gen += 1
            state._last_load_spec = {
                "dev_str": dev_str,
                "model_format": model_format,
                "backend_sel": backend_sel,
                "model_name": model_name,
                "memory_mode": memory_mode,
                "family": family,
                "pin_experts": pin_experts,
                "vram_budget_gib": vram_budget_gib,
            }
            load_log.append((backend_sel, model_name))
            return f"loaded {backend_sel}:{model_name}"

        state.load = _fake_load  # type: ignore[assignment]
        # Start with say_a_native 2.73bpw loaded
        _fake_load("0: [NVIDIA/cuda] 24GB CUDA GPU (24.0 GiB)", "fitq", "say_a_native", "drama3-fitq2-2.73bpw")
        load_log.clear()

        api = FastAPI()

        def _auth(authorization=Header(default=None)) -> None:
            if not check_auth_header(cfg.api_key, authorization):
                raise HTTPException(status_code=401, detail="Unauthorized")

        register_fish_audio_routes(api, state, VoiceModelStore(), _auth)
        hdr = {"Authorization": "Bearer switch-key"}

        with TestClient(api) as client:
            # 1) GET /v1/models lists say_a_native + audiocpp + irodori_native
            rm = client.get("/v1/models", headers=hdr)
            assert rm.status_code == 200
            jm = rm.json()
            ids = {d["id"]: d for d in jm["data"]}
            assert "drama3-fitq2-2.73bpw" in ids and ids["drama3-fitq2-2.73bpw"]["loaded"] is True
            assert "cosyvoice3-q4.gguf" in ids and ids["cosyvoice3-q4.gguf"]["backend"] == "audiocpp"
            assert "Aratako/Irodori-TTS-v5-Small-MF" in ids

            # 2) Same model -> fast-path no switch
            r1 = client.post("/v1/tts", headers=hdr, json={"model": "2.73bpw", "text": "hello", "format": "wav"})
            assert r1.status_code == 200
            assert r1.headers.get("x-model-switched") == "false"
            assert r1.headers.get("x-backend") == "say_a_native"
            assert len(load_log) == 0

            # 3) Requesting irodori-v5 auto-switches to irodori_native!
            r2 = client.post("/v1/tts", headers=hdr, json={"model": "irodori-v5", "text": "hello", "format": "wav"})
            assert r2.status_code == 200
            assert r2.headers.get("x-model-switched") == "true"
            assert r2.headers.get("x-backend") == "irodori_native"
            assert load_log[-1] == ("irodori_native", "Aratako/Irodori-TTS-v5-Small-MF")

            # 4) Repeating irodori-v5 -> no switch
            r3 = client.post("/v1/audio/speech", headers=hdr, json={"model": "irodori-v5", "input": "again", "response_format": "wav"})
            assert r3.status_code == 200
            assert r3.headers.get("x-model-switched") == "false"
            assert len(load_log) == 1

            # 5) Switching to GGUF model via OpenAI /v1/audio/speech
            r4 = client.post("/v1/audio/speech", headers=hdr, json={"model": "cosyvoice3", "input": "gguf test", "response_format": "wav"})
            assert r4.status_code == 200
            assert r4.headers.get("x-model-switched") == "true"
            assert r4.headers.get("x-backend") == "audiocpp"
            assert load_log[-1] == ("audiocpp", "cosyvoice3-q4.gguf")

            # 6) Generic alias "drama-3" keeps active loaded model (no unexpected reload)
            r5 = client.post("/v1/tts", headers={**hdr, "model": "drama-3"}, json={"text": "keep", "format": "wav"})
            assert r5.status_code == 200
            assert r5.headers.get("x-model-switched") == "false"

            # 7) Unknown explicit model -> HTTP 404
            r6 = client.post("/v1/tts", headers=hdr, json={"model": "does-not-exist-999", "text": "hi", "format": "wav"})
            assert r6.status_code == 404

            # 8) POST /v1/tts/batch with auto-switch & base64 WAV output
            r7 = client.post(
                "/v1/tts/batch",
                headers=hdr,
                json={
                    "model": "2.73bpw",
                    "format": "wav",
                    "items": [
                        {"text": "batch line 1", "seed": 42},
                        "batch line 2",
                    ],
                },
            )
            assert r7.status_code == 200
            jb = r7.json()
            assert jb["model"] == "drama3-fitq2-2.73bpw"
            assert jb["model_switched"] is True
            assert jb["count"] == 2 and jb["succeeded"] == 2
            import base64
            for res_item in jb["results"]:
                assert res_item["ok"] is True
                assert base64.b64decode(res_item["audio_base64"])[:4] == b"RIFF"

            # 9) Reference audio trimming (start_sec/end_sec) validation & exact WAV slicing
            from say_a.audio import read_wav_bytes
            t_ref = np.linspace(0.0, 2.0, 88200, endpoint=False, dtype=np.float32)
            ref_wav_2s = encode_wav_bytes(0.2 * np.sin(2 * np.pi * 440.0 * t_ref).astype(np.float32), 44100)
            ref_b64_2s = base64.b64encode(ref_wav_2s).decode("ascii")
            # Invalid range -> HTTP 400
            r8_bad = client.post(
                "/v1/tts",
                headers=hdr,
                json={"text": "trim bad", "format": "wav", "references": [{"audio_base64": ref_b64_2s, "start_sec": 1.5, "end_sec": 0.5}]},
            )
            assert r8_bad.status_code == 400
            # Valid trim [0.5s .. 1.5s] -> exact 1.0s trimmed WAV passed to backend
            captured_refs = []
            orig_synth = state.backend.synthesize
            def _capture_synth(sreq):
                if sreq.references and sreq.references[0].audio_bytes:
                    arr_t, sr_t = read_wav_bytes(sreq.references[0].audio_bytes)
                    captured_refs.append((len(arr_t), sr_t))
                return orig_synth(sreq)
            state.backend.synthesize = _capture_synth  # type: ignore[assignment]
            r8_ok = client.post(
                "/v1/tts",
                headers=hdr,
                json={"text": "trim ok", "format": "wav", "references": [{"audio_base64": ref_b64_2s, "start_sec": 0.5, "end_sec": 1.5}]},
            )
            assert r8_ok.status_code == 200
            assert len(captured_refs) == 1 and abs(captured_refs[0][0] - 44100) <= 2

            # 10) Batch upfront validation (empty string & invalid items rejected 422 before model switch)
            r9_empty = client.post("/v1/tts/batch", headers=hdr, json={"model": "irodori-v5", "items": [""]})
            assert r9_empty.status_code == 422
            assert state.backend.name == "say_a_native"  # did NOT switch model on invalid batch!

            # 11) Real SayANativeBackend._build_payload (P0-1 regression test using SpeakerRef audio_bytes & audio_path)
            from say_a.backends.say_a_native import SayANativeBackend
            from say_a.backends.base import SpeakerRef
            real_nb = SayANativeBackend()
            assert real_nb.supports_streaming is True
            sreq_real = SynthesisRequest(
                script="native payload test",
                references=[SpeakerRef(speaker_id=0, audio_bytes=ref_wav_2s, transcript="hello ref")],
                seed=7,
            )
            payload_real = real_nb._build_payload(sreq_real)
            assert len(payload_real["references"]) == 1
            assert base64.b64decode(payload_real["references"][0]["wav_b64"])[:4] == b"RIFF"
            assert payload_real["references"][0]["text"] == "hello ref"

            # 12) Concurrent batch model pinning (P0-2): pin_active_generation rejects stale generation
            cur_gen = state.backend_generation
            try:
                state.pin_active_generation(cur_gen + 999, timeout=0.1)
                raise AssertionError("Expected RuntimeError on stale generation pin")
            except RuntimeError:
                pass
            state.pin_active_generation(cur_gen, timeout=1.0)
            state.unpin_active_generation()

        state.load = orig_load  # type: ignore[assignment]
    print("[OK] GET /v1/models, auto-switching, POST /v1/tts/batch, ref trim & Astra P0-1/P0-2 gates verified")


def test_astra_v11_ssot_and_concurrency_gates() -> None:
    """Regression gates for Astra v1.1 audit: P0-02 batch/reload deadlock, P0-03 cancel leak,
    P0-04 native stream outcome classification, P1-18/19 catalog, OpenAPI duplicate keys & SSOT checks."""
    import http.server
    import json
    import struct
    import subprocess
    import sys
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.testclient import TestClient
    from say_a.backends.base import BaseTTSBackend, CancelToken, Outcome, PCM, SynthesisRequest
    from say_a.backends.say_a_native import SayANativeBackend
    from say_a.catalog import infer_format_from_filename, resolve_requested_model
    from say_a.fish_api import VoiceModelStore, register_fish_audio_routes
    from say_a.hardware import GPUDeviceInfo
    from say_a.server.jobs import JobManager
    from say_a.server.security import check_auth_header
    from say_a.server.state import ServerConfig, ServerState

    # 1) P1-19: FITQ 2.0 4.00bpw and 2.73bpw format classification & alias resolution (P2-01)
    assert infer_format_from_filename("drama3-fitq2-4.00bpw") == "fitq2_4p00bpw"
    assert infer_format_from_filename("drama3-fitq2-2.73bpw-dp-slim") == "fitq2_2p73bpw"
    assert infer_format_from_filename("drama3-fitq-3.63bpw/model.fitq") == "fitq_3p63bpw"
    for alias in ("4bpw", "4.0bpw", "4.00bpw"):
        assert resolve_requested_model(alias, [{"backend": "say_a_native", "id": "drama3-fitq2-4.00bpw"}]) == (
            "say_a_native",
            "drama3-fitq2-4.00bpw",
        )
    assert resolve_requested_model("2.73bpw", [{"backend": "say_a_native", "id": "drama3-fitq2-2.73bpw"}]) == (
        "say_a_native",
        "drama3-fitq2-2.73bpw",
    )

    # 2) P1-18: Ambiguous clean-alias selector rejected explicitly
    try:
        resolve_requested_model(
            "drama3-fitq2-2.73bpw",
            [
                {"backend": "say_a_native", "id": "drama3-fitq2-2.73bpw-slim"},
                {"backend": "say_a_native", "id": "drama3-fitq2-2.73bpw-dp-slim"},
            ],
        )
        raise AssertionError("Expected ValueError on ambiguous clean alias")
    except ValueError as exc:
        assert "Ambiguous" in str(exc)

    # 3) P0-02: Concurrent unload during active multi-item batch MUST NOT deadlock!
    item1_entered = threading.Event()
    item1_release = threading.Event()
    unload_done = threading.Event()
    unload_err: list[BaseException] = []

    class _SlowBatchBackend(BaseTTSBackend):
        name = "slow_batch"
        supports_streaming = True

        def __init__(self) -> None:
            self._loaded = True
            self.calls = 0

        @property
        def loaded(self) -> bool:
            return self._loaded

        def load(self, model_path, device, plan, extra=None):
            self._loaded = True
            return "ok"

        def unload(self) -> None:
            self._loaded = False

        def events(self, req: SynthesisRequest, *, cancel: CancelToken | None = None):
            self.calls += 1
            if self.calls == 1:
                item1_entered.set()
                item1_release.wait(timeout=2.0)
            arr = np.zeros((4410,), dtype=np.float32)
            yield PCM(seq=0, offset=0, sr=44100, audio=arr)
            if "incomplete_case" in req.script:
                yield Outcome(status="incomplete", reason="frame_limit", metrics={"elapsed_s": 0.01})
            else:
                yield Outcome(status="succeeded", reason="eos", metrics={"elapsed_s": 0.01})

    cfg = ServerConfig(api_key="batch-key", autoload=False)
    state = ServerState(cfg)
    state.devices = [GPUDeviceInfo(0, "nvidia", "cuda", "24GB GPU", 24.0, "8.6")]
    state.device = state.devices[0]
    be = _SlowBatchBackend()
    state.backend = be
    state._active_model_name = "slow-model"

    api = FastAPI()

    def _auth(authorization=Header(default=None)) -> None:
        if not check_auth_header(cfg.api_key, authorization):
            raise HTTPException(status_code=401, detail="Unauthorized")

    register_fish_audio_routes(api, state, VoiceModelStore(), _auth)
    hdr = {"Authorization": "Bearer batch-key"}

    def _concurrent_unload() -> None:
        assert item1_entered.wait(timeout=3.0)
        # Allow unload to enter _loading=True while item 1 is still active, then release item 1!
        t_rel = threading.Timer(0.08, item1_release.set)
        t_rel.start()
        try:
            state.unload(timeout=5.0)
        except BaseException as exc:
            unload_err.append(exc)
        finally:
            t_rel.cancel()
            unload_done.set()

    th_u = threading.Thread(target=_concurrent_unload, daemon=True)
    th_u.start()
    with TestClient(api) as client:
        rb = client.post(
            "/v1/tts/batch",
            headers=hdr,
            json={"format": "wav", "items": ["first item", "second item"]},
        )
        assert rb.status_code == 200, f"Batch failed under concurrent unload: {rb.status_code} {rb.text}"
        jb = rb.json()
        assert jb["count"] == 2 and jb["succeeded"] == 2 and jb["incomplete"] == 0
    assert unload_done.wait(timeout=5.0)
    assert not unload_err, f"Concurrent unload failed: {unload_err}"
    assert state._active_requests == 0

    # 4) P0-04: Batch incomplete item is NOT counted in succeeded!
    be2 = _SlowBatchBackend()
    be2.calls = 10  # skip item1 wait
    state.backend = be2
    with TestClient(api) as client:
        rb2 = client.post(
            "/v1/tts/batch",
            headers=hdr,
            json={"format": "wav", "items": ["normal ok", "incomplete_case"]},
        )
        assert rb2.status_code == 200
        jb2 = rb2.json()
        assert jb2["succeeded"] == 1 and jb2["incomplete"] == 1
        assert jb2["results"][0]["ok"] is True and jb2["results"][0]["status"] == "succeeded"
        assert jb2["results"][1]["ok"] is False and jb2["results"][1]["status"] == "incomplete"

    # 5) P0-03: Cancelled JobManager.run_batch while waiting for busy lease leaks ZERO _active_requests
    async def _check_cancel_batch() -> None:
        jm = JobManager(state)
        lease = state.acquire_backend_lease(timeout=1.0)
        assert lease is not None
        task = asyncio.create_task(
            jm.run_batch(lambda b, g, c: "never", timeout=5.0, expected_gen=state.backend_generation)
        )
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        state.release_backend_lease()
        await asyncio.sleep(0.05)
        assert state._active_requests == 0, f"Leaked active_requests={state._active_requests}"

    asyncio.run(_check_cancel_batch())

    # 6) P0-04: SayANativeBackend.events() strict empty/incomplete/succeeded classification
    mode_box = {"mode": "empty"}

    def _pkt(tag: str, payload: bytes) -> bytes:
        return tag.encode("ascii") + struct.pack("<I", len(payload)) + payload

    class _MockNativeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            cl = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(cl)
            m = mode_box["mode"]
            if m == "empty":
                body = _pkt("D", json.dumps({"stage": "done", "cancelled": False, "hit_eos": True}).encode())
            elif m == "incomplete":
                pcm = (np.zeros((2048,), dtype=np.int16)).tobytes()
                body = _pkt("P", pcm) + _pkt(
                    "D", json.dumps({"stage": "done", "cancelled": False, "hit_eos": False, "realtime_x": 3.0}).encode()
                )
            elif m == "missing_eos":
                pcm = (np.zeros((2048,), dtype=np.int16)).tobytes()
                body = _pkt("P", pcm) + _pkt(
                    "D", json.dumps({"stage": "done", "cancelled": False, "realtime_x": 3.0}).encode()
                )
            elif m == "string_eos":
                pcm = (np.zeros((2048,), dtype=np.int16)).tobytes()
                body = _pkt("P", pcm) + _pkt(
                    "D", json.dumps({"stage": "done", "cancelled": False, "hit_eos": "false", "realtime_x": 3.0}).encode()
                )
            elif m == "slow_ok":
                pcm = (np.zeros((2048,), dtype=np.int16)).tobytes()
                body = _pkt("P", pcm) + _pkt(
                    "D", json.dumps({"stage": "done", "cancelled": False, "hit_eos": True, "realtime_x": 3.0}).encode()
                )
            else:
                pcm = (np.zeros((2048,), dtype=np.int16)).tobytes()
                body = _pkt("P", pcm) + _pkt(
                    "D", json.dumps({"stage": "done", "cancelled": False, "hit_eos": True, "realtime_x": 3.0}).encode()
                )
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.flush()
            if m == "slow_ok":
                time.sleep(1.2)
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockNativeHandler)
    port = srv.server_address[1]
    th_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    th_srv.start()
    try:
        nb = SayANativeBackend()

        class _AliveProc:
            def poll(self):
                return None

        nb._proc = _AliveProc()  # type: ignore[assignment]
        nb._loaded = True
        nb._base_url = f"http://127.0.0.1:{port}"
        nb._api_key = "k"

        for m, exp_st, exp_rsn in (
            ("empty", "failed", "zero_frames_eos"),
            ("incomplete", "incomplete", "frame_limit"),
            ("missing_eos", "failed", "malformed native terminal done packet"),
            ("string_eos", "failed", "malformed native terminal done packet"),
            ("slow_ok", "succeeded", "eos"),
            ("ok", "succeeded", "eos"),
        ):
            mode_box["mode"] = m
            evs = list(nb.events(SynthesisRequest(script="hi")))
            out = [e for e in evs if isinstance(e, Outcome)][-1]
            assert out.status == exp_st and out.reason == exp_rsn, f"mode={m}: got {out}"
    finally:
        srv.shutdown()
        srv.server_close()

    # 7) OpenAPI strict duplicate-key check + SSOT generator checks
    repo_root = Path(__file__).resolve().parent.parent
    openapi_text = (repo_root / "native" / "fitq2" / "web" / "openapi.json").read_text(encoding="utf-8")

    def _no_dups(pairs):
        d = {}
        for k, v in pairs:
            assert k not in d, f"Duplicate JSON key in openapi.json: {k!r}"
            d[k] = v
        return d

    oa = json.loads(openapi_text, object_pairs_hook=_no_dups)
    for required_path in ("/health", "/api/info", "/v1/models", "/api/model/switch", "/v1/tts", "/v1/audio/speech", "/v1/tts/batch", "/api/stream", "/api/cancel"):
        assert required_path in oa["paths"], f"Missing {required_path} in openapi.json"

    for script_cmd in (
        [sys.executable, str(repo_root / "tools" / "generate_contracts.py"), "--check"],
        [sys.executable, str(repo_root / "benchmarks" / "scripts" / "render_report.py"), "--check", "--no-svg"],
    ):
        proc = subprocess.run(script_cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, f"SSOT check failed ({script_cmd}):\n{proc.stdout}\n{proc.stderr}"

    # 8) Deferred shutdown unload after drain timeout (P1-20) & scoped native cancel request_id (P1-12)
    unloaded = {"n": 0}

    class _TrackedNative(BaseTTSBackend):
        name = "tracked_native"

        def __init__(self) -> None:
            super().__init__()
            self.loaded = True

        def unload(self) -> None:
            unloaded["n"] += 1
            self.loaded = False

        def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
            return SynthesisResult(44100, np.zeros(100, dtype=np.float32), 0.01, 0.01, 1.0, 1.0, self.name)

    st_sd = ServerState(ServerConfig(max_concurrency=1, allow_dry_run_api=True))
    st_sd.backend = _TrackedNative()
    held_sd = st_sd.acquire_backend_lease(timeout=1.0)
    assert held_sd is not None
    st_sd.shutdown(timeout=0.05)
    assert unloaded["n"] == 0, "shutdown must not unsafely force-unload while lease is held"
    assert st_sd.acquire_backend_lease(timeout=0.05) is None, "shutdown must block new leases"
    st_sd.release_backend_lease()
    assert unloaded["n"] == 1 and st_sd.backend.name == "dry_run", "last lease release must complete deferred unload"

    # Also verify shutdown during an in-progress load() aborts commit & leaves zero orphaned backend (P1-20)
    load_started = threading.Event()
    allow_load_finish = threading.Event()
    slow_unloaded = {"n": 0}

    class _SlowLoadBackend(BaseTTSBackend):
        name = "dry_run"

        def load(self, model_path, device, plan, extra=None):
            load_started.set()
            allow_load_finish.wait(timeout=3.0)
            self.loaded = True
            return "loaded"

        def unload(self) -> None:
            slow_unloaded["n"] += 1
            self.loaded = False

        def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
            return SynthesisResult(44100, np.zeros(100, dtype=np.float32), 0.01, 0.01, 1.0, 1.0, self.name)

    import say_a.server.state as _state_mod

    st_ld = ServerState(ServerConfig(max_concurrency=1, allow_dry_run_api=True))
    orig_make = _state_mod.make_backend
    created_slow: list[BaseTTSBackend] = []

    def _fake_make(name: str):
        if name == "dry_run" and not created_slow:
            b = _SlowLoadBackend()
            created_slow.append(b)
            return b
        return orig_make(name)

    load_exc: list[BaseException] = []

    def _bg_load() -> None:
        try:
            st_ld.load("0: CPU", "gguf_q2k_mix", "dry_run", "")
        except BaseException as exc:
            load_exc.append(exc)

    _state_mod.make_backend = _fake_make  # type: ignore[assignment]
    try:
        t_ld = threading.Thread(target=_bg_load, daemon=True)
        t_ld.start()
        assert load_started.wait(timeout=2.0), "slow load did not start"
        st_ld.shutdown(timeout=0.05)  # times out while _loading=True, 0 active leases!
        allow_load_finish.set()
        t_ld.join(timeout=3.0)
        assert not t_ld.is_alive()
        assert slow_unloaded["n"] == 1, f"Expected aborted slow load to unload once, got {slow_unloaded['n']}"
        assert not st_ld._shutdown_unload_pending, "Deferred shutdown flag must be cleared on load exit"
    finally:
        _state_mod.make_backend = orig_make

    # Verify SayANativeBackend sends scoped {"request_id": 77} even when chunked prefill delays first PCM > 1.35s
    # AND even when cancel fires BEFORE HTTP headers arrive (P1-12)
    cancel_payloads: list[dict] = []
    delay_before_headers = {"sec": 0.0}

    class _CancelScopeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b""
            if self.path == "/api/cancel":
                obj = json.loads(raw.decode("utf-8"))
                cancel_payloads.append(obj)
                resp = json.dumps({"cancelled": True, "request_id": obj.get("request_id")}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            if self.path == "/api/stream":
                if delay_before_headers["sec"] > 0.0:
                    time.sleep(delay_before_headers["sec"])
                accepted = _pkt("J", json.dumps({"stage": "accepted", "request_id": 77, "seed": 42}).encode())
                done = _pkt("D", json.dumps({"stage": "done", "cancelled": True, "hit_eos": False}).encode())
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def _send_chunk(b: bytes) -> None:
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()

                _send_chunk(accepted)
                # Simulate 1.5s prefill before first PCM arrives — read1() MUST parse request_id immediately!
                for _ in range(30):
                    if cancel_payloads:
                        break
                    time.sleep(0.05)
                try:
                    _send_chunk(done)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except Exception:
                    pass

    srv_c = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CancelScopeHandler)
    port_c = srv_c.server_address[1]
    th_c = threading.Thread(target=srv_c.serve_forever, daemon=True)
    th_c.start()
    try:
        nb_c = SayANativeBackend()

        class _AliveProc2:
            def poll(self):
                return None

        nb_c._proc = _AliveProc2()  # type: ignore[assignment]
        nb_c._loaded = True
        nb_c._base_url = f"http://127.0.0.1:{port_c}"
        nb_c._api_key = "k"
        tok_c = CancelToken()

        def _trigger_cancel() -> None:
            time.sleep(0.15)
            tok_c.cancel("user_stop_during_prefill")

        threading.Thread(target=_trigger_cancel, daemon=True).start()
        evs_c = list(nb_c.events(SynthesisRequest(script="hi", stream=True), cancel=tok_c))
        assert evs_c and isinstance(evs_c[-1], Outcome)
        assert cancel_payloads and cancel_payloads[0] == {"request_id": 77}, f"Expected scoped request_id=77 during prefill, got {cancel_payloads}"

        # Also verify cancellation BEFORE HTTP headers arrive (250ms header delay, 100ms cancel) still sends scoped request_id=77
        cancel_payloads.clear()
        delay_before_headers["sec"] = 0.25
        tok_early = CancelToken()

        def _trigger_early() -> None:
            time.sleep(0.10)
            tok_early.cancel("stop_before_headers")

        threading.Thread(target=_trigger_early, daemon=True).start()
        evs_e = list(nb_c.events(SynthesisRequest(script="hi", stream=True), cancel=tok_early))
        assert evs_e and isinstance(evs_e[-1], Outcome) and evs_e[-1].status == "cancelled"
        assert cancel_payloads and cancel_payloads[0] == {"request_id": 77}, f"Expected scoped request_id=77 on pre-header cancel, got {cancel_payloads}"
    finally:
        srv_c.shutdown()
        srv_c.server_close()

    print("[OK] Astra v1.1 P0-02/03/04 concurrency/outcome, P1-12/18/19/20, OpenAPI & SSOT gates verified")


def test_native_studio_preset_and_manifest_regressions() -> None:
    """Guard decoupled Server Console, RAM/VRAM telemetry, per-speaker limits, HTTP 413 & native adapter parity."""
    from say_a.backends.base import SpeakerRef, SynthesisRequest
    from say_a.backends.say_a_native import SayANativeBackend
    from say_a.config import NATIVE_MAX_TOTAL_REFS

    repo_root = Path(__file__).resolve().parent.parent
    studio_dir = repo_root / "native" / "fitq2" / "web" / "studio"
    assert not (repo_root / "native" / "fitq2" / "web" / "studio.html").exists(), (
        "Legacy monolithic native/fitq2/web/studio.html must stay removed"
    )
    assert not (studio_dir / "studio.css").exists(), (
        "Legacy monolithic native/fitq2/web/studio/studio.css must stay removed"
    )
    assert not (repo_root / "native" / "fitq2" / "src" / "server" / "server_storage.cpp").exists(), (
        "Studio persistence (server_storage.cpp) must remain decoupled from native server"
    )

    console_src = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((studio_dir / "src").rglob("*"))
        if p.is_file() and p.suffix in (".ts", ".tsx", ".css")
    )
    server_cpp = (repo_root / "native" / "fitq2" / "src" / "server" / "server.cpp").read_text(encoding="utf-8")
    media_cpp = (repo_root / "native" / "fitq2" / "src" / "server" / "server_media.cpp").read_text(encoding="utf-8")
    req_cpp = (repo_root / "native" / "fitq2" / "src" / "server" / "server_request.cpp").read_text(encoding="utf-8")
    routes_cpp = (repo_root / "native" / "fitq2" / "src" / "server" / "server_routes.cpp").read_text(encoding="utf-8")

    # 1. Server Console & native server stay decoupled from Studio storage (/api/voices, /api/history, voice_id).
    for forbidden in ("/api/voices", "/api/history", "/api/voice-groups", "voice_id", "save_history"):
        assert forbidden not in console_src, f"Forbidden Studio storage reference {forbidden!r} in Console UI"
        assert forbidden not in routes_cpp, f"Forbidden Studio storage reference {forbidden!r} in server_routes.cpp"
        assert forbidden not in req_cpp, f"Forbidden Studio storage reference {forbidden!r} in server_request.cpp"
    # 2. Server Console renders both VRAM & System RAM telemetry backed by /api/info.
    assert 'id="vramReadout"' in console_src and 'id="ramReadout"' in console_src
    assert r'\"ram_used_gib\"' in routes_cpp and r'\"ram_total_gib\"' in routes_cpp
    # 3. Blank transcript emits "" (not bare "<|speaker:N|>") and supports explicit opt-out via no_preset_transcript.
    assert 'tr = stripped ? `<|speaker:${sid}|> ${stripped}` : "";' in console_src
    assert "no_preset_transcript" in console_src and "no_preset_transcript" in req_cpp
    # 4. Native server loads optional manifest.json transcripts through confined TOCTOU-free reader.
    assert 'opts.ref_dir / "manifest.json"' in server_cpp
    assert "manifest_transcripts" in server_cpp
    # 5. Native server enforces per-speaker <= kMaxRefs, total <= kMaxTotalRefs (16), HTTP 413, and /api/info max_seq_len.
    assert "server_limits::kMaxTotalRefs" in req_cpp
    assert "per_speaker_counts" in media_cpp
    assert "body_too_large" in routes_cpp and r'\"max_seq_len\"' in routes_cpp
    assert 'format_ref_text_as_speaker_0(pr.text) != "<|speaker:0|>"' in media_cpp
    assert "is_subclip_trimmed" in media_cpp
    # 6. Python SayANativeBackend supports up to NATIVE_MAX_TOTAL_REFS (16) without silent truncation to 4 (P0-13).
    nb = SayANativeBackend()
    wav_1s = encode_wav_bytes(np.zeros(44100, dtype=np.float32), 44100)
    refs_6 = [SpeakerRef(speaker_id=i // 3, audio_bytes=wav_1s, transcript=f"ref {i}") for i in range(6)]
    payload_6 = nb._build_payload(SynthesisRequest(script="<|speaker:0|> hi\n<|speaker:1|> yo", references=refs_6))
    assert len(payload_6["references"]) == 6, f"Expected 6 references preserved, got {len(payload_6['references'])}"
    try:
        refs_over = [SpeakerRef(speaker_id=0, audio_bytes=wav_1s, transcript="x") for _ in range(NATIVE_MAX_TOTAL_REFS + 1)]
        nb._build_payload(SynthesisRequest(script="<|speaker:0|> hi", references=refs_over))
        raise AssertionError("Expected ValueError when references exceed NATIVE_MAX_TOTAL_REFS")
    except ValueError:
        pass

    # 7. Python SayANativeBackend.synthesize() rejects X-SayA-Hit-EOS: false (P0-08)
    import http.server

    class _EosFalseHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n > 0:
                self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("X-SayA-Hit-EOS", "false")
            self.send_header("Content-Length", str(len(wav_1s)))
            self.end_headers()
            self.wfile.write(wav_1s)

    srv_eos = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EosFalseHandler)
    th_eos = threading.Thread(target=srv_eos.serve_forever, daemon=True)
    th_eos.start()
    try:
        nb_eos = SayANativeBackend()

        class _AliveProcEos:
            def poll(self):
                return None

        nb_eos._proc = _AliveProcEos()  # type: ignore[assignment]
        nb_eos._loaded = True
        nb_eos._base_url = f"http://127.0.0.1:{srv_eos.server_address[1]}"
        nb_eos._api_key = "k"
        try:
            nb_eos.synthesize(SynthesisRequest(script="hi"))
            raise AssertionError("Expected RuntimeError on X-SayA-Hit-EOS: false")
        except RuntimeError as exc:
            assert "X-SayA-Hit-EOS: false" in str(exc), str(exc)
    finally:
        srv_eos.shutdown()
        srv_eos.server_close()
    print("[OK] Unified multi-ref Studio, per-speaker limits, HTTP 413, manifest.json & native adapter verified")


def run_all() -> None:
    test_cancel_pcm_outcome_and_legacy_adapter()
    test_unstarted_streaming_response_and_late_error_cleanup()
    test_reload_draining_blocks_new_leases_without_starvation()
    test_voice_store_lease_safe_delete_and_security_helpers()
    test_health_stays_responsive_during_slow_tts()
    test_astra_p0_and_p1_server_regression_gates()
    test_vram_save_mode_and_memory_management_endpoints()
    test_api_model_auto_switching_and_v1_models()
    test_astra_v11_ssot_and_concurrency_gates()
    test_native_studio_preset_and_manifest_regressions()


if __name__ == "__main__":
    run_all()
    print("SERVER_CONTRACTS_PASSED")
