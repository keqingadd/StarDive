"""Offline regression tests for Windows Qwen3-ASR caching, PCM bounds and mirror fallback."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import types

import pytest

from freefall.audio import windows_asr


def _install_fake_model(monkeypatch, tmp_path, spec, payload_map=None):
    root = tmp_path / spec.replace(":", "-")
    repo, files = windows_asr.MODELS[spec]
    patched = {}
    for name in files:
        data = (payload_map or {}).get(name, f"{spec}:{name}".encode())
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        patched[name] = (len(data), hashlib.sha256(data).hexdigest())
    new_models = dict(windows_asr.MODELS)
    new_models[spec] = (repo, patched)
    monkeypatch.setattr(windows_asr, "MODELS", new_models)
    orig_folder = windows_asr.folder
    monkeypatch.setattr(windows_asr, "folder", lambda s: root if s == spec else orig_folder(s))
    return root, patched


def _fake_sherpa(monkeypatch, created):
    class FakeStream:
        def __init__(self):
            self.result = types.SimpleNamespace(text="language Chinese<asr_text>你好")

        def accept_waveform(self, rate, samples):
            self.rate = rate
            self.samples = samples

    class FakeRecognizer:
        @classmethod
        def from_qwen3_asr(cls, **kwargs):
            inst = cls()
            created.append(kwargs)
            return inst

        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            pass

    mod = types.ModuleType("sherpa_onnx")
    mod.OfflineRecognizer = FakeRecognizer
    monkeypatch.setitem(sys.modules, "sherpa_onnx", mod)


def test_qwen_recognizer_reuses_cache_and_invalidates_on_change(monkeypatch, tmp_path):
    created = []
    _fake_sherpa(monkeypatch, created)
    small_root, _ = _install_fake_model(monkeypatch, tmp_path, windows_asr.SMALL)
    _install_fake_model(monkeypatch, tmp_path, windows_asr.LARGE)

    pcm = b"\x00\x00" * 1600
    assert asyncio.run(windows_asr.recognizer(windows_asr.SMALL).transcribe(pcm, 24000)) == "你好"
    assert asyncio.run(windows_asr.recognizer(windows_asr.SMALL).transcribe(pcm, 24000)) == "你好"
    assert len(created) == 1

    # Odd-length PCM must not raise ValueError.
    assert asyncio.run(windows_asr.recognizer(windows_asr.SMALL).transcribe(pcm + b"\x01", 24000)) == "你好"
    assert asyncio.run(windows_asr.recognizer(windows_asr.SMALL).transcribe(b"\x01", 24000)) == ""
    assert len(created) == 1

    # Switching model reloads once; removing model invalidates the cached recognizer.
    assert asyncio.run(windows_asr.recognizer(windows_asr.LARGE).transcribe(pcm, 24000)) == "你好"
    assert len(created) == 2

    target = small_root / "conv_frontend.onnx"
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert asyncio.run(windows_asr.recognizer(windows_asr.SMALL).transcribe(pcm, 24000)) == "你好"
    assert len(created) == 3

    target.unlink()
    with pytest.raises(windows_asr.ModelError):
        asyncio.run(windows_asr.recognizer(windows_asr.SMALL).transcribe(pcm, 24000))


def test_install_falls_back_to_mirror_and_respects_https_hf_endpoint(monkeypatch, tmp_path):
    import httpx

    payload = b"qwen3-asr-test-payload"
    digest = hashlib.sha256(payload).hexdigest()
    repo = "example/qwen3-asr-test/resolve/rev1"
    patched_models = {windows_asr.SMALL: (repo, {"conv_frontend.onnx": (len(payload), digest)})}
    root = tmp_path / "install-mirror"
    monkeypatch.setattr(windows_asr, "MODELS", patched_models)
    monkeypatch.setattr(windows_asr, "folder", lambda spec: root)
    monkeypatch.setattr(windows_asr.time, "sleep", lambda _: None)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("FREEFALL_HF_ENDPOINT", raising=False)
    monkeypatch.delenv("STARDIVE_BLURT_ASR", raising=False)

    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.host == "huggingface.co":
            raise httpx.ConnectTimeout("primary unreachable", request=request)
        if request.url.host == "hf-mirror.com":
            return httpx.Response(
                206,
                content=payload,
                headers={"content-range": f"bytes 0-{len(payload) - 1}/{len(payload)}"},
            )
        raise AssertionError(f"unexpected host: {request.url}")

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: orig_client(transport=transport, **kw))

    progress_events = []
    windows_asr.install(windows_asr.SMALL, lambda d, t: progress_events.append((d, t)))
    assert (root / "conv_frontend.onnx").read_bytes() == payload
    assert any("huggingface.co" in u for u in seen_urls)
    assert any("hf-mirror.com" in u for u in seen_urls)
    assert progress_events[-1] == (len(payload), len(payload))

    # Non-HTTPS HF_ENDPOINT must be ignored; valid HTTPS override comes first.
    monkeypatch.setenv("HF_ENDPOINT", "http://evil.example")
    assert windows_asr._download_hosts() == windows_asr.DOWNLOAD_HOSTS
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/hf/")
    assert windows_asr._download_hosts() == ("https://mirror.example/hf", *windows_asr.DOWNLOAD_HOSTS)
