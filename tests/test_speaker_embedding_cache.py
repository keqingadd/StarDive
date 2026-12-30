"""Offline regression tests for SpeakerEncoder ONNX extractor caching and tamper invalidation."""

from __future__ import annotations

import hashlib
import os
import sys
import types

import pytest

np = pytest.importorskip("numpy")

from freefall.audio import speaker_embedding as emb  # noqa: E402
from freefall.audio.speaker_embedding import SpeakerEncoder, SpeakerModelUnavailableError  # noqa: E402

OWNER = np.eye(192, dtype=np.float32)[0]
SECOND = (b"\x00\x20" * 320) * 50


def _install_fake_speaker_model(monkeypatch, tmp_path, payload=b"fake-eres2netv2-onnx"):
    directory = emb.model_dir(tmp_path)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / emb.SPEAKER
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    _, upstream = emb.MODELS[emb.SPEAKER]
    monkeypatch.setitem(emb.MODELS, emb.SPEAKER, (digest, upstream))
    return path


def _install_fake_sherpa(monkeypatch, created):
    class FakeConfig:
        def __init__(self, model, num_threads=2):
            self.model = model
            self.num_threads = num_threads

    class FakeStream:
        def accept_waveform(self, sample_rate, waveform):
            self.sample_rate = sample_rate
            self.waveform = waveform

        def input_finished(self):
            pass

    class FakeExtractor:
        def __init__(self, config):
            self.config = config
            created.append(config.model)

        def create_stream(self):
            return FakeStream()

        def is_ready(self, stream):
            return True

        def compute(self, stream):
            return OWNER * 2.0

    mod = types.ModuleType("sherpa_onnx")
    mod.SpeakerEmbeddingExtractorConfig = FakeConfig
    mod.SpeakerEmbeddingExtractor = FakeExtractor
    monkeypatch.setitem(sys.modules, "sherpa_onnx", mod)


def test_speaker_encoder_reuses_extractor_across_instances_and_invalidates_on_change(monkeypatch, tmp_path):
    created: list[str] = []
    _install_fake_sherpa(monkeypatch, created)
    path = _install_fake_speaker_model(monkeypatch, tmp_path)

    hash_calls = 0
    orig_checked = emb.checked

    def counting_checked(root, name):
        nonlocal hash_calls
        hash_calls += 1
        return orig_checked(root, name)

    monkeypatch.setattr(emb, "checked", counting_checked)

    # Separate SpeakerEncoder instances (like per-utterance _windows_speaker_encoder) reuse the ONNX session.
    v1 = SpeakerEncoder(tmp_path).extract_16k(SECOND)
    v2 = SpeakerEncoder(tmp_path).extract_16k(SECOND)
    np.testing.assert_array_equal(v1, OWNER)
    np.testing.assert_array_equal(v2, OWNER)
    assert len(created) == 1
    assert hash_calls == 1

    # Touching the model mtime triggers re-verification and reload once.
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    v3 = SpeakerEncoder(tmp_path).extract_16k(SECOND)
    np.testing.assert_array_equal(v3, OWNER)
    assert len(created) == 2
    assert hash_calls == 2

    # Tampering with the model on disk must invalidate the cached extractor and fail closed.
    path.write_bytes(b"tampered-bytes")
    with pytest.raises(SpeakerModelUnavailableError, match="SHA-256"):
        SpeakerEncoder(tmp_path).extract_16k(SECOND)

    # Restoring valid bytes reloads cleanly, and deleting the file fails closed.
    path.write_bytes(b"fake-eres2netv2-onnx")
    assert SpeakerEncoder(tmp_path).extract_16k(SECOND) is not None
    assert len(created) == 3

    path.unlink()
    with pytest.raises(SpeakerModelUnavailableError):
        SpeakerEncoder(tmp_path).extract_16k(SECOND)
