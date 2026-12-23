"""Testes da API FastAPI em modo demo (sem pesos reais)."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
DEMO_WEIGHTS = "/nonexistent/little_hawk_weights.npz"
os.environ["LITTLE_HAWK_WEIGHTS"] = DEMO_WEIGHTS
# Pisa o modo do engine na suíte: demo NumPy FIFO, determinístico mesmo em
# ambiente com LITTLE_HAWK_ONNX/LITTLE_HAWK_EVICTION exportados.
os.environ["LITTLE_HAWK_EVICTION"] = "fifo"
os.environ["LITTLE_HAWK_ONNX"] = "0"

from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.server as api
from engine import get_engine
from engine.engine import MultiLayerEngine


@pytest.fixture(scope="module")
def client():
    # Fixa também o valor importado pelo módulo: evita que um ambiente de
    # execução ou outro teste faça a suíte carregar pesos reais no lifespan.
    api.DEFAULT_WEIGHTS = DEMO_WEIGHTS
    api._hawk = None
    api._tok = None
    api.load_model(DEMO_WEIGHTS)  # força modo demo
    # O extra de desenvolvimento fixa httpx<0.28 para manter compatibilidade
    # com o TestClient/Starlette usado pelo projeto.
    yield TestClient(api.app)


def test_health_demo(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["mode"] == "demo"
    assert body["max_context_tokens"] == 32


def _small_engine(**kwargs):
    return MultiLayerEngine(d_model=32, n_heads=2, n_layers=1, sink_size=2, window_size=4, vocab_size=16, **kwargs)


def test_needs_serial_generation_fifo_is_thread_safe():
    assert api._needs_serial_generation(_small_engine()) is False


def test_needs_serial_generation_nexus_is_serialized():
    assert api._needs_serial_generation(_small_engine(eviction="nexus")) is True
    assert api._needs_serial_generation(_small_engine(eviction="nexus-salience")) is True


def test_needs_serial_generation_unknown_engine_is_serialized():
    assert api._needs_serial_generation(object()) is True


def test_get_engine_accepts_npz_path_without_onnx():
    eng = get_engine(
        npz_path="nao_existe.npz", d_model=32, n_heads=2, n_layers=1, sink_size=2, window_size=4, vocab_size=16
    )
    assert isinstance(eng, MultiLayerEngine)


def test_health_reports_effective_eviction_and_serialization(client):
    body = client.get("/health").json()
    assert body["eviction"] == "fifo"
    assert body["serialized"] is False


def test_health_reports_serialized_for_nexus(client, monkeypatch):
    fake_hawk = SimpleNamespace(engine=_small_engine(eviction="nexus"), generate=lambda *a, **k: None)
    monkeypatch.setattr(api, "_hawk", fake_hawk)
    body = client.get("/health").json()
    assert body["eviction"] == "nexus"
    assert body["serialized"] is True


def test_load_model_passes_weights_path_as_npz_path(tmp_path, monkeypatch):
    npz = tmp_path / "custom_weights.npz"
    npz.write_bytes(b"fake")
    meta = tmp_path / "custom_weights_meta.json"
    meta.write_text(
        json.dumps(
            {
                "donor": "X/Y",
                "d_model": 32,
                "n_heads": 2,
                "n_layers": 1,
                "vocab_size": 16,
                "vocab": {"<unk>": 0, "a": 1},
                "bos_id": 0,
                "eos_id": 1,
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    class _FakeEngine:
        S = W = 0
        max_cap = 0

        def load_weights(self, path):
            captured["loaded"] = path

    def _fake_get_engine(**kwargs):
        captured.update(kwargs)
        return _FakeEngine()

    monkeypatch.setattr(api, "_hawk", None)
    monkeypatch.setattr(api, "_tok", None)
    monkeypatch.setattr(api, "get_engine", _fake_get_engine)
    monkeypatch.setattr(api, "is_onnx_enabled", lambda: False)
    api.load_model(str(npz))
    assert captured["npz_path"] == str(npz)
    assert captured["loaded"] == str(npz)
    assert captured["window_size"] == api.WINDOW_SIZE
    assert captured["sink_size"] == api.SINK_SIZE


def test_generate_requires_prompt(client):
    r = client.post("/generate", json={"prompt": "", "max_tokens": 4})
    assert r.status_code == 400


def test_generate_sse_stream(client):
    with client.stream("POST", "/generate", json={"prompt": "memória", "max_tokens": 5}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        tokens, done = [], False
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[len("data: ") :])
            if payload.get("token") == "[DONE]":
                done = True
                break
            tokens.append(payload["token"])
        assert done
        assert len(tokens) <= 6  # 5 gerados + possível flush final


def test_concurrent_requests_within_limit(client):
    import threading
    import time

    responses = []

    def make_request():
        r = client.post("/generate", json={"prompt": "teste", "max_tokens": 3})
        responses.append(r)

    t1 = threading.Thread(target=make_request)
    t2 = threading.Thread(target=make_request)

    t1.start()
    t2.start()

    t1.join()
    t2.join()

    assert len(responses) == 2
    for r in responses:
        assert r.status_code == 200
        # In demo mode, it should be SSE stream
        assert r.headers["content-type"].startswith("text/event-stream")


def test_semaphore_reported_in_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "max_concurrency" in body
    assert "timeout_secs" in body


def test_generate_respects_max_tokens_limit(client):
    with client.stream("POST", "/generate", json={"prompt": "memória", "max_tokens": 2}) as resp:
        assert resp.status_code == 200
        tokens, done = [], False
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[len("data: ") :])
            if payload.get("token") == "[DONE]":
                done = True
                break
            tokens.append(payload["token"])
        assert done
        assert len(tokens) <= 3
