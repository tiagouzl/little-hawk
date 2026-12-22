"""Testes de propagação de trace e cancelamento cooperativo na API."""

import asyncio
import os
from pathlib import Path
import queue
import threading
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["LITTLE_HAWK_WEIGHTS"] = "/nonexistent/little_hawk_weights.npz"
os.environ["LITTLE_HAWK_EVICTION"] = "fifo"
os.environ["LITTLE_HAWK_ONNX"] = "0"

import api.server as api
from engine import probe


def test_blocking_stream_attaches_all_events_to_request_cause(monkeypatch):
    monkeypatch.setattr(probe, "ON", True)
    probe.reset()

    def fake_generate(_prompt, sampling_config, telemetry, on_token):
        probe.emit("engine.fake_step")
        on_token("hello", 0, {})

    monkeypatch.setattr(
        api,
        "_hawk",
        SimpleNamespace(engine=object(), generate=fake_generate),
    )
    monkeypatch.setattr(api, "_needs_serial_generation", lambda _engine: False)

    output = queue.Queue()
    api._blocking_stream(
        "prompt",
        1,
        0.7,
        10,
        0.9,
        1.0,
        output,
        threading.Event(),
        cause_id="req-test-42",
    )

    assert output.get_nowait() == "hello"
    assert output.get_nowait() is None
    request_events = probe.events(cause="req-test-42")
    assert {event["tag"] for event in request_events} >= {
        "req.generate.start",
        "engine.fake_step",
        "req.generate.end",
    }
    assert all(event["cause"] == "req-test-42" for event in request_events)


def test_cancelled_request_does_not_enqueue_another_token(monkeypatch):
    monkeypatch.setattr(probe, "ON", True)
    probe.reset()

    def fake_generate(_prompt, sampling_config, telemetry, on_token):
        on_token("must-not-be-enqueued", 0, {})

    monkeypatch.setattr(
        api,
        "_hawk",
        SimpleNamespace(engine=object(), generate=fake_generate),
    )
    monkeypatch.setattr(api, "_needs_serial_generation", lambda _engine: False)

    output = queue.Queue()
    cancel = threading.Event()
    cancel.set()
    api._blocking_stream(
        "prompt",
        1,
        0.7,
        10,
        0.9,
        1.0,
        output,
        cancel,
        cause_id="req-cancelled",
    )

    assert output.get_nowait() is None
    assert output.empty()
    ended = probe.events(tag="req.generate.end", cause="req-cancelled")
    assert len(ended) == 1
    assert ended[0]["cancelled"] is True
    assert ended[0]["tokens"] == 0


def test_stream_sse_passes_request_id_to_worker(monkeypatch):
    captured = {}
    monkeypatch.setattr(api, "_gen_semaphore", None)

    def fake_blocking_stream(
        prompt,
        max_tokens,
        temperature,
        top_k,
        top_p,
        rep_penalty,
        out_q,
        cancel,
        min_p=0.0,
        cause_id="",
    ):
        captured["cause_id"] = cause_id
        out_q.put(None)

    monkeypatch.setattr(api, "_blocking_stream", fake_blocking_stream)

    async def collect():
        return [chunk async for chunk in api._stream_sse("prompt", 1, 0.7, 10, 0.9, 1.0)]

    chunks = asyncio.run(collect())

    assert captured["cause_id"].startswith("req-")
    assert chunks == [api._DONE]


def test_stream_close_yields_event_loop_while_worker_finishes(monkeypatch):
    import time

    monkeypatch.setattr(api, "_gen_semaphore", None)

    def slow_worker(
        prompt,
        max_tokens,
        temperature,
        top_k,
        top_p,
        rep_penalty,
        out_q,
        cancel,
        min_p=0.0,
        cause_id="",
    ):
        out_q.put("first")
        time.sleep(0.15)
        out_q.put(None)

    monkeypatch.setattr(api, "_blocking_stream", slow_worker)

    async def exercise_close():
        stream = api._stream_sse("prompt", 1, 0.7, 10, 0.9, 1.0)
        first = await stream.__anext__()
        assert '"token": "first"' in first

        closing = asyncio.create_task(stream.aclose())
        ticks = 0
        while not closing.done():
            ticks += 1
            await asyncio.sleep(0.01)
        await closing
        return ticks

    ticks = asyncio.run(exercise_close())
    assert ticks >= 3
