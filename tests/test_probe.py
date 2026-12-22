"""Testes de concorrência, contexto e exportação das sondas de telemetria."""

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from engine import probe


@pytest.fixture(autouse=True)
def isolated_probe(monkeypatch):
    was_enabled = probe.ON
    probe.reset()
    probe.configure(ring=10000)
    monkeypatch.setattr(probe, "ON", True)
    yield
    probe.reset()
    probe.configure(ring=50000)
    probe.ON = was_enabled


def test_nested_causes_and_hierarchical_filtering():
    with probe.cause("req-1"):
        probe.emit("request.start")
        with probe.cause("decode"):
            probe.emit("token")
    with probe.cause("req-10"):
        probe.emit("request.start")

    assert [event["tag"] for event in probe.events(cause="req-1")] == [
        "request.start",
        "token",
    ]
    assert len(probe.events(cause="req-10")) == 1


def test_bind_propagates_context_to_worker_thread():
    with probe.cause("req-bound"):
        task = probe.bind(lambda: probe.emit("worker.event"))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(task).result(timeout=2)

    events = probe.events(tag="worker.event")
    assert len(events) == 1
    assert events[0]["cause"] == "req-bound"


def test_subscriber_failure_is_recorded_without_breaking_emitter():
    received = []

    def broken_sink(_event):
        raise RuntimeError("sink failed")

    unsubscribe = probe.subscribe(broken_sink, tag="engine.")
    probe.subscribe(received.append, tag="engine.")
    try:
        probe.emit("engine.step", step=1)
    finally:
        unsubscribe()

    assert received[0]["step"] == 1
    errors = probe.events(tag="probe.sink_error")
    assert len(errors) == 1
    assert errors[0]["on"] == "engine.step"


def test_concurrent_emit_and_snapshot_are_safe():
    worker_count = 8
    events_per_worker = 300

    def emit_many(worker):
        for index in range(events_per_worker):
            probe.emit("concurrent.event", worker=worker, index=index)

    with ThreadPoolExecutor(max_workers=worker_count + 1) as pool:
        writers = [pool.submit(emit_many, worker) for worker in range(worker_count)]
        while not all(writer.done() for writer in writers):
            probe.events(tag="concurrent.")
        for writer in writers:
            writer.result(timeout=5)

    events = probe.events(tag="concurrent.")
    assert len(events) == worker_count * events_per_worker


def test_summary_and_jsonl_export(tmp_path):
    with probe.span("decode.step", layer=0):
        pass

    summary = probe.summary(tag="decode.")
    assert summary["decode.step"]["n"] == 1
    assert summary["decode.step"]["total_ms"] >= 0

    output = tmp_path / "probe.jsonl"
    assert probe.dump_jsonl(str(output), tag="decode.") == 1
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["tag"] == "decode.step"


def test_disable_suppresses_new_events(monkeypatch):
    probe.disable()
    probe.emit("disabled.event")
    assert probe.events(tag="disabled.") == []
