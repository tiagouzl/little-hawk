"""engine/probe.py - sondas de estado de primeira classe para o Little Hawk.

Só stdlib. Desligado por padrão; ligue com LITTLE_HAWK_PROBE=1 ou probe.enable().
Cada evento é um dict (tag, t_ns, cause + estado) e herda uma "causa" (cause id)
do contexto, como um trace id leve.

    from engine import probe
    if probe.ON:                                   # guarda barata nos pontos quentes
        probe.emit("step", n_ctx=n_ctx)
    with probe.span("layer.attend", layer=i): ...  # registra dur_ns
    with probe.cause(f"req-{rid}"): ...            # eventos herdam a causa (aninha com "/")
    unsub = probe.subscribe(fn, tag="evict.")      # callback síncrono; unsub() remove
    probe.events(tag="layer."); probe.summary(); probe.dump_jsonl("probe.jsonl")
    pool.submit(probe.bind(fn), ...)               # propaga a causa para threads do pool

Sem `with` (código que não pode reindentar): tok = probe.push_cause(name) ... probe.pop_cause(tok)
na MESMA thread/contexto. `probe.now()` é o relógio dos eventos (perf_counter_ns).

Regras: eventos carregam formas, ids e tempos, nunca texto de prompt/saída.
Assinantes rodam na thread do decode, então precisam ser baratos; o erro de
assinante nunca derruba o decode (vira o evento "probe.sink_error").
"""

from __future__ import annotations

import contextvars
import itertools
import json
import os
import threading
import time
from collections import deque
from contextlib import contextmanager

ON = os.environ.get("LITTLE_HAWK_PROBE", "") not in ("", "0")
_RING: deque = deque(maxlen=int(os.environ.get("LITTLE_HAWK_PROBE_RING", "50000")))
_SUBS: list = []  # copy-on-write: emit itera sobre o objeto lista sem lock
_LOCK = threading.Lock()
_RING_LOCK = threading.Lock()
_CAUSE = contextvars.ContextVar("lh_probe_cause", default="")
_IDS = itertools.count(1)

now = time.perf_counter_ns


def enable() -> None:
    global ON
    ON = True


def disable() -> None:
    global ON
    ON = False


def clear() -> None:
    with _RING_LOCK:
        _RING.clear()


def reset() -> None:
    """Limpa o ring e remove todos os assinantes (útil em testes)."""
    global _SUBS
    clear()
    with _LOCK:
        _SUBS = []


def configure(ring: int | None = None) -> None:
    global _RING
    if ring is not None:
        with _RING_LOCK:
            _RING = deque(_RING, maxlen=ring)


def emit(tag: str, **state) -> None:
    if not ON:
        return
    ev = {"tag": tag, "t_ns": time.perf_counter_ns(), "cause": _CAUSE.get(), **state}
    with _RING_LOCK:
        _RING.append(ev)
    for prefix, where, fn in _SUBS:
        if tag.startswith(prefix):
            try:
                if where is None or where(ev):
                    fn(ev)
            except Exception as e:  # Assinante não derruba o decode.
                with _RING_LOCK:
                    _RING.append(
                        {"tag": "probe.sink_error", "t_ns": ev["t_ns"], "cause": ev["cause"], "on": tag, "err": repr(e)}
                    )


class _Span:
    __slots__ = ("state", "t0", "tag")

    def __init__(self, tag, state):
        self.tag, self.state, self.t0 = tag, state, 0

    def __enter__(self):
        self.t0 = time.perf_counter_ns()
        return self

    def __exit__(self, et, ev, tb):
        extra = {"err": et.__name__} if et is not None else {}
        emit(self.tag, dur_ns=time.perf_counter_ns() - self.t0, **self.state, **extra)
        return False


class _Noop:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_NOOP = _Noop()


def span(tag: str, **state):
    """Mede um bloco. Desligado, devolve um no-op compartilhado (sem alocar span)."""
    return _Span(tag, state) if ON else _NOOP


def push_cause(name: str | None = None):
    """Entra numa causa (aninhada com '/'); devolva o token a pop_cause no mesmo contexto."""
    parent = _CAUSE.get()
    cid = (parent + "/" if parent else "") + (name or f"c{next(_IDS)}")
    return _CAUSE.set(cid)


def pop_cause(token) -> None:
    _CAUSE.reset(token)


@contextmanager
def cause(name: str | None = None):
    tok = push_cause(name)
    try:
        yield _CAUSE.get()
    finally:
        pop_cause(tok)


def bind(fn):
    """Captura o contexto atual (inclui a causa). Chame uma vez por submissão."""
    ctx = contextvars.copy_context()

    def run(*a, **k):
        return ctx.run(fn, *a, **k)

    return run


def subscribe(fn, tag: str = "", where=None):
    """Registra fn(ev) para eventos cuja tag começa com `tag` (e where(ev) verdadeiro)."""
    global _SUBS
    entry = (tag, where, fn)
    with _LOCK:
        _SUBS = _SUBS + [entry]

    def unsubscribe() -> None:
        global _SUBS
        with _LOCK:
            _SUBS = [s for s in _SUBS if s is not entry]

    return unsubscribe


def events(tag: str = "", cause: str = "") -> list:
    """Retorna snapshot consistente; filtro de causa respeita limites hierárquicos."""
    with _RING_LOCK:
        snapshot = list(_RING)
    return [
        e
        for e in snapshot
        if e["tag"].startswith(tag) and (not cause or e["cause"] == cause or e["cause"].startswith(cause + "/"))
    ]


def _snapshot_events() -> list:
    with _RING_LOCK:
        return list(_RING)


def summary(tag: str = "") -> dict:
    groups: dict = {}
    for ev in _snapshot_events():
        d = ev.get("dur_ns")
        if d is not None and ev["tag"].startswith(tag):
            groups.setdefault(ev["tag"], []).append(d)
    out = {}
    for t, v in groups.items():
        v.sort()
        n = len(v)
        out[t] = {
            "n": n,
            "mean_us": sum(v) / n / 1e3,
            "p50_us": v[n // 2] / 1e3,
            "p95_us": v[int(0.95 * (n - 1))] / 1e3,
            "total_ms": sum(v) / 1e6,
        }
    return out


def dump_jsonl(path: str, tag: str = "", cause: str = "") -> int:
    evs = events(tag, cause)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, default=repr) + "\n" for e in evs)
    return len(evs)
