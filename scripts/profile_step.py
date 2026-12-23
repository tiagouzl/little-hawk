#!/usr/bin/env python3
"""profile_step.py - breakdown do passo ESTACIONARIO real do engine (somente leitura).

Instrumenta os metodos reais de LlamaLayer durante engine.step() (cache cheio,
n_ctx > max_cap) e, depois, decompõe o ramo estacionario de _attend na camada 0.
Uso (raiz do repo):  LITTLE_HAWK_JIT=0|1 ./venv/bin/python scripts/profile_step.py [pesos.npz] [N]
"""
import math
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from engine import jit_kernels as jk
from engine.engine import MultiLayerEngine
from engine.transformer import LlamaLayer

WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else "smollm2_135m_instruct_weights.npz"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
CEIL = float(os.environ.get("CEIL_GBS", "20"))


def mhz():
    try:
        v = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
        return sum(v) / len(v)
    except Exception:
        return float("nan")


eng = MultiLayerEngine(init_weights=False, d_model=576, n_heads=9, n_layers=30, sink_size=4, window_size=508, vocab_size=49152)
eng.load_weights(WEIGHTS)
print(f"numba={jk.HAS_NUMBA} camadas={eng.n_layers} slots={eng.max_cap} MHz(inicio)={mhz():.0f}")

acc = {}


def wrap(name):
    orig = getattr(LlamaLayer, name)

    def f(self, *a, **k):
        t = time.perf_counter()
        r = orig(self, *a, **k)
        acc[name] = acc.get(name, 0.0) + time.perf_counter() - t
        return r

    setattr(LlamaLayer, name, f)


for n in ("_project_qkv", "_write_cache", "_compute_context", "_attend", "ffn"):
    wrap(n)

rng = np.random.default_rng(0)
ids = rng.integers(10, 40000, eng.max_cap).tolist()
lg, caches, wp, _ = eng.prefill(ids)
n_ctx, tok = eng.max_cap, int(np.argmax(lg[0]))
for _ in range(3):
    n_ctx += 1
    lg, caches, wp, _ = eng.step(tok, caches, wp, n_ctx)
    tok = int(np.argmax(lg[0]))
acc.clear()
t0 = time.perf_counter()
for _ in range(N):
    n_ctx += 1
    lg, caches, wp, _ = eng.step(tok, caches, wp, n_ctx)
    tok = int(np.argmax(lg[0]))
total = (time.perf_counter() - t0) / N * 1e3

Ls = eng.layers
nb = {
    "_project_qkv": sum(l.W_q.nbytes + l.W_k.nbytes + l.W_v.nbytes for l in Ls),
    "_attend": sum(l.W_o.nbytes for l in Ls) + sum(k.nbytes + v.nbytes for k, v in caches),
    "ffn": sum(l.gate.nbytes + l.up.nbytes + l.down.nbytes for l in Ls),
}
rest_b = eng.W_lm_t.nbytes
print(f"\nPASSO ESTACIONARIO: {total:.1f} ms/token  (ideal de banda a {CEIL:.0f} GB/s: coluna 'ideal')")
print(f"{'componente':<18}{'ms/token':>10}{'%':>6}{'ideal ms':>10}{'x ideal':>9}")
tot_acc = 0.0
for n in ("_project_qkv", "_write_cache", "_compute_context", "_attend", "ffn"):
    ms = acc.get(n, 0.0) / N * 1e3
    tot_acc += ms
    ideal = nb.get(n, 0) / (CEIL * 1e9) * 1e3
    xi = f"{ms / ideal:>8.1f}x" if ideal else f"{'-':>9}"
    print(f"{n:<18}{ms:>10.1f}{ms / total * 100:>5.0f}%{ideal:>10.1f}{xi}")
r = total - tot_acc
ideal = rest_b / (CEIL * 1e9) * 1e3
print(f"{'resto*':<18}{r:>10.1f}{r / total * 100:>5.0f}%{ideal:>10.1f}{r / ideal:>8.1f}x   *lm_head+norm+embed+loop Python")

# --- decomposicao fina do ramo estacionario de _attend (camada 0) ---
layer, (kc, vc) = eng.layers[0], caches[0]
x = rng.normal(0, 0.5, (1, 1, eng.d_model)).astype(np.float32)
q, k, v = LlamaLayer._project_qkv(layer, x)
ctx, pos_ctx, pos_q = LlamaLayer._compute_context(layer, n_ctx, wp, eng.S, eng.W, eng.max_cap, eng.wbi, eng.si, None)
rc, rs = eng._rope_cos, eng._rope_sin
fine = {}


def T(name, t):
    fine[name] = fine.get(name, 0.0) + time.perf_counter() - t


R = 300
for _ in range(R):
    t = time.perf_counter()
    pbs = np.empty(ctx.size, dtype=np.int64)
    pbs[ctx] = pos_ctx
    ck, sk = rc[pbs], rs[pbs]
    T("a pos_by_slot+gather cos/sin", t)
    t = time.perf_counter()
    qr = jk._rope_apply(q, rc[pos_q], rs[pos_q])
    T("b rope q", t)
    t = time.perf_counter()
    kr = jk._rope_apply(kc, ck, sk)
    T("c rope K (cache inteiro)", t)
    t = time.perf_counter()
    sc = (qr @ kr.transpose(0, 1, 3, 2)) / math.sqrt(layer.d_k)
    T("d scores QK^T", t)
    t = time.perf_counter()
    sc = sc - sc.max(axis=-1, keepdims=True)
    at = np.exp(sc)
    at /= at.sum(axis=-1, keepdims=True)
    T("e softmax", t)
    t = time.perf_counter()
    o = (at @ vc).transpose(0, 2, 1, 3).reshape(1, 1, eng.d_model) @ layer.W_o
    T("f @V + W_o", t)
    t = time.perf_counter()
    at2 = at[..., ctx]
    T("g reorder at[...,ctx]", t)
print("\nCAMADA 0, _attend estacionario (us/chamada):")
s = sum(fine.values()) / R * 1e6
for n, secs in fine.items():
    us = secs / R * 1e6
    print(f"  {n:<32}{us:>8.0f} us{us / s * 100:>6.0f}%")
print(f"  soma = {s:.0f} us ({s * 30 / 1e3:.1f} ms nas 30 camadas)   MHz(fim)={mhz():.0f}")
