#!/usr/bin/env python3
"""roofline_npz.py - roofline do decode do Little Hawk a partir do .npz (somente leitura).

Companheiro de roofline_bench.py: le so os headers do .npz (nao carrega pesos),
conta os bytes lidos por token como o engine realmente le (K/V expandidos de GQA,
embed fora, lm_head inteiro) e compara com o teto de banda medido (1 thread BLAS).

Uso (raiz do repo):
  ./venv/bin/python scripts/roofline_npz.py --npz smollm2_135m_instruct_weights.npz \
      --n-kv 3 --observed-ms 109.9 165.7
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roofline_bench import measure_bandwidth  # noqa: E402


def npz_shapes(path):
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            with zf.open(name) as f:
                ver = np.lib.format.read_magic(f)
                rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
                shape = rd(f)[0]
            out[name[:-4]] = shape
    return out


def numel(shape):
    return int(np.prod(shape)) if shape else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n-kv", type=int, required=True, help="cabecas KV originais (GQA)")
    ap.add_argument("--kv-slots", type=int, default=512)
    ap.add_argument("--observed-ms", type=float, nargs="*", default=[])
    ap.add_argument("--size-mb", type=int, default=384)
    ap.add_argument("--ceiling-gbs", type=float)
    a = ap.parse_args()
    rb = 4  # o engine converte tudo para float32
    sh = npz_shapes(a.npz)
    meta = np.load(a.npz, allow_pickle=False)
    L, H, d = int(meta["_meta_n_layers"]), int(meta["_meta_n_heads"]), int(meta["_meta_d_model"])
    dk = d // H
    t = {"qo": 0, "kv_w": 0, "mlp": 0, "outros": 0}
    for k, v in sh.items():
        if not k.startswith("L") or "_" not in k:
            continue
        s, b = k.split("_", 1)[1], numel(v) * rb
        if s in ("W_q", "W_o"):
            t["qo"] += b
        elif s in ("W_k", "W_v"):
            t["kv_w"] += b
        elif s in ("gate", "up", "down"):
            t["mlp"] += b
        else:
            t["outros"] += b
    head = numel(sh["lm_head"]) * rb
    kv = L * 2 * H * a.kv_slots * dk * rb
    if a.ceiling_gbs:
        bw = a.ceiling_gbs
    else:
        r = measure_bandwidth(a.size_mb, 12)
        bw = r["median_gbs"]
        print(f"banda 1 thread (GEMV {r['size_mb']} MB): mediana {bw:.2f} | melhor {r['best_gbs']:.2f} | pior {r['worst_gbs']:.2f} GB/s")
    r_kv = a.n_kv / H
    scen = {
        "atual (K/V expandidos)": (t["qo"] + t["kv_w"] + t["mlp"] + t["outros"] + head, kv),
        f"GQA nativo (n_kv={a.n_kv})": (t["qo"] + t["kv_w"] * r_kv + t["mlp"] + t["outros"] + head, kv * r_kv),
    }
    print(f"\nL={L} H={H} d={d} d_k={dk}  | lm_head {head/1e6:.1f} MB | camadas {(t['qo']+t['kv_w']+t['mlp'])/1e6:.1f} MB")
    for name, (w, kvb) in scen.items():
        tot = w + kvb
        ms = tot / (bw * 1e9) * 1e3
        print(f"\n== {name}: pesos {w/1e6:.1f} + KV {kvb/1e6:.1f} = {tot/1e6:.1f} MB/token -> teto {ms:.1f} ms ({1000/ms:.1f} tok/s)")
        for o in a.observed_ms:
            print(f"   observado {o:.1f} ms -> utilizacao {ms/o*100:.0f}%")
        for B in (2, 4):
            print(f"   batch={B}: teto agregado {B*tot/(w+B*kvb):.2f}x (so por bytes)")


if __name__ == "__main__":
    main()
