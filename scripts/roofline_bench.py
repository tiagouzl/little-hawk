#!/usr/bin/env python3
"""roofline_bench.py - o decode é limitado por banda de memória?

Só depende de NumPy (leitura de safetensors feita à mão; também suporta
checkpoints .npz do Little Hawk).

Modelo: tok/s_teto = banda_sustentada / bytes_lidos_por_token
        utilização = tok/s_observado / tok/s_teto

Uso típico (rode sem carga de fundo):
  python scripts/roofline_bench.py --model little_hawk_weights.npz --observed-tps 4.0
  python scripts/roofline_bench.py --model ~/models/smollm-135m --observed-tps 7.5
  python scripts/roofline_bench.py --threads-sweep 1,2,4,8        # banda vs threads BLAS
  python scripts/roofline_bench.py --model DIR --ceiling-gbs 11.8 --observed-tps 7.5

Limites conhecidos: o teto é idealizado (ignora overhead de kernel/Python e
leitura de ativações), e o GEMV sintético aproxima, mas não é, o decode real.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
    "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


# ---------------------------------------------------------------- banda ----
def measure_bandwidth(size_mb: int, reps: int, k: int = 2048) -> dict:
    """Banda sustentada de leitura via GEMV (W @ x) com W >> cache.

    O decode faz exatamente esse padrão: cada peso é lido uma vez por token.
    """
    import numpy as np

    m = max(1, (size_mb * 1024 * 1024) // (k * 4))
    w = np.ones((m, k), dtype=np.float32)
    x = np.ones(k, dtype=np.float32)
    y = np.empty(m, dtype=np.float32)
    np.dot(w, x, out=y)  # aquecimento (também força paginação)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        np.dot(w, x, out=y)
        times.append(time.perf_counter() - t0)
    gb = w.nbytes / 1e9
    return {
        "size_mb": round(w.nbytes / 1e6),
        "median_gbs": gb / statistics.median(times),
        "best_gbs": gb / min(times),
        "worst_gbs": gb / max(times),
        "times_ms": [round(t * 1000, 2) for t in times],
        "threads_env": {v: os.environ.get(v) for v in THREAD_VARS},
    }


def run_sweep(args) -> list[tuple[str, dict]]:
    rows = []
    for n in args.threads_sweep.split(","):
        env = os.environ.copy()
        for v in THREAD_VARS:
            env[v] = n.strip()
        cmd = [
            sys.executable, os.path.abspath(__file__), "--measure-only",
            "--size-mb", str(args.size_mb), "--reps", str(args.reps),
        ]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True,
                             check=True).stdout
        rows.append((n.strip(), json.loads(out)))
    return rows


# ------------------------------------------- safetensors & npz (Little Hawk) --
def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def collect_tensors(model: str) -> tuple[dict, dict, str]:
    """Retorna ({nome: numel}, config_dict, formato)."""
    if os.path.isfile(model) and model.endswith(".npz"):
        import numpy as np

        data = np.load(model, allow_pickle=False)
        tensors: dict[str, int] = {}
        meta: dict[str, float] = {}
        for k in data.files:
            if k.startswith("_meta_"):
                meta[k] = float(data[k].item())
            else:
                tensors[k] = int(data[k].size)
        d_model = int(meta.get("_meta_d_model", 0))
        n_heads = int(meta.get("_meta_n_heads", 0))
        n_layers = int(meta.get("_meta_n_layers", 0))
        cfg = {
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_heads,  # MultiLayerEngine expande KV para MHA
            "hidden_size": d_model,
            "head_dim": (d_model // n_heads) if (d_model and n_heads) else None,
        }
        return tensors, cfg, "npz"

    if os.path.isdir(model):
        files = sorted(glob.glob(os.path.join(model, "**", "*.safetensors"),
                                 recursive=True))
        cfg_path = os.path.join(model, "config.json")
    else:
        files = [model]
        cfg_path = os.path.join(os.path.dirname(model) or ".", "config.json")
    if not files:
        sys.exit(f"nenhum .safetensors ou .npz em {model}")
    tensors = {}
    for fp in files:
        for name, meta in read_header(fp).items():
            tensors[name] = math.prod(meta["shape"]) if meta["shape"] else 1
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    return tensors, cfg, "safetensors"


def bytes_per_token(tensors: dict, cfg: dict, rb: int, kv_slots: int, fmt: str) -> dict:
    """Bytes lidos por token de decode, no dtype de execução (rb bytes/peso)."""
    if fmt == "npz":
        embed = tensors.get("embed", 0)
        lm = tensors.get("lm_head", 0)
        layers = sum(n for k, n in tensors.items() if k.startswith("L") and "_" in k)
        norm_w = tensors.get("norm_w", 0)
        total_numel = sum(tensors.values())
        tied = lm == 0
        head_numel = embed if tied else lm
        other = max(total_numel - embed - lm - layers, 0)
        # No Little Hawk, embed lê 1 linha (desprezível); layers + lm_head + norm_w são lidos inteiros.
        weights_numel = layers + head_numel + other
        assert other == norm_w or other >= 0
    else:
        embed = sum(n for k, n in tensors.items()
                    if "embed_tokens" in k or k.endswith("wte.weight"))
        lm = sum(n for k, n in tensors.items() if k.startswith("lm_head"))
        layers = sum(n for k, n in tensors.items() if ".layers." in k or ".h." in k)
        total_numel = sum(tensors.values())
        # Embedding: o lookup lê 1 linha (desprezível). Se tied, a mesma matriz é
        # lida inteira como projeção de saída (lm_head).
        tied = lm == 0
        head_numel = embed if tied else lm
        other = total_numel - embed - lm - layers
        weights_numel = layers + head_numel + max(other, 0)

    kv_bytes = None
    if cfg:
        n_layers = cfg.get("num_hidden_layers")
        n_heads = cfg.get("num_attention_heads")
        n_kv = cfg.get("num_key_value_heads", n_heads)
        hidden = cfg.get("hidden_size")
        hd = cfg.get("head_dim") or (hidden // n_heads if hidden and n_heads else None)
        if all([n_layers, n_kv, hd]):
            kv_bytes = n_layers * 2 * n_kv * hd * kv_slots * rb
    return {
        "tied": tied,
        "weights_bytes": weights_numel * rb,
        "head_bytes": head_numel * rb,
        "layers_bytes": layers * rb,
        "kv_bytes": kv_bytes,
    }


# --------------------------------------------------------------- relatório --
def verdict(util: float) -> str:
    if util > 1.05:
        return (
            "ACIMA DE 100%: revise bytes/token ou o teto (cache, tied "
            "embeddings, dtype de execução)."
        )
    if util >= 0.70:
        return "memory-bound (>=70% do teto)."
    if util >= 0.40:
        return "parcialmente memory-bound (40-70%)."
    return (
        "<40% do teto: provável overhead (Python/NumPy, kernels pequenos), "
        "não banda."
    )  # faixas 70/40 vêm do guia da Arm; o rótulo <40 é nosso


def report(args, bw_gbs: float) -> None:
    tensors, cfg, fmt = collect_tensors(args.model)
    b = bytes_per_token(tensors, cfg, args.runtime_bytes, args.kv_slots, fmt)
    kv = b["kv_bytes"] or 0
    total = b["weights_bytes"] + kv
    roof = bw_gbs * 1e9 / total

    print(f"\n== bytes por token (formato: {fmt}, dtype de execução: {args.runtime_bytes} B/peso)")
    print(f"  pesos das camadas : {b['layers_bytes']/1e6:9.1f} MB")
    print(f"  cabeça de saída   : {b['head_bytes']/1e6:9.1f} MB "
          f"({'tied com embedding' if b['tied'] else 'lm_head separado'})")
    print(f"  pesos totais lidos: {b['weights_bytes']/1e6:9.1f} MB")
    if b["kv_bytes"] is None:
        print("  KV cache          : n/d (config.json ausente ou incompleto)")
    else:
        print(f"  KV cache ({args.kv_slots} slots): {kv/1e6:9.1f} MB")
    print(f"  TOTAL/token       : {total/1e6:9.1f} MB")

    print(f"\n== teto: {bw_gbs:.2f} GB/s / {total/1e9:.3f} GB = {roof:.2f} tok/s")

    obs = args.observed_tps
    if obs is None and args.observed_ms is not None:
        obs = 1000.0 / args.observed_ms
    if obs:
        util = obs / roof
        print(f"   observado: {obs:.2f} tok/s ({1000.0/obs:.1f} ms/tok) -> utilização {util*100:.0f}%")
        print(f"   leitura  : {verdict(util)}")
    else:
        print("   (passe --observed-tps ou --observed-ms para a utilização)")

    rb = args.runtime_bytes
    print("\n== previsões da roofline (limites superiores, a falsificar)")
    head = b["head_bytes"]
    new_total = total - head + head / rb  # lm_head em int8 (1 B/peso)
    print(f"  int8 só no lm_head : até {total/new_total:.2f}x no decode "
          f"(fração de bytes removida: {(head - head/rb)/total*100:.0f}%)")
    lin = b["layers_bytes"] + head
    new_total_all = total - lin + lin / rb
    print(f"  int8 em tudo linear: até {total/new_total_all:.2f}x "
          "(a precisão pode degradar; valide top-k)")
    w = b["weights_bytes"]
    for bs in (1, 2, 4):
        agg = bs * bw_gbs * 1e9 / (w + bs * kv)
        print(f"  batch={bs} (pesos lidos 1x por passo): teto agregado "
              f"{agg:.2f} tok/s ({agg/roof:.2f}x vs batch=1)")
    print("  Obs.: previsões ignoram overhead; o ganho real só vem se a "
          "utilização medida for alta.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", help="arquivo .safetensors, .npz ou diretório do modelo")
    ap.add_argument("--runtime-bytes", type=int, default=4,
                    help="bytes por peso na execução (fp32=4; default 4)")
    ap.add_argument("--kv-slots", type=int, default=512)
    ap.add_argument("--observed-tps", type=float)
    ap.add_argument("--observed-ms", type=float, help="ms por token (alternativa)")
    ap.add_argument("--size-mb", type=int, default=512,
                    help="tamanho do W do GEMV; deve ser >> LLC (default 512)")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--ceiling-gbs", type=float,
                    help="reusar um teto já medido (GB/s) e pular a medição")
    ap.add_argument("--threads-sweep", help="ex.: 1,2,4,8 (banda vs threads BLAS)")
    ap.add_argument("--measure-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.measure_only:
        print(json.dumps(measure_bandwidth(args.size_mb, args.reps)))
        return

    best_sweep = None
    if args.threads_sweep:
        rows = run_sweep(args)
        print("threads | mediana GB/s | melhor GB/s | pior GB/s")
        for n, r in rows:
            print(f"{n:>7} | {r['median_gbs']:12.2f} | {r['best_gbs']:11.2f} | {r['worst_gbs']:9.2f}")
        best_sweep = max(r["median_gbs"] for _, r in rows)
        if not args.model:
            return

    if args.ceiling_gbs:
        bw = args.ceiling_gbs
    elif best_sweep:
        bw = best_sweep
        print(f"\n(teto = maior mediana do sweep: {bw:.2f} GB/s)")
    else:
        r = measure_bandwidth(args.size_mb, args.reps)
        bw = r["median_gbs"]
        print(f"banda sustentada (GEMV {r['size_mb']} MB): mediana "
              f"{bw:.2f} GB/s | melhor {r['best_gbs']:.2f} | pior "
              f"{r['worst_gbs']:.2f} | threads={r['threads_env']}")
        if not args.model:
            print("passe --model para calcular bytes/token e a utilização.")
            return
    if args.model:
        report(args, bw)


if __name__ == "__main__":
    main()
