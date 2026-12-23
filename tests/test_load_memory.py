"""Carregamento sem pesos provisórios e validação por cabeçalho .npy."""

import struct
import tracemalloc
import zipfile
from pathlib import Path

import numpy as np
import pytest

from engine.engine import MultiLayerEngine, _npz_shapes

D, H, V, INTER, LAYERS = 16, 4, 40, 24, 2
KW = {"d_model": D, "n_heads": H, "n_layers": LAYERS, "sink_size": 2, "window_size": 6, "vocab_size": V}


def _weights(n_kv=H, tied=False, d=D, v=V, inter=INTER):
    rng = np.random.default_rng(0)

    def r(*shape):
        return rng.normal(0, 0.1, shape).astype(np.float32)

    meta = {
        "d_model": d,
        "n_heads": H,
        "n_layers": LAYERS,
        "vocab_size": v,
        "bos_id": 1,
        "eos_id": 2,
        "rope_base": 10000.0,
    }
    w = {f"_meta_{k}": np.array(v) for k, v in meta.items()}
    w["embed"] = r(v, d)
    w["lm_head"] = w["embed"].copy() if tied else r(v, d)
    w["norm_w"] = np.ones(d, np.float32)
    kv = n_kv * (d // H)
    for i in range(LAYERS):
        w.update({f"L{i}_W_q": r(d, d), f"L{i}_W_o": r(d, d), f"L{i}_W_k": r(kv, d), f"L{i}_W_v": r(kv, d)})
        w.update({f"L{i}_gate": r(inter, d), f"L{i}_up": r(inter, d), f"L{i}_down": r(d, inter)})
        w.update({f"L{i}_rms_attn": np.ones(d, np.float32), f"L{i}_rms_ffn": np.ones(d, np.float32)})
    return w


def _save(tmp_path, w, saver=np.savez):
    path = str(tmp_path / "w.npz")
    saver(path, **w)
    return path


def _logits(engine):
    caches, ptr, out = engine.init_cache(), 0, []
    for n, token in enumerate([1, 5, 9, 3, 7, 2, 8, 4, 6, 11], 1):
        logits, caches, ptr, _ = engine.step(token, caches, ptr, n)
        out.append(logits.copy())
    return np.concatenate(out)


def test_without_init_has_no_placeholders():
    engine = MultiLayerEngine(**KW, init_weights=False)
    assert engine.embed is None and engine.W_lm_t is None and engine.layers == []


def test_default_constructor_still_initializes():
    engine = MultiLayerEngine(**KW)
    assert engine.embed.shape == (V, D) and len(engine.layers) == LAYERS


@pytest.mark.parametrize("n_kv", [H, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
@pytest.mark.parametrize("saver", [np.savez, np.savez_compressed], ids=["stored", "deflated"])
def test_same_logits_with_and_without_init(tmp_path, n_kv, tied, saver):
    w = _weights(n_kv, tied)
    path = _save(tmp_path, w, saver)
    results = []
    for init in (True, False):
        engine = MultiLayerEngine(**KW, init_weights=init)
        engine.load_weights(path)
        assert engine.n_kv_heads == n_kv
        assert np.array_equal(engine.embed, w["embed"])
        assert np.array_equal(engine.W_lm_t, w["lm_head"])
        assert not np.shares_memory(engine.embed, engine.W_lm_t)  # sem aliasing
        results.append(_logits(engine))
    assert np.array_equal(*results)


def test_shapes_come_from_headers_without_materializing(tmp_path):
    path = str(tmp_path / "big.npz")
    np.savez(path, big=np.zeros((2000, 2000), np.float32))
    tracemalloc.start()
    try:
        shapes = _npz_shapes(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert shapes == {"big": (2000, 2000)}
    assert peak < 1_000_000  # o array tem 16 MB


@pytest.mark.parametrize(
    "key,value",
    [
        ("embed", None),
        ("lm_head", np.zeros((V, D + 1), np.float32)),
        ("L1_W_k", np.zeros((3, D), np.float32)),
        ("L0_gate", None),
        ("L0_gate", np.zeros(D, np.float32)),
        ("L1_up", np.zeros((INTER + 1, D), np.float32)),
        ("norm_w", np.array([None] * D, dtype=object)),
    ],
    ids=["no-embed", "lm-shape", "kv-shape", "no-gate", "gate-1d", "up-shape", "object"],
)
def test_invalid_file_raises_and_keeps_engine_untouched(tmp_path, key, value):
    w = _weights()
    if value is None:
        del w[key]
    else:
        w[key] = value
    engine = MultiLayerEngine(**KW)
    before = engine.embed
    with pytest.raises(ValueError, match="Pesos inválidos"):
        engine.load_weights(_save(tmp_path, w))
    assert engine.embed is before and len(engine.layers) == LAYERS


def _corrupt(path, member):
    """Inverte um byte no fim dos dados do membro; o cabeçalho continua válido."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member + ".npy")
    raw = bytearray(Path(path).read_bytes())
    name_len, extra_len = struct.unpack("<HH", raw[info.header_offset + 26 : info.header_offset + 30])
    end = info.header_offset + 30 + name_len + extra_len + info.compress_size
    raw[end - 3] ^= 0xFF
    Path(path).write_bytes(raw)


BIG = {"d": 64, "v": 256, "inter": 128}  # membros > 4 KiB: o CRC só falha ao materializar


@pytest.mark.parametrize("member", ["embed", "L0_W_q", "L1_down"])
@pytest.mark.parametrize("saver", [np.savez, np.savez_compressed], ids=["stored", "deflated"])
def test_corrupted_data_keeps_previous_weights(tmp_path, member, saver):
    engine = MultiLayerEngine(**KW, init_weights=False)
    engine.load_weights(_save(tmp_path, _weights(**BIG)))
    before, state = _logits(engine), dict(engine.__dict__)

    bad = str(tmp_path / "bad.npz")
    saver(bad, **_weights(n_kv=2, **BIG))  # outro formato: metadados também não podem vazar
    _corrupt(bad, member)
    assert _npz_shapes(bad)[member]  # a corrupção passa pela validação de cabeçalho

    with pytest.raises(ValueError, match="corrompido"):
        engine.load_weights(bad)
    assert engine.__dict__.keys() == state.keys()
    assert all(engine.__dict__[k] is v for k, v in state.items())
    assert np.array_equal(_logits(engine), before)


def test_corrupted_first_load_leaves_engine_unloaded(tmp_path):
    path = _save(tmp_path, _weights(**BIG))
    _corrupt(path, "L1_down")
    assert _npz_shapes(path)["L1_down"]
    engine = MultiLayerEngine(**KW, init_weights=False)
    with pytest.raises(ValueError, match="corrompido"):
        engine.load_weights(path)
    assert engine.embed is None and engine.layers == []


@pytest.mark.parametrize(
    "script",
    [
        "scripts/benchmark.py",
        "scripts/benchmark_latency.py",
        "scripts/bench_prefill_ttft.py",
        "scripts/test_long_context.py",
        "scripts/onnx_export.py",
        "scripts/onnx_full.py",
        "scripts/profile_layer.py",
        "scripts/profile_step.py",
        "scripts/cython_poc.py",
        "bench_verify_b0.py",
    ],
)
def test_loading_scripts_skip_random_init(script):
    source = (Path(__file__).resolve().parent.parent / script).read_text(encoding="utf-8")
    assert "init_weights=False" in source


def test_corruption_found_while_reading_headers_is_also_value_error(tmp_path):
    path = _save(tmp_path, _weights())  # membro pequeno: o CRC falha já no cabeçalho
    _corrupt(path, "L1_rms_ffn")
    with pytest.raises(ValueError, match="corrompido"):
        MultiLayerEngine(**KW, init_weights=False).load_weights(path)
