"""Testes do motor: cache O(1), validação de pesos e amostragem."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.engine import MultiLayerEngine
from engine.speculative import verify_chunk
from runtime.inference import LittleHawkInference
from runtime.tokenizer import CORPUS, BPETokenizer


@pytest.fixture(autouse=True)
def _clean_gqa_env(monkeypatch):
    """Isola os testes do env de GQA (default testado é sempre MHA)."""
    monkeypatch.delenv("LITTLE_HAWK_N_KV_HEADS", raising=False)


@pytest.fixture()
def engine():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=512, verbose=False)
    eng = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=len(tok.vocab))
    assert eng.n_kv_heads == eng.n_heads  # default permanece MHA
    return tok, eng


class TestStreamingCache:
    def test_cache_shape_never_grows(self, engine):
        _, eng = engine
        caches = eng.init_cache()
        win_ptr = 0
        first_id = id(caches[0][0])
        for n_ctx, tid in enumerate(range(200), start=1):  # bem além de max_cap = 32
            _, caches, win_ptr, _ = eng.step(tid % eng.V, caches, win_ptr, n_ctx)
        assert caches[0][0].shape == (1, eng.n_heads, eng.max_cap, eng.d_k)
        assert id(caches[0][0]) == first_id  # mesmos buffers, zero realocação

    def test_win_ptr_cycles(self, engine):
        _, eng = engine
        caches = eng.init_cache()
        win_ptr = 0
        for n_ctx in range(1, 200):
            _, caches, win_ptr, _ = eng.step(n_ctx % eng.V, caches, win_ptr, n_ctx)
        assert 0 <= win_ptr < eng.W

    def test_logits_finite(self, engine):
        _, eng = engine
        caches = eng.init_cache()
        win_ptr = 0
        logits, *_ = eng.step(3, caches, win_ptr, 1)
        assert logits.shape == (1, eng.V)
        assert np.isfinite(logits).all()

    def test_prep_reused_and_need_attn_skips_reorder(self, engine):
        """Camadas >0 reutilizam prep (com tabelas RoPE) e não pagam reordenação/telemetria de `at`."""
        _, eng = engine
        rng = np.random.default_rng(1)
        layer = eng.layers[0]
        x = eng.embed[5][np.newaxis, np.newaxis, :]
        cos, sin = eng._rope_cos, eng._rope_sin

        def call(kc, vc, n_ctx, wp, **kw):
            return layer.attn_step(
                x,
                kc,
                vc,
                wp,
                eng.inv_freq,
                eng.S,
                eng.W,
                eng.max_cap,
                eng.wbi,
                eng.si,
                n_ctx,
                rope_cos=cos,
                rope_sin=sin,
                **kw,
            )

        # Estacionária (ctx permuta todos os slots, ordem natural do cache)
        _, caches, wp, _ = eng.prefill(rng.integers(0, eng.V, size=40).tolist())
        n_ctx = 41
        prep = layer._prepare_attend(n_ctx, wp, eng.S, eng.W, eng.max_cap, eng.wbi, eng.si, None, cos, sin)
        kc, vc = caches[0]
        out_ref, *_ = call(kc.copy(), vc.copy(), n_ctx, wp)  # fallback gather + _rope_numpy
        out1, k1, v1, sm1, at1 = call(kc.copy(), vc.copy(), n_ctx, wp, prep=prep)
        out2, k2, v2, sm2, at2 = call(kc.copy(), vc.copy(), n_ctx, wp, prep=prep, need_attn=False)
        np.testing.assert_array_equal(out1, out2)
        np.testing.assert_array_equal(k1, k2)
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_allclose(out1, out_ref, atol=5e-5, rtol=1e-5)
        assert at1 is not None and sm1 > 0 and sm2 == 0.0 and at2 is None

        # Fill (ctx é prefixo 0..n_ctx-1, fatia sem gather)
        _, caches_f, wp_f, _ = eng.prefill(rng.integers(0, eng.V, size=10).tolist())
        n_fill = 11
        prep_f = layer._prepare_attend(n_fill, wp_f, eng.S, eng.W, eng.max_cap, eng.wbi, eng.si, None, cos, sin)
        kc_f, vc_f = caches_f[0]
        out_ref_f, *_ = call(kc_f.copy(), vc_f.copy(), n_fill, wp_f)
        out_f1, *_ = call(kc_f.copy(), vc_f.copy(), n_fill, wp_f, prep=prep_f)
        out_f2, _, _, sm_f2, at_f2 = call(kc_f.copy(), vc_f.copy(), n_fill, wp_f, prep=prep_f, need_attn=False)
        np.testing.assert_array_equal(out_f1, out_f2)
        np.testing.assert_allclose(out_f1, out_ref_f, atol=5e-5, rtol=1e-5)
        assert sm_f2 == 0.0 and at_f2 is None


class TestWeightValidation:
    def test_rejects_missing_key(self, tmp_path, engine):
        # monta npz mínimo válido e remove uma chave obrigatória
        _, eng = engine
        path = str(tmp_path / "w.npz")
        pkg = {
            "_meta_d_model": np.float32(128),
            "_meta_n_heads": np.float32(4),
            "_meta_n_layers": np.float32(2),
            "_meta_vocab_size": np.float32(eng.V),
            "_meta_bos_id": np.float32(1),
            "_meta_eos_id": np.float32(2),
            "_meta_rope_base": np.float32(10000.0),
            "embed": eng.embed,
            "lm_head": eng.W_lm.T,
            "norm_w": eng.norm_w,
        }
        for i in range(2):
            L = eng.layers[i]
            names = ["W_q", "W_k", "W_v", "W_o", "rms_attn", "gate", "up", "down", "rms_ffn"]
            for n in names:
                arr = L.__dict__[n]
                arr = arr.T if arr.ndim == 2 else arr  # matrizes voltam à orientação [out,in]
                pkg[f"L{i}_{n}"] = np.ascontiguousarray(arr, dtype=np.float32)
        del pkg["L1_W_o"]
        np.savez(path, **pkg)
        with pytest.raises(ValueError, match="L1_W_o"):
            MultiLayerEngine(d_model=128, n_heads=4, n_layers=2).load_weights(path)

    def test_accepts_own_weights_roundtrip(self, tmp_path, engine):
        _, eng = engine
        path = str(tmp_path / "ok.npz")
        pkg = {
            "_meta_d_model": np.float32(128),
            "_meta_n_heads": np.float32(4),
            "_meta_n_layers": np.float32(2),
            "_meta_vocab_size": np.float32(eng.V),
            "_meta_bos_id": np.float32(1),
            "_meta_eos_id": np.float32(2),
            "_meta_rope_base": np.float32(10000.0),
            "embed": eng.embed,
            "lm_head": eng.W_lm.T,
            "norm_w": eng.norm_w,
        }
        for i in range(2):
            L = eng.layers[i]
            for n in ["W_q", "W_k", "W_v", "W_o", "rms_attn", "gate", "up", "down", "rms_ffn"]:
                arr = L.__dict__[n]
                arr = arr.T if arr.ndim == 2 else arr  # matrizes voltam à orientação [out,in]
                pkg[f"L{i}_{n}"] = np.ascontiguousarray(arr, dtype=np.float32)
        np.savez(path, **pkg)
        fresh = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=eng.V)
        fresh.load_weights(path)  # não deve lançar


class TestSampling:
    def test_deterministic_with_seed(self, engine):
        from runtime.inference import Sampler, SamplingConfig

        _ = Sampler  # sampling agora vive em runtime.inference
        s = Sampler(SamplingConfig(temperature=0.8))
        rng_logits = np.random.default_rng(0).normal(size=engine[1].V)
        np.random.seed(123)
        a = [s.sample(rng_logits.copy()) for _ in range(20)]
        np.random.seed(123)
        b = [s.sample(rng_logits.copy()) for _ in range(20)]
        assert a == b

    def test_rep_penalty_discourages_repeat(self, engine):
        from runtime.inference import Sampler, SamplingConfig

        eng = engine[1]
        s_base = Sampler(SamplingConfig(rep_penalty=1.0))
        s_pen = Sampler(SamplingConfig(rep_penalty=2.0))
        logits = np.zeros(eng.V)
        logits[3] = 5.0
        base = sum(s_base.sample(logits.copy()) == 3 for _ in range(500)) / 500
        pen = sum(s_pen.sample(logits.copy(), generated=[3] * 10) == 3 for _ in range(500)) / 500
        assert pen < base * 0.5  # penalidade derruba a prob. ao menos à metade


class TestMinP:
    def test_min_p_filters_tail(self, engine):
        from runtime.inference import Sampler, SamplingConfig

        eng = engine[1]
        logits = np.full(eng.V, -10.0)
        logits[7] = 2.0  # p_max
        logits[8] = 1.5  # acima do corte min_p=0.3 (0.3·p_max≈0.11 → e^1.5/e^2≈0.6 passa)
        logits[9] = -1.0  # abaixo do corte (e^-1/e^2≈0.05 < 0.11)
        s = Sampler(SamplingConfig(min_p=0.3, top_k=0, top_p=1.0))
        picks = {s.sample(logits.copy()) for _ in range(400)}
        assert 9 not in picks and 8 in picks

    def test_min_p_zero_keeps_all(self, engine):
        from runtime.inference import Sampler, SamplingConfig

        eng = engine[1]
        logits = np.zeros(eng.V)
        s = Sampler(SamplingConfig(min_p=0.0, top_k=0, top_p=1.0))
        picks = {s.sample(logits.copy()) for _ in range(200)}
        assert len(picks) > 50  # distribuição uniforme intacta


class TestLMHead:
    def test_transposed_orientation_equivalent(self, engine):
        _, eng = engine
        x = np.random.default_rng(0).normal(size=(1, eng.d_model)).astype(np.float32)
        fast = (eng.W_lm_t @ x[0].reshape(-1, 1)).T  # caminho novo do step()
        ref = x @ eng.W_lm  # fórmula original
        np.testing.assert_allclose(fast, ref, rtol=1e-5, atol=1e-6)

    def test_wlm_t_contiguous(self, engine):
        import numpy as _np

        assert engine[1].W_lm_t.flags["C_CONTIGUOUS"]


class TestPositionFreeze:
    def test_stationary_phase_stable(self, engine):
        _, eng = engine
        caches = eng.init_cache()
        win_ptr = 0
        logits = None
        # roda 3× max_cap para exercitar enchimento + estacionária + múltiplos wraps
        for n_ctx in range(1, eng.max_cap * 3 + 1):
            logits, caches, win_ptr, _ = eng.step(n_ctx % eng.V, caches, win_ptr, n_ctx)
            assert np.isfinite(logits).all(), f"NaN/Inf em n_ctx={n_ctx}"
        assert 0 <= win_ptr < eng.W
        # evicções lógicas = n_ctx - max_cap
        assert eng.max_cap == eng.S + eng.W

    def test_rope_freeze_positions(self):
        # valida diretamente a semântica de position freeze do transformer
        from engine.jit_kernels import _rope_numpy

        d_k, n_heads = 8, 2
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, d_k, 2, dtype=np.float32) / d_k))
        x = np.random.default_rng(0).normal(size=(1, n_heads, 1, d_k)).astype(np.float32)
        # posição congelada vs crescente devem dar embeddings diferentes
        r_freeze = _rope_numpy(x, np.array([31], dtype=np.int64), inv_freq)
        r_growing = _rope_numpy(x, np.array([600], dtype=np.int64), inv_freq)
        assert not np.allclose(r_freeze, r_growing)
        # mesma posição congelada deve ser determinística
        r2 = _rope_numpy(x, np.array([31], dtype=np.int64), inv_freq)
        np.testing.assert_allclose(r_freeze, r2)

    def test_rope_tables_match_reference(self, engine):
        from engine.jit_kernels import _rope_apply, _rope_numpy

        _, eng = engine
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1, eng.n_heads, eng.max_cap, eng.d_k)).astype(np.float32)
        pos = np.arange(eng.max_cap, dtype=np.int64)
        ref = _rope_numpy(x, pos, eng.inv_freq)
        got = _rope_apply(x, eng._rope_cos, eng._rope_sin)
        np.testing.assert_array_equal(got, ref)
        # tabela indexada por posição também cobre ordem permutada de slots
        perm = rng.permutation(eng.max_cap)
        rank = np.argsort(perm)
        ref_perm = _rope_numpy(x[:, :, perm], pos, eng.inv_freq)
        np.testing.assert_array_equal(_rope_apply(x, eng._rope_cos[rank], eng._rope_sin[rank]), ref_perm[:, :, rank])

    @pytest.mark.parametrize("eviction", ["fifo", "nexus"])
    def test_stationary_slot_order_matches_gather_path(self, eviction):
        """Ordem natural do cache (sem gather) == gather na ordem ctx (antigo),
        inclusive com a permutação de slots do Nexus e a reordenação de `at`."""
        import copy

        eng = MultiLayerEngine(
            d_model=128,
            n_heads=4,
            n_layers=2,
            sink_size=4,
            window_size=28,
            vocab_size=512,
            eviction=eviction,
        )
        rng = np.random.default_rng(3)
        caches = eng.init_cache()
        toks = rng.integers(0, eng.V, size=40).tolist()
        _, caches, wp, _ = eng.prefill(toks, caches)
        n_ctx = len(toks)
        for _ in range(7):  # avança para além de max_cap=32 (estado estacionário)
            n_ctx += 1
            _, caches, wp, _ = eng.step(int(rng.integers(0, eng.V)), caches, wp, n_ctx)
        tok = int(rng.integers(0, eng.V))
        cos, sin = eng._rope_cos, eng._rope_sin
        ev_snap = copy.deepcopy(eng.eviction) if eng.eviction is not None else None
        c_ref = [(k.copy(), v.copy()) for k, v in caches]
        c_new = [(k.copy(), v.copy()) for k, v in caches]

        eng._rope_cos, eng._rope_sin = None, None  # fallback: gather + _rope_numpy
        lg_ref, c_ref, wp_ref, sm_ref = eng.step(tok, c_ref, wp, n_ctx + 1)
        scores_ref = eng.eviction.scores.copy() if ev_snap is not None else None
        if ev_snap is not None:
            eng.eviction = copy.deepcopy(ev_snap)

        eng._rope_cos, eng._rope_sin = cos, sin  # caminho novo: ordem de slot
        lg_new, c_new, wp_new, sm_new = eng.step(tok, c_new, wp, n_ctx + 1)

        assert wp_new == wp_ref and lg_ref.argmax() == lg_new.argmax()
        np.testing.assert_allclose(lg_new, lg_ref, atol=5e-4, rtol=1e-4)
        assert abs(sm_new - sm_ref) < 1e-4
        for (kr, vr), (kn, vn) in zip(c_ref, c_new):
            np.testing.assert_allclose(kn, kr, atol=1e-5)
            np.testing.assert_allclose(vn, vr, atol=1e-5)
        if ev_snap is not None:
            np.testing.assert_allclose(eng.eviction.scores, scores_ref, atol=1e-5)


class TestPrefill:
    def test_prefill_matches_sequential(self, engine):
        _, eng = engine
        rng = np.random.default_rng(3)
        for T in (1, 5, eng.max_cap):
            toks = rng.integers(0, eng.V, size=T).tolist()
            caches_a = eng.init_cache()
            wp_a = 0
            lg_a = None
            for n, t in enumerate(toks, start=1):
                lg_a, caches_a, wp_a, _ = eng.step(t, caches_a, wp_a, n)
            lg_b, caches_b, wp_b, _ = eng.prefill(toks)
            np.testing.assert_allclose(lg_b[0], lg_a[0], atol=2e-3)
            assert wp_a == wp_b
            d_k = max(np.abs(caches_a[i][0] - caches_b[i][0]).max() for i in range(eng.n_layers))
            assert d_k < 2e-4

    def test_prefill_then_step_matches_all_sequential(self, engine):
        _, eng = engine
        rng = np.random.default_rng(4)
        toks = rng.integers(0, eng.V, size=10).tolist() + [7, 7, 7]
        # tudo sequencial
        caches_a = eng.init_cache()
        wp_a = 0
        lg_a = None
        for n, t in enumerate(toks, start=1):
            lg_a, caches_a, wp_a, _ = eng.step(t, caches_a, wp_a, n)
        # prefill do prompt + steps na geração
        caches_b = eng.init_cache()
        lg_b, caches_b, wp_b, _ = eng.prefill(toks[:10])
        n = 10
        for t in toks[10:]:
            n += 1
            lg_b, caches_b, wp_b, _ = eng.step(t, caches_b, wp_b, n)
        np.testing.assert_allclose(lg_b[0], lg_a[0], atol=2e-3)
        assert wp_a == wp_b

    def test_prefill_chunked_beyond_max_cap(self, engine):
        _, eng = engine
        rng = np.random.default_rng(5)
        T = eng.max_cap + 20  # excede janela — exercita branch chunked
        toks = rng.integers(0, eng.V, size=T).tolist()
        caches_a = eng.init_cache()
        wp_a = 0
        lg_a = None
        for n, t in enumerate(toks, start=1):
            lg_a, caches_a, wp_a, _ = eng.step(t, caches_a, wp_a, n)
        lg_b, caches_b, wp_b, _ = eng.prefill(toks)
        np.testing.assert_allclose(lg_b[0], lg_a[0], atol=2e-3)
        assert wp_a == wp_b
        d_k = max(np.abs(caches_a[i][0] - caches_b[i][0]).max() for i in range(eng.n_layers))
        assert d_k < 2e-4


class TestNexusSalience:
    def _policy(self):
        from engine.eviction import NexusSalienceEviction

        # W=64 → anel W-R=56 > k=32 (com anel < k, argpartition degeneraria em
        # escolha uniforme sobre tudo e a saliência não influiria — caso só
        # possível em configs de teste, não na produção W=508)
        p = NexusSalienceEviction(S=4, W=64, R=8, seed=7)
        # enche a janela
        for n in range(5, 5 + 64 + 1):
            p.next_slot(n)
        return p

    def test_salience_protects_high_surprise_slot(self):
        p = self._policy()
        ring = p.order[: p.W - p.R]
        # slot protegido: surpresa máxima; resto zerado
        protected = ring[0]
        p.set_salience(protected, 15.0)
        victims = {p.next_slot(100)[0] for _ in range(200)}
        assert protected not in victims, "slot com surpresa alta não deve ser vítima"

    def test_low_salience_still_evictable(self):
        p = self._policy()
        ring = p.order[: p.W - p.R]
        target = ring[0]
        p.set_salience(target, 0.0)
        victims = {p.next_slot(100)[0] for _ in range(200)}
        assert target in victims, "slot sem surpresa deve ser evictável"

    def test_reset_clears_salience(self):
        p = self._policy()
        p.set_salience(10, 12.0)
        p.reset()
        assert p.salience.sum() == 0 and p.order == []

    def test_engine_mode_wiring(self):
        from engine.engine import MultiLayerEngine
        import numpy as np

        eng = MultiLayerEngine(
            d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=512, eviction="nexus-salience"
        )
        caches = eng.init_cache()
        wp = 0
        lg, caches, wp, _ = eng.prefill(list(range(20)), caches)
        assert eng.eviction.salience[1:20].sum() > 0, "prefill deve popular saliência"
        for n in range(21, 60):
            logits, caches, wp, _ = eng.step(n % eng.V, caches, wp, n)
            assert np.isfinite(logits).all()
        assert len(eng.eviction.order) == 28 and len(set(eng.eviction.order)) == 28

    def test_score_reset_on_reuse(self):
        """Regressão do vazamento de EMA: vítima reaproveitada não herda score."""
        from engine.eviction import NexusEviction

        p = NexusEviction(S=4, W=64, R=8, seed=1)
        for n in range(5, 5 + 64 + 1):
            p.next_slot(n)
        ring = p.order[: p.W - p.R]
        # força score alto em todo anel para que qualquer vítima tenha fantasma
        for s in ring:
            p.scores[s] = 0.8
        victim, _ = p.next_slot(100)
        assert p.scores[victim] == 0.0, f"score vazou: {p.scores[victim]} != 0.0"

    def test_salience_score_reset_on_reuse(self):
        from engine.eviction import NexusSalienceEviction

        p = NexusSalienceEviction(S=4, W=64, R=8, seed=1)
        for n in range(5, 5 + 64 + 1):
            p.next_slot(n)
        ring = p.order[: p.W - p.R]
        for s in ring:
            p.scores[s] = 0.8
            p.salience[s] = 5.0
        victim, _ = p.next_slot(100)
        assert p.scores[victim] == 0.0
        assert p.salience[victim] == 0.0


class TestNexusContract:
    """Contrato REAL do NexusEviction (validado no RULER): a vítima é um
    sorteio uniforme (seed fixa) entre os k=min(32,|anel|) slots de MENOR
    score do anel intermediário — NÃO é amostragem ponderada pelo score.
    Cauda recente (R slots mais recentes) protegida; sinks fora do anel.
    """

    def _filled(self, seed=42):
        from engine.eviction import NexusEviction

        p = NexusEviction(S=4, W=64, R=8, seed=seed)
        for n in range(5, 5 + 64 + 1):  # enche a janela (W=64 slots)
            p.next_slot(n)
        assert len(p.order) == 64
        return p

    def test_protected_tail_never_victims(self):
        # (a) na hora da seleção, os R slots mais recentes nunca são vítimas
        p = self._filled()
        for _ in range(300):
            tail = set(p.order[-p.R :])
            victim, _ = p.next_slot(100)
            assert victim not in tail

    def test_high_scores_never_victims(self):
        # (b) com 40 slots de score baixo no anel (>k=32), os de score alto
        # ficam fora do filtro top-k e nunca são vítimas
        p = self._filled()
        ring = p.order[: p.W - p.R]
        for s in ring[:40]:
            p.scores[s] = 0.0
        for s in ring[40:]:
            p.scores[s] = 1.0
        victims = {p.next_slot(100)[0] for _ in range(300)}
        assert not (set(ring[40:]) & victims), "slot de score alto virou vítima"

    def test_randomization_among_lowest(self):
        # (c) na hora da seleção, a vítima está SEMPRE entre os k=32 menores
        # scores do anel (sorteio uniforme entre eles); com seed fixa,
        # muitos slots distintos são escolhidos em 300 chamadas (randomização viva)
        p = self._filled(seed=7)
        ring0 = p.order[: p.W - p.R]
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(ring0))
        for s in p.order:
            p.scores[s] = 1.0  # todo o resto alto
        for rank, pos in enumerate(map(int, perm[:32])):  # 32 menores, scores distintos
            p.scores[ring0[pos]] = 0.01 * (rank + 1)
        victims = []
        for _ in range(300):
            ring = p.order[: p.W - p.R]
            rs = p.scores[ring]
            k = min(32, len(ring))
            kth = np.partition(rs, k - 1)[k - 1]
            cands = {int(s) for s in ring if p.scores[s] <= kth}  # ≥k slots, incluindo os k do filtro
            victim, _ = p.next_slot(100)
            assert victim in cands, "vítima fora do conjunto dos menores scores"
            victims.append(victim)
        assert len(set(victims)) >= 25, f"randomização morta: só {len(set(victims))} slots distintos"


class TestVerifyChunk:
    """Fase A speculative: verify_chunk ≡ steps sequenciais (obrigatório)."""

    def _setup(self, engine, n_prefill, n_steps):
        eng = engine
        caches = eng.init_cache()
        wp = 0
        rng = np.random.default_rng(11)
        ids = rng.integers(0, eng.V, size=n_prefill).tolist()
        lg, caches, wp, _ = eng.prefill(ids, caches)
        for i in range(n_steps):
            t = int(rng.integers(0, eng.V))
            lg, caches, wp, _ = eng.step(t, caches, wp, n_prefill + i + 1)
        return caches, wp, n_prefill + n_steps

    def _seq_vs_verify(self, eng, n_ctx, wp, caches_a, k):
        rng = np.random.default_rng(99)
        toks = [int(t) for t in rng.integers(0, eng.V, size=k)]
        # sequencial (referência)
        ca = [(k_.copy(), v.copy()) for k_, v in caches_a]
        seq_logits = []
        n = n_ctx
        wpa = wp
        for t in toks:
            n += 1
            lg, ca, wpa, _ = eng.step(t, ca, wpa, n)
            seq_logits.append(lg[0])
        # batched (candidatos)
        cb = [(k_.copy(), v.copy()) for k_, v in caches_a]
        lg_b, cb, wpb, sm = verify_chunk(eng, toks, cb, wp, n_ctx)
        return toks, np.array(seq_logits), lg_b, ca, cb, wpa, wpb

    def test_stationary_equivalence_with_wrap(self):
        eng = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=512)
        # 32 prefill + 25 steps → win_ptr=25; chunk k=4 força wrap 25→2
        caches, wp, n_ctx = self._setup(eng, n_prefill=32, n_steps=25)
        assert wp == 25 and n_ctx > eng.max_cap
        toks, seq_lg, bat_lg, ca, cb, wpa, wpb = self._seq_vs_verify(eng, n_ctx, wp, caches, k=4)
        assert wpb == wpa == (25 + 4) % 28
        # verify_chunk replica exatamente as operações do step; a diferença é só
        # reordenação fp (~1e-7), não 1e-2. Tolerância apertada: o bug de rankings
        # (posição da janela rotacionada por rank errado) dava ~1.4e-2 aqui.
        for j in range(len(toks)):
            assert seq_lg[j].argmax() == bat_lg[j].argmax(), f"top-1 divergiu em pos {j}"
        np.testing.assert_allclose(bat_lg, seq_lg, atol=1e-4, rtol=1e-4)
        d = max(np.abs(ca[i][0] - cb[i][0]).max() for i in range(eng.n_layers))
        assert d < 1e-5, f"cache divergiu: {d}"
        dv = max(np.abs(ca[i][1] - cb[i][1]).max() for i in range(eng.n_layers))
        assert dv < 1e-5, f"cache V divergiu: {dv}"

    def test_stationary_equivalence_scaled_weights(self):
        """Pesos amplificados (4×) tornam o erro de rankings de slots da janela
        visível nos logits/argmax; regressão do bug corrigido em 2026-12."""
        eng = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=512)
        for layer in eng.layers:
            for name in ("W_q", "W_k", "W_v", "W_o", "gate", "up", "down"):
                getattr(layer, name)[:] *= 4
        caches, wp, n_ctx = self._setup(eng, n_prefill=32, n_steps=25)
        toks, seq_lg, bat_lg, ca, cb, wpa, wpb = self._seq_vs_verify(eng, n_ctx, wp, caches, k=4)
        assert wpb == wpa
        for j in range(len(toks)):
            assert seq_lg[j].argmax() == bat_lg[j].argmax(), f"top-1 divergiu em pos {j}"
        np.testing.assert_allclose(bat_lg, seq_lg, atol=1e-4, rtol=1e-4)

    def test_stationary_greedy_equivalence(self):
        """E2E da regressão P0: com V cache persistido, o caminho speculative
        (k=4) e o sequencial (k=0) produzem a MESMA sequência greedy, mesmo
        cruzando n_ctx > max_cap (prompt 41 tokens + 30 gerados, max_cap=32).
        """
        import runtime.inference as inf_mod
        from runtime.inference import LittleHawkInference, SamplingConfig
        from runtime.tokenizer import BPETokenizer, CORPUS

        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=512, verbose=False)
        eng = MultiLayerEngine(
            d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=len(tok.vocab)
        )
        assert eng.max_cap == 32
        cfg = SamplingConfig(max_tokens=30, temperature=1.0, top_k=1, top_p=1.0, rep_penalty=1.0, min_p=0.0)
        # Prompt de par alternado ([1, 105, 32]*... = 41 tokens > max_cap=32):
        # com o engine toy (seed 42), argmax após o prefill == 105 == o 1º
        # draft n-gram, então a 1ª rodada aceita 1 draft — condição
        # obrigatória: com aceitação 0 o rollback restaura K E V e a falha do
        # V cache fica mascarada. Ids arbitrários não correspondem a texto →
        # shortcut: encode fixo (o caminho spec e o step operam sobre ids).
        # 1 = engine.bos_id (o bos_id=2 do BPE toy só entra no filtro de
        # `generated`, que com rep_penalty=1.0 é inerte).
        prompt_ids = [1] + [105, 32] * 20
        assert eng.bos_id == 1 and len(prompt_ids) > eng.max_cap
        orig_encode = tok.encode
        tok.encode = lambda _s, add_bos=True: prompt_ids

        def run(k):
            got = []
            hawk = LittleHawkInference(tok, eng)
            hawk.generate(
                "X",
                sampling_config=cfg,
                panel=False,
                speculative_k=k,
                on_token=lambda _t, _i, s: got.append(s["token_id"]),
            )
            return got

        # o spy na função do módulo garante que o verificador batched de fato
        # rodou (sem isso o teste passaria trivialmente e não provaria nada).
        calls = []
        orig = inf_mod.verify_chunk
        rng_state = np.random.get_state()  # Sampler consome o global; restauro no fim

        def spy(*a, **kw):
            calls.append(1)
            return orig(*a, **kw)

        inf_mod.verify_chunk = spy
        try:
            try:
                a = run(4)
                b = run(0)
            finally:
                inf_mod.verify_chunk = orig
                np.random.set_state(rng_state)
        finally:
            tok.encode = orig_encode
        assert len(calls) > 0, "verify_chunk nunca rodou — teste não exerceu o caminho spec"
        assert len(a) == len(b)
        assert a == b, f"sequência greedy divergiu: k=4 {a} vs k=0 {b}"

    def test_fill_phase_equivalence(self):
        eng = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=512)
        caches, wp, n_ctx = self._setup(eng, n_prefill=10, n_steps=0)
        toks, seq_lg, bat_lg, ca, cb, wpa, wpb = self._seq_vs_verify(eng, n_ctx, wp, caches, k=5)
        assert wpb == wpa
        np.testing.assert_allclose(bat_lg, seq_lg, atol=2e-3, rtol=1e-3)
        d = max(np.abs(ca[i][0] - cb[i][0]).max() for i in range(eng.n_layers))
        assert d < 2e-4

    def test_boundary_crossing_raises(self):
        from engine.speculative import verify_chunk

        eng = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=512)
        caches, wp, n_ctx = self._setup(eng, n_prefill=30, n_steps=0)  # n_ctx=30, cap=32
        with pytest.raises(ValueError, match="indisponível"):
            verify_chunk(
                eng,
                [1, 2, 3, 4],
                [(c.copy()) for c, _ in []] or [(np.zeros((1, 4, 32, 32), np.float32),) * 2],
                wp,
                n_ctx,
            )

    def test_eviction_falls_back(self):
        from engine.speculative import can_verify

        eng = MultiLayerEngine(
            d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=512, eviction="nexus"
        )
        assert can_verify(eng, n_ctx=100, k=4) is False


class TestSpeculativePhaseB:
    def _hawk(self):
        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=512, verbose=False)
        eng = MultiLayerEngine(
            d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=len(tok.vocab)
        )
        return LittleHawkInference(tok, eng), tok

    def test_speculative_runs_and_reports_stats(self):
        from runtime.inference import SamplingConfig

        hawk, _ = self._hawk()
        np.random.seed(0)  # amostragem estocástica pode sortear EOS antes de 30
        cfg = SamplingConfig(max_tokens=30, temperature=0.7)
        # regime H1: prompt repetitivo garante hits de n-gram
        prompt = ("memória e atenção fluem pelo cache. " * 12).strip()
        out, st = hawk._generate_speculative(prompt, cfg, None, k=4)
        assert len(out) > 0 and st.emitted == 30
        assert st.rounds > 0, "prompt repetitivo deve gerar hits de n-gram"
        # Caso B do contrato E2 é válido aqui: no brinquedo, proposer (segmentação
        # do prompt) e trajetória greedy podem divergir por fronteira de tokens —
        # aceitação 0 é resultado legítimo; o veredito H1 é no bench com pesos reais.
        assert st.accepted <= st.proposed

    def test_speculative_fallback_on_sparse_prompt(self):
        from runtime.inference import SamplingConfig

        hawk, _ = self._hawk()
        np.random.seed(0)  # amostragem estocástica pode sortear EOS antes de 10
        cfg = SamplingConfig(max_tokens=10, temperature=0.7)
        out, st = hawk._generate_speculative("zzq", cfg, None, k=4)
        assert st.emitted == 10 and st.rounds == 0  # sem hits → puro fallback

    def test_speculative_deterministic(self):
        from runtime.inference import SamplingConfig

        hawk, _ = self._hawk()
        cfg = SamplingConfig(max_tokens=20, temperature=0.7)
        np.random.seed(7)
        a, sa = hawk._generate_speculative(("tokens fluem pelo cache. " * 10).strip(), cfg, None, k=4)
        np.random.seed(7)
        b, sb = hawk._generate_speculative(("tokens fluem pelo cache. " * 10).strip(), cfg, None, k=4)
        assert a == b
        da, db = sa.as_dict(), sb.as_dict()
        da.pop("wall_s")
        db.pop("wall_s")  # timing não é determinístico
        assert da == db

    def test_k_zero_uses_normal_path(self):
        from runtime.inference import SamplingConfig

        hawk, _ = self._hawk()
        cfg = SamplingConfig(max_tokens=10)
        out = hawk.generate("memória", sampling_config=cfg, panel=False, speculative_k=0)
        assert isinstance(out, str) and len(out) > 0


class TestGQA:
    """GQA nativo (n_kv_heads < n_heads, opt-in): equivalência ao MHA expandido."""

    def test_get_engine_rejects_n_kv_heads_on_onnx(self, monkeypatch):
        import engine as engine_pkg

        monkeypatch.setattr(engine_pkg, "HAS_ONNX", True)
        monkeypatch.setattr(engine_pkg, "is_onnx_enabled", lambda: True)
        called = []
        monkeypatch.setattr(engine_pkg, "OnnxEngine", lambda **kw: called.append(kw) or object())
        with pytest.raises(RuntimeError, match="n_kv_heads"):
            engine_pkg.get_engine(n_kv_heads=3)
        assert called == []
        assert engine_pkg.get_engine(npz_path="x.npz") is not None
        assert called == [{"npz_path": "x.npz"}]

    def _pair(self, **extra):
        kw = {"d_model": 128, "n_heads": 4, "n_layers": 2, "sink_size": 4, "window_size": 28, "vocab_size": 512}
        kw.update(extra)
        gqa = MultiLayerEngine(n_kv_heads=2, **kw)
        mha = MultiLayerEngine(n_kv_heads=4, **kw)  # explícito: imune ao env de GQA
        mha.embed = gqa.embed.copy()
        mha.W_lm = gqa.W_lm.copy()
        mha.W_lm_t = gqa.W_lm_t.copy()
        mha.norm_w = gqa.norm_w.copy()
        for gl, ml in zip(gqa.layers, mha.layers):
            for name in ("W_q", "W_o", "rms_attn", "gate", "up", "down", "rms_ffn"):
                setattr(ml, name, getattr(gl, name).copy())
            # mesmo layout do expand_gqa do transplante: repete cada cabeça KV em bloco
            ml.W_k = np.ascontiguousarray(np.repeat(gl.W_k.reshape(128, 2, 32), 2, axis=1).reshape(128, 128))
            ml.W_v = np.ascontiguousarray(np.repeat(gl.W_v.reshape(128, 2, 32), 2, axis=1).reshape(128, 128))
        return gqa, mha

    def test_forward_and_cache_equivalent_to_expanded_mha(self):
        gqa, mha = self._pair()
        rng = np.random.default_rng(7)
        ids = rng.integers(0, 512, size=40).tolist()
        lg, cg, wg, _ = gqa.prefill(ids)
        lm, cm, wm, _ = mha.prefill(ids)
        assert cg[0][0].shape == (1, 2, 32, 32)
        np.testing.assert_allclose(lg, lm, atol=1e-4, rtol=1e-4)
        for i in range(30):
            t = int(rng.integers(0, 512))
            lg, cg, wg, _ = gqa.step(t, cg, wg, 40 + i + 1)
            lm, cm, wm, _ = mha.step(t, cm, wm, 40 + i + 1)
            np.testing.assert_allclose(lg, lm, atol=1e-4, rtol=1e-4)
        assert wg == wm
        for (gk, gv), (mk, mv) in zip(cg, cm):
            np.testing.assert_allclose(np.repeat(gk, 2, axis=1), mk, atol=1e-4)
            np.testing.assert_allclose(np.repeat(gv, 2, axis=1), mv, atol=1e-4)

    def test_verify_chunk_equivalent(self):
        gqa, _ = self._pair()
        rng = np.random.default_rng(11)
        n_prefill, n_steps = 32, 25
        caches = gqa.init_cache()
        wp = 0
        _, caches, wp, _ = gqa.prefill(rng.integers(0, gqa.V, size=n_prefill).tolist())
        for i in range(n_steps):
            _, caches, wp, _ = gqa.step(int(rng.integers(0, gqa.V)), caches, wp, n_prefill + i + 1)
        toks = [int(t) for t in rng.integers(0, gqa.V, size=4)]
        ca = [(k.copy(), v.copy()) for k, v in caches]
        seq, n, wpa = [], n_prefill + n_steps, wp
        for t in toks:
            n += 1
            lg, ca, wpa, _ = gqa.step(t, ca, wpa, n)
            seq.append(lg[0])
        cb = [(k.copy(), v.copy()) for k, v in caches]
        lb, cb, wpb, _ = verify_chunk(gqa, toks, cb, wp, n_prefill + n_steps)
        assert wpb == wpa and cb[0][0].shape == (1, 2, 32, 32)
        np.testing.assert_allclose(lb, np.array(seq), atol=1e-4, rtol=1e-4)
        for (ak, av), (bk, bv) in zip(ca, cb):
            np.testing.assert_allclose(ak, bk, atol=1e-5)
            np.testing.assert_allclose(av, bv, atol=1e-5)

    def test_verify_chunk_fill_equivalent(self):
        gqa, _ = self._pair()
        rng = np.random.default_rng(13)
        _, caches, wp, _ = gqa.prefill(rng.integers(0, gqa.V, size=10).tolist())
        toks = [int(t) for t in rng.integers(0, gqa.V, size=4)]
        ca = [(k.copy(), v.copy()) for k, v in caches]
        seq, n, wpa = [], 10, wp
        for t in toks:
            n += 1
            lg, ca, wpa, _ = gqa.step(t, ca, wpa, n)
            seq.append(lg[0])
        cb = [(k.copy(), v.copy()) for k, v in caches]
        lb, cb, wpb, _ = verify_chunk(gqa, toks, cb, wp, 10)
        assert wpb == wpa and n <= gqa.max_cap  # continua na fase fill
        np.testing.assert_allclose(lb, np.array(seq), atol=1e-4, rtol=1e-4)
        for (ak, av), (bk, bv) in zip(ca, cb):
            np.testing.assert_allclose(ak, bk, atol=1e-5)
            np.testing.assert_allclose(av, bv, atol=1e-5)

    @pytest.mark.parametrize("eviction", ["nexus", "nexus-salience"])
    def test_eviction_equivalent(self, eviction):
        gqa, mha = self._pair(eviction=eviction)
        rng = np.random.default_rng(17)
        ids = rng.integers(0, gqa.V, size=40).tolist()
        lg, cg, wg, _ = gqa.prefill(ids)
        lm, cm, wm, _ = mha.prefill(ids)
        np.testing.assert_allclose(lg, lm, atol=1e-4, rtol=1e-4)
        assert wg == wm
        for i in range(24):
            t = int(rng.integers(0, gqa.V))
            lg, cg, wg, _ = gqa.step(t, cg, wg, 40 + i + 1)
            lm, cm, wm, _ = mha.step(t, cm, wm, 40 + i + 1)
            np.testing.assert_allclose(lg, lm, atol=1e-4, rtol=1e-4)
        assert wg == wm
        np.testing.assert_allclose(gqa.eviction.scores, mha.eviction.scores, atol=1e-4)

    def test_layer_validates_kv_shapes(self):
        from engine.transformer import LlamaLayer

        gqa, _ = self._pair()
        L = gqa.layers[0]

        def build(**over):
            kw = {
                "W_q": L.W_q.T,
                "W_k": L.W_k.T,
                "W_v": L.W_v.T,
                "W_o": L.W_o.T,
                "rms_attn": L.rms_attn,
                "gate": L.gate.T,
                "up": L.up.T,
                "down": L.down.T,
                "rms_ffn": L.rms_ffn,
                "n_heads": 4,
                "d_k": 32,
                "n_kv_heads": 2,
            }
            kw.update(over)
            return LlamaLayer(**kw)

        build()
        with pytest.raises(ValueError, match="W_v"):
            build(W_v=L.W_q.T)
        with pytest.raises(ValueError, match="b_k"):
            build(b_k=np.zeros(128, np.float32))

    @pytest.mark.parametrize("expanded", [True, False], ids=["expanded", "native"])
    def test_load_weights_slices_expanded_kv(self, tmp_path, expanded):
        gqa, _ = self._pair()
        path = str(tmp_path / "gqa.npz")
        pkg = {
            "_meta_d_model": np.float32(128),
            "_meta_n_heads": np.float32(4),
            "_meta_n_layers": np.float32(2),
            "_meta_vocab_size": np.float32(gqa.V),
            "_meta_bos_id": np.float32(1),
            "_meta_eos_id": np.float32(2),
            "_meta_rope_base": np.float32(10000.0),
            "embed": gqa.embed,
            "lm_head": gqa.W_lm_t,
            "norm_w": gqa.norm_w,
        }
        biases = []
        for i, L in enumerate(gqa.layers):
            for n in ("W_q", "W_o", "rms_attn", "gate", "up", "down", "rms_ffn"):
                a = L.__dict__[n]
                pkg[f"L{i}_{n}"] = np.ascontiguousarray(a.T if a.ndim == 2 else a, dtype=np.float32)
            for n in ("W_k", "W_v"):
                a = getattr(L, n)  # [in, n_kv*d_k]
                if expanded:
                    a = np.repeat(a.reshape(L.d_model, 2, 32), 2, axis=1).reshape(L.d_model, 128)
                pkg[f"L{i}_{n}"] = np.ascontiguousarray(a.T, dtype=np.float32)
            bk = np.arange(64, dtype=np.float32) * 0.01 + i
            bv = np.arange(64, dtype=np.float32) * -0.02 + i
            pkg[f"L{i}_b_k"] = np.repeat(bk.reshape(2, 32), 2, axis=0).reshape(-1) if expanded else bk
            pkg[f"L{i}_b_v"] = np.repeat(bv.reshape(2, 32), 2, axis=0).reshape(-1) if expanded else bv
            biases.append((bk, bv))
        np.savez(path, **pkg)
        kw = {"d_model": 128, "n_heads": 4, "n_layers": 2, "sink_size": 4, "window_size": 28, "vocab_size": 512}
        fresh = MultiLayerEngine(n_kv_heads=2, **kw)
        fresh.load_weights(path)
        assert fresh.n_kv_heads == 2
        # Sem n_kv_heads (caminho da API): infere GQA dos pesos; expandidos seguem MHA
        auto = MultiLayerEngine(**kw)
        auto.load_weights(path)
        assert auto.n_kv_heads == (4 if expanded else 2)
        for i, (L, F) in enumerate(zip(gqa.layers, fresh.layers)):
            assert np.array_equal(F.W_k, L.W_k)
            assert np.array_equal(F.W_v, L.W_v)
            assert np.array_equal(F.b_k, biases[i][0])
            assert np.array_equal(F.b_v, biases[i][1])

    def test_env_flag_and_validation(self, monkeypatch):
        monkeypatch.setenv("LITTLE_HAWK_N_KV_HEADS", "2")
        eng = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2)
        assert eng.n_kv_heads == 2 and eng.layers[0].n_kv_heads == 2
        monkeypatch.delenv("LITTLE_HAWK_N_KV_HEADS")
        with pytest.raises(ValueError, match="n_kv_heads"):
            MultiLayerEngine(d_model=128, n_heads=4, n_kv_heads=3)
        with pytest.raises(ValueError, match="n_kv_heads"):
            MultiLayerEngine(d_model=128, n_heads=4, n_kv_heads=0)
        monkeypatch.setenv("LITTLE_HAWK_N_KV_HEADS", "0")
        with pytest.raises(ValueError, match="n_kv_heads"):
            MultiLayerEngine(d_model=128, n_heads=4)
