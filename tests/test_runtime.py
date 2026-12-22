"""Testes do runtime de inferência: honrância do sampler.max_tokens e engines sem janela."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.engine import MultiLayerEngine
from runtime.inference import LittleHawkInference, Sampler, SamplingConfig, Telemetry
from runtime.tokenizer import CORPUS, BPETokenizer

# Greedy puro: top_k=1 (argmax), sem rep-penalty/temperatura — sequência
# determinística dada o engine com seed fixa, sem depender de np.random.
_GREEDY = {"max_tokens": 3, "top_k": 1, "top_p": 1.0, "rep_penalty": 1.0, "temperature": 1.0}


def _toy(vocab_size):
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=vocab_size, verbose=False)
    eng = MultiLayerEngine(d_model=128, n_heads=4, n_layers=2, sink_size=4, window_size=28, vocab_size=len(tok.vocab))
    return tok, eng


class TestSamplerMaxTokens:
    def test_uses_sampler_config_max_tokens_when_no_sampling_config(self):
        tok, eng = _toy(512)
        # max_tokens=3 vem do SAMPLER injetado no construtor — não de sampling_config.
        hawk = LittleHawkInference(tok, eng, sampler=Sampler(SamplingConfig(**_GREEDY)))
        calls = []

        def on_token(text, idx, stats):
            calls.append(stats["token_id"])

        hawk.generate("atencao", panel=False, on_token=on_token)
        # Antes da correção o loop ignorava o sampler e usava 80 hardcoded; aqui
        # a geração deve parar em exatamente 3 tokens (comprovando o fix).
        assert len(calls) == 3

    def test_sampling_config_overrides_sampler(self):
        tok, eng = _toy(512)
        hawk = LittleHawkInference(tok, eng, sampler=Sampler(SamplingConfig(**_GREEDY)))
        calls = []

        def on_token(text, idx, stats):
            calls.append(stats["token_id"])

        # sampling_config explícito prevalece sobre o sampler do construtor.
        hawk.generate(
            "atencao",
            sampling_config=SamplingConfig(max_tokens=1, top_k=1, top_p=1.0, rep_penalty=1.0, temperature=1.0),
            panel=False,
            on_token=on_token,
        )
        assert len(calls) == 1

    def test_speculative_honors_sampler_config(self):
        tok, eng = _toy(512)
        cfg = SamplingConfig(**_GREEDY)
        # Sem sampler no construtor: o caminho speculative deve usar o
        # sampling_config explícito (antes usava o sampler default temp=0.7).
        hawk = LittleHawkInference(tok, eng)
        seq, spec = [], []
        hawk.generate("atencao", sampling_config=cfg, panel=False, on_token=lambda _t, _i, s: seq.append(s["token_id"]))
        hawk.generate(
            "atencao",
            sampling_config=cfg,
            panel=False,
            speculative_k=4,
            on_token=lambda _t, _i, s: spec.append(s["token_id"]),
        )
        assert spec == seq and len(spec) == 3

    def test_speculative_does_not_exceed_max_tokens(self):
        # Rodada com vários drafts aceitos não pode ultrapassar max_tokens
        # (regressão: max_tokens=7 com k=4 emitia 9+ tokens na última rodada).
        tok, eng = _toy(512)
        hawk = LittleHawkInference(tok, eng)
        cfg = SamplingConfig(max_tokens=7, top_k=1, top_p=1.0, rep_penalty=1.0, temperature=1.0)
        prompt = ("memória e atenção fluem pelo cache. " * 12).strip()
        seq, spec = [], []
        hawk.generate(prompt, sampling_config=cfg, panel=False, on_token=lambda _t, _i, s: seq.append(s["token_id"]))
        hawk.generate(
            prompt,
            sampling_config=cfg,
            panel=False,
            speculative_k=4,
            on_token=lambda _t, _i, s: spec.append(s["token_id"]),
        )
        assert len(spec) == len(seq) == 7
        assert spec == seq


class TestNoWindowEngine:
    """Engine sem janela (S=W=max_cap=0, ex.: Rwkv7Engine) não pode estourar o painel."""

    def test_panel_returns_strings_no_zero_division(self):
        tok, _ = _toy(512)
        eng = types.SimpleNamespace(S=0, W=0, max_cap=0, n_layers=2)
        hawk = LittleHawkInference(tok, eng)
        lines = hawk._panel(8, 0, 0.0, "x", 1.0, 0, 2)
        assert isinstance(lines, list)
        assert all(isinstance(x, str) for x in lines)

    def test_generate_with_telemetry_no_zero_division(self):
        # Exercita _panel tanto no loop (step=8 → step>0 and step%8==0) quanto
        # em on_finish (stats["panel"]); com max_cap=0 não pode lançar ZeroDivision.
        class _NoWindow:
            S = 0
            W = 0
            max_cap = 0
            n_layers = 2

            def __init__(self, V):
                self.V = V
                self._lg = np.zeros((1, V), np.float32)
                self._lg[0, 5] = 5.0  # argmax fixo = 5 (≠ eos_id 3, ≠ bos_id 2)

            def init_cache(self):
                return []

            def prefill(self, tokens, caches=None):
                return self._lg.copy(), caches, 0, 0.0

            def step(self, token_id, caches, win_ptr, n_ctx):
                return self._lg.copy(), caches, 0, 0.0

        class _Tel(Telemetry):
            def __init__(self):
                self.panels = []
                self.stats = None

            def on_panel(self, lines):
                self.panels.append(lines)

            def on_finish(self, output, stats):
                self.stats = stats

        tok, _ = _toy(512)
        eng = _NoWindow(V=len(tok.vocab))
        # max_tokens=12 força o passo 8 (panel no loop) e on_finish chama _panel de novo.
        hawk = LittleHawkInference(
            tok,
            eng,
            sampler=Sampler(SamplingConfig(max_tokens=12, top_k=1, top_p=1.0, rep_penalty=1.0, temperature=1.0)),
        )
        tel = _Tel()
        hawk.generate("atencao", telemetry=tel, panel=True)
        assert len(tel.panels) >= 1
        assert tel.stats is not None
        assert isinstance(tel.stats["panel"], list)
        # max_cap<=0 ⇒ nenhum token conta como evicção (guarda no generate).
        assert tel.stats["evictions"] == 0


def test_sampler_masks_forbidden_special_tokens():
    sampler = Sampler(SamplingConfig(temperature=1.0, top_k=0, top_p=1.0, rep_penalty=1.0))
    logits = np.array([100.0, 90.0, 80.0, 1.0], dtype=np.float64)
    token_id = sampler.sample(logits, forbidden_ids={0, 1, 2})
    assert token_id == 3
