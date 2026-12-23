"""Testes do tokenizer e do decode incremental."""

import sys
import json
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runtime.tokenizer import CORPUS, BPETokenizer, StreamDecoder


def _hf_vocab(tokenizer):
    """Vocab de um tokenizers.Tokenizer em qualquer versão.

    tokenizers>=1.0 moveu get_vocab/encode/decode para o CompiledTokenizer
    (mesmo tratamento de runtime/tokenizer.py); em versões antigas o método
    vive no próprio Tokenizer.
    """
    compiled = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
    return compiled.get_vocab()


class TestBPETokenizer:
    def test_roundtrip(self):
        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=512, verbose=False)
        ids = tok.encode("memória e atenção", add_bos=True)
        assert ids[0] == tok.bos_id
        decoded = tok.decode(ids)
        assert "mem" in decoded and "ten" in decoded

    def test_unknown_chars_map_to_unk(self):
        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=256, verbose=False)
        unk = tok.vocab.get(tok.UNK)
        assert unk in tok.encode("zzzqqq ☃☃☃", add_bos=False)

    def test_load_rejects_empty_vocab(self, tmp_path):
        meta = tmp_path / "m_meta.json"
        meta.write_text('{"donor": "X/Y", "vocab": {}, "bos_id": 1, "eos_id": 2}', encoding="utf-8")
        with pytest.raises(RuntimeError, match="Vocabulário vazio"):
            BPETokenizer().load_donor_vocab(str(meta))


class TestLoadDonorVocab:
    """Busca no cache HF: apenas o diretório exato do donor, nunca glob global."""

    @staticmethod
    def _write_hf_tokenizer(home, donor_dir):
        tokenizers = pytest.importorskip("tokenizers")
        t = tokenizers.Tokenizer(tokenizers.models.BPE())
        t.add_tokens(["a", "b"])
        snap = home / ".cache" / "huggingface" / "hub" / donor_dir / "snapshots" / "s1"
        snap.mkdir(parents=True)
        (snap / "tokenizer.json").write_text(t.to_str(), encoding="utf-8")

    @pytest.fixture
    def fake_home(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: home)
        return home

    def test_exact_donor_selected_from_cache(self, fake_home, tmp_path):
        self._write_hf_tokenizer(fake_home, "models--Other--Model")
        meta = tmp_path / "o_meta.json"
        meta.write_text(
            '{"donor": "Other/Model", "vocab": {}, "vocab_size": 2, "bos_id": 1, "eos_id": 2}', encoding="utf-8"
        )
        tok = BPETokenizer()
        tok.load_donor_vocab(str(meta))
        assert tok._hf_tok is not None
        assert len(tok.vocab) == 2

    def test_other_donor_tokenizer_not_selected(self, fake_home, tmp_path):
        self._write_hf_tokenizer(fake_home, "models--Other--Model")
        meta = tmp_path / "x_meta.json"
        meta.write_text('{"donor": "X/Y", "vocab": {}, "bos_id": 1, "eos_id": 2}', encoding="utf-8")
        with pytest.raises(RuntimeError, match="Vocabulário vazio"):
            BPETokenizer().load_donor_vocab(str(meta))

    def test_meta_vocab_used_without_hf_cache(self, fake_home, tmp_path):
        meta = tmp_path / "m_meta.json"
        meta.write_text('{"donor": "X/Y", "vocab": {"a": 0, "b": 1}, "bos_id": 1, "eos_id": 2}', encoding="utf-8")
        tok = BPETokenizer()
        tok.load_donor_vocab(str(meta))
        assert tok._hf_tok is None
        assert tok.vocab == {"a": 0, "b": 1}
        assert tok.id_to_token == {0: "a", 1: "b"}

    def test_hf_vocab_size_mismatch_rejected(self, fake_home, tmp_path):
        # HF com 2 tokens no diretório exato, mas meta declara vocab_size=49152 e não embute vocab
        self._write_hf_tokenizer(fake_home, "models--Other--Model")
        meta = tmp_path / "d_meta.json"
        meta.write_text(
            '{"donor": "Other/Model", "vocab": {}, "vocab_size": 49152, "bos_id": 1, "eos_id": 2}', encoding="utf-8"
        )
        with pytest.raises(RuntimeError, match="Vocabulário vazio"):
            BPETokenizer().load_donor_vocab(str(meta))

    def test_incompatible_hf_falls_back_to_meta_vocab(self, fake_home, tmp_path):
        # HF (2 tokens) incompatível com o vocab embutido (1 token) → usa o meta, _hf_tok=None
        self._write_hf_tokenizer(fake_home, "models--Other--Model")
        meta = tmp_path / "f_meta.json"
        meta.write_text(
            '{"donor": "Other/Model", "vocab": {"a": 0}, "vocab_size": 99, "bos_id": 1, "eos_id": 2}', encoding="utf-8"
        )
        tok = BPETokenizer()
        tok.load_donor_vocab(str(meta))
        assert tok._hf_tok is None
        assert tok.vocab == {"a": 0}


def _donor_tok(mapping):
    tok = BPETokenizer()
    tok._trained = True
    tok._donor_mode = True
    tok.id_to_token = {int(k): v for k, v in mapping.items()}
    return tok


class TestStreamDecoder:
    """’ = U+2019 = E2 80 99 → alfabeto GPT-2: â(chr 226) Ģ(chr 290) Ļ(chr 315)."""

    def test_multibyte_split_across_tokens(self):
        tok = _donor_tok({5: "â", 6: "Ģ", 7: "Ļ", 8: "memory"})
        sd = StreamDecoder(tok)
        assert sd.push(5) == ""  # byte parcial → retido
        assert sd.push(6) == ""  # ainda incompleto
        assert sd.push(7) == "\u2019"  # sequência completa
        assert sd.push(8) == "memory"
        assert sd.flush() == ""

    def test_ascii_passes_through(self):
        tok = _donor_tok({1: "Ġhello", 2: "Ġworld"})
        sd = StreamDecoder(tok)
        assert sd.push(1) + sd.push(2) == " hello world"

    def test_special_token_falls_back_to_literal(self):
        sd = StreamDecoder(_donor_tok({9: "<|im_end|>"}))
        assert sd.push(9) == "<|im_end|>"

    def test_demo_mode_normalizes_markers(self):
        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=512, verbose=False)
        tid = next(i for i, t in tok.id_to_token.items() if t.startswith("▁"))
        out = StreamDecoder(tok).push(tid)
        assert out and not out.startswith("▁")

    def test_unknown_id_returns_empty(self):
        assert StreamDecoder(_donor_tok({})).push(42) == ""


def test_cached_tokenizer_config_overrides_stale_special_ids(tmp_path, monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    home = tmp_path / "home"
    donor_dir = home / ".cache" / "huggingface" / "hub" / "models--Other--Model" / "snapshots" / "s1"
    donor_dir.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    t = tokenizers.Tokenizer(tokenizers.models.BPE())
    t.add_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "hello"])
    t.add_special_tokens(
        [
            tokenizers.AddedToken("<|endoftext|>", special=True),
            tokenizers.AddedToken("<|im_start|>", special=True),
            tokenizers.AddedToken("<|im_end|>", special=True),
        ]
    )
    (donor_dir / "tokenizer.json").write_text(t.to_str(), encoding="utf-8")
    (donor_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>"}),
        encoding="utf-8",
    )
    vocab = _hf_vocab(t)
    meta = tmp_path / "stale_meta.json"
    meta.write_text(
        json.dumps(
            {
                "donor": "Other/Model",
                "vocab": vocab,
                "vocab_size": len(vocab),
                "bos_id": 1,
                "eos_id": 2,
            }
        ),
        encoding="utf-8",
    )
    tok = BPETokenizer()
    tok.load_donor_vocab(str(meta))
    assert tok.bos_id == vocab["<|endoftext|>"]
    assert tok.eos_id == vocab["<|endoftext|>"]


@pytest.mark.parametrize("cached", [True, False], ids=["hf-cache", "meta-only"])
def test_only_special_tokens_are_marked(tmp_path, monkeypatch, cached):
    tokenizers = pytest.importorskip("tokenizers")
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    t = tokenizers.Tokenizer(tokenizers.models.BPE())
    t.add_special_tokens(["<|im_end|>"])
    t.add_tokens(["<>", "<()>", "<tool_call>"])
    if cached:
        donor_dir = home / ".cache/huggingface/hub/models--Other--Model/snapshots/s1"
        donor_dir.mkdir(parents=True)
        (donor_dir / "tokenizer.json").write_text(t.to_str(), encoding="utf-8")
    vocab = _hf_vocab(t)
    meta = tmp_path / "m_meta.json"
    meta.write_text(json.dumps({"donor": "Other/Model", "vocab": vocab, "vocab_size": len(vocab)}), encoding="utf-8")
    tok = BPETokenizer()
    tok.load_donor_vocab(str(meta))
    assert tok.special_token_ids == {vocab["<|im_end|>"]}
