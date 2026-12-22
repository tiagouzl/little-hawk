"""
runtime/tokenizer.py — BPETokenizer para Little Hawk
"""
import re, json, codecs
from collections import Counter
from typing import Dict, List, Tuple
from pathlib import Path
import numpy as np

CORPUS = """
atenção e memória são os pilares da inteligência
o modelo aprende a focar no que importa
tokens fluem pelo cache como água por uma calha
o sink ancora a corrente de informação
cada palavra carrega contexto do passado
o gradiente descobre o caminho de menor resistência
a janela desliza mas o fio terra permanece
entropia mede a surpresa de cada símbolo
compressão é encontrar padrões no caos
silêncio também é informação quando o canal é conhecido
a rede neural transforma texto em pensamento
pesos são a memória destilada do treino
atenção causal olha apenas para o passado
memória constante permite geração infinita
o ponteiro circular avança sem crescer
inferência na borda requer eficiência máxima
linguagem emerge da composição de padrões simples
bits e tokens são faces da mesma moeda
""".strip()

class BPETokenizer:
    PAD="<pad>";UNK="<unk>";BOS="<bos>";EOS="<eos>";SPACE="▁"
    def __init__(self):
        self.vocab:dict[str,int]={};self.id_to_token:dict[int,str]={}
        self.merges:list[tuple]=[];self._trained=False
        self._donor_mode=False;self.bos_id=1;self.eos_id=2
        self.chat_template=None;self.special_token_ids=set()
    def _pretokenize(self,text):
        return [[self.SPACE]+list(w) for w in re.findall(r"\w+|[^\w\s]",text.lower(),re.UNICODE)]
    @staticmethod
    def _count_pairs(vw):
        p=Counter()
        for ws,f in vw.items():
            s=ws.split()
            for i in range(len(s)-1):p[(s[i],s[i+1])]+=f
        return p
    @staticmethod
    def _merge_pair(pair,vw):
        a,b=pair;bg=re.escape(f"{a} {b}");mg=f"{a}{b}"
        return {re.sub(bg,mg,w):f for w,f in vw.items()}
    def train(self, corpus, vocab_size=512, verbose=True, progress_callback=None):
        """
        Treina o tokenizer BPE.
        - verbose: se True, chama progress_callback (se fornecido) ou não faz prints.
        - progress_callback: função opcional chamada a cada progresso relevante.
        """
        wl = self._pretokenize(corpus)
        wf = Counter()
        for w in wl:
            wf[" ".join(w)] += 1
        base = set()
        for w in wf:
            base.update(w.split())
        sp = [self.PAD, self.UNK, self.BOS, self.EOS]
        at = sp + sorted(base)
        vw = dict(wf)
        nm = max(0, vocab_size - len(at))
        self.merges = []
        if verbose and progress_callback:
            progress_callback("start", {"corpus_len": len(corpus), "n_words": len(wf), "vocab_size": vocab_size})
        for step in range(nm):
            pairs = self._count_pairs(vw)
            if not pairs:
                break
            best = pairs.most_common(1)[0][0]
            vw = self._merge_pair(best, vw)
            self.merges.append(best)
            at.append(f"{best[0]}{best[1]}")
            if verbose and progress_callback and step % 50 == 0:
                progress_callback("step", {"step": step, "nm": nm, "pair": best})
        if verbose and progress_callback:
            progress_callback("end", {"n_merges": len(self.merges), "nm": nm, "vocab_size": len(at)})
        self.vocab = {t: i for i, t in enumerate(at)}
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.bos_id = self.vocab.get(self.BOS, 1)
        self.eos_id = self.vocab.get(self.EOS, 2)
        self._trained = True
    def _tok_word(self,word):
        syms=list(word)
        for a,b in self.merges:
            i,new=0,[]
            while i<len(syms):
                if i<len(syms)-1 and syms[i]==a and syms[i+1]==b:new.append(f"{a}{b}");i+=2
                else:new.append(syms[i]);i+=1
            syms=new
        return syms
    @staticmethod
    def _bytes_to_unicode():
        """Tabela GPT-2: byte → caractere Unicode para byte-level BPE."""
        bs=(list(range(ord("!"),ord("~")+1))+
            list(range(ord("¡"),ord("¬")+1))+
            list(range(ord("®"),ord("ÿ")+1)))
        cs=bs[:]
        n=0
        for b in range(256):
            if b not in bs:bs.append(b);cs.append(256+n);n+=1
        return {b:chr(c) for b,c in zip(bs,cs)}

    def _encode_donor(self,text):
        """
        Encode correto para SmolLM/GPT-2 byte-level BPE:
        1. UTF-8 bytes do texto
        2. Cada byte → caractere Unicode via tabela GPT-2
        3. Espaços → prefixo Ġ  (byte 32 → U+0120)
        4. Greedy longest-match no vocabulário
        """
        b2u=self._bytes_to_unicode()
        unk=self.vocab.get(self.UNK,0)
        ids=[self.bos_id]
        # Marca espaços como Ġ (exatamente como o GPT-2 pretokenizer)
        words=re.findall(r"\s?\S+|\s",text)
        for word in words:
            # Converte cada byte da palavra para o char unicode correspondente
            encoded="".join(b2u[b] for b in word.encode("utf-8"))
            # Greedy match mais longo no vocab
            i=0
            while i<len(encoded):
                # Tenta do maior para o menor
                matched=False
                for end in range(len(encoded),i,-1):
                    tok=encoded[i:end]
                    if tok in self.vocab:
                        ids.append(self.vocab[tok]);i=end;matched=True;break
                if not matched:
                    ids.append(unk);i+=1
        return ids
    def encode(self,text,add_bos=True):
        assert self._trained
        if self._donor_mode:
            if getattr(self,"_hf_tok",None):
                # SmolLM é GPT-2 style: sem BOS explícito
                # <|endoftext|> é separador de documento, não âncora
                return self._hf_tok.encode(text).ids
            return self._encode_donor(text)
        unk=self.vocab.get(self.UNK,0);ids=[self.vocab[self.BOS]] if add_bos else []
        for w in self._pretokenize(text):ids.extend(self.vocab.get(t,unk) for t in self._tok_word(w))
        return ids
    def decode(self,ids):
        if self._donor_mode and getattr(self,"_hf_tok",None):
            return self._hf_tok.decode(ids)
        text="".join(self.id_to_token.get(i,self.UNK) for i in ids)
        for sp in [self.PAD,self.UNK,self.BOS,self.EOS]:text=text.replace(sp,"")
        text=text.replace("Ċ","\n").replace("Ġ"," ").replace(self.SPACE," ")
        return text.strip()
    @staticmethod
    def _find_hf_tokenizer(donor):
        # Busca apenas no diretório exato do donor no cache HF (nunca glob global)
        import glob
        from pathlib import Path
        _donor=str(donor).replace("/","--")
        return sorted(glob.glob(str(Path.home())+f"/.cache/huggingface/hub/models--{_donor}/**/tokenizer.json",recursive=True))
    def load_donor_vocab(self,meta_path):
        with open(meta_path,encoding="utf-8") as f:meta=json.load(f)
        self.bos_id=int(meta.get("bos_id",1));self.eos_id=int(meta.get("eos_id",2))
        self.chat_template=meta.get("chat_template")
        self._hf_tok=None
        raw=meta.get("vocab",{})
        # Tokenizer.json exato do donor no cache HF é a fonte preferida; fallback: vocab embutido no meta
        hits=self._find_hf_tokenizer(meta.get("donor","HuggingFaceTB/SmolLM-135M"))
        hf_vocab=None
        hf_config={}
        if hits:
            # tokenizer_config.json é a fonte de verdade para BOS/EOS e chat template.
            config_path=Path(hits[0]).with_name("tokenizer_config.json")
            if config_path.exists():
                try:
                    with open(config_path,encoding="utf-8") as f:
                        hf_config=json.load(f)
                    self.chat_template=hf_config.get("chat_template") or self.chat_template
                except (OSError,ValueError,TypeError) as exc:
                    import warnings
                    warnings.warn(f"Não foi possível ler tokenizer_config.json: {exc}")
            try:
                from tokenizers import Tokenizer as HFTok
                hf=HFTok.from_file(hits[0])
                if hasattr(hf,"compile"):
                    hf=hf.compile()  # tokenizers>=1.0: get_vocab/encode/decode só no CompiledTokenizer
                # Consistência: compara com o vocab embutido no meta (mesma origem) ou, se vazio,
                # com vocab_size. Divergência → tokenizer.json estranho/corrompido, descarta.
                ref=len(raw) if raw else meta.get("vocab_size")
                if not (isinstance(ref,int) and not isinstance(ref,bool)) or len(hf.get_vocab())==ref:
                    hf_vocab=hf.get_vocab()
                    self._hf_tok=hf
                else:
                    import warnings
                    warnings.warn(f"tokenizer.json de '{hits[0]}' tem {len(hf.get_vocab())} tokens != {ref}; usando vocab do meta")
            except ImportError:
                pass
        if hf_vocab:
            self.vocab=hf_vocab
            self.id_to_token={int(i):str(t) for t,i in hf_vocab.items()}
        elif raw:
            self.vocab={str(t):int(i) for t,i in raw.items()}
            self.id_to_token={int(i):str(t) for t,i in self.vocab.items()}
        else:
            raise RuntimeError(
                f"Vocabulário vazio: '{meta_path}' não embute 'vocab' e o "
                f"tokenizer.json do doador '{meta.get('donor')}' não está no cache HF "
                f"(ou é incompatível com o meta). "
                f"Rode novamente o script de transplant para regenerar o _meta.json.")
        def _token_content(value):
            return value.get("content") if isinstance(value,dict) else value
        bos_token=_token_content(hf_config.get("bos_token"))
        eos_token=_token_content(hf_config.get("eos_token"))
        if bos_token in self.vocab:
            configured_bos=int(self.vocab[bos_token])
            if configured_bos != self.bos_id:
                import warnings
                warnings.warn(f"bos_id do meta ({self.bos_id}) diverge do tokenizer ({configured_bos}); corrigindo")
            self.bos_id=configured_bos
        if eos_token in self.vocab:
            configured_eos=int(self.vocab[eos_token])
            if configured_eos != self.eos_id:
                import warnings
                warnings.warn(f"eos_id do meta ({self.eos_id}) diverge do tokenizer ({configured_eos}); corrigindo")
            self.eos_id=configured_eos
        self._trained=True;self._donor_mode=True
        self.special_token_ids=self._donor_special_ids(hits[0] if hf_vocab else None,hf_config)
    def _donor_special_ids(self,tokenizer_path,hf_config)->set[int]:
        """Só o que o doador marca como special: "<>" e afins são texto comum."""
        added=[]
        if tokenizer_path:
            with open(tokenizer_path,encoding="utf-8") as f:added=json.load(f).get("added_tokens",[])
        if not added:
            added=list(hf_config.get("added_tokens_decoder",{}).values())
        if added:
            return {self.vocab[t["content"]] for t in added if t.get("special") and t.get("content") in self.vocab}
        # Sem metadados do doador: apenas o formato inequívoco <|...|>
        return {i for t,i in self.vocab.items() if t.startswith("<|") and t.endswith("|>")}
    def save(self,path):
        with open(path,"w",encoding="utf-8") as f:json.dump({"vocab":self.vocab,"merges":self.merges},f,ensure_ascii=False,indent=2)
    def load(self,path):
        with open(path,encoding="utf-8") as f:d=json.load(f)
        self.vocab=d["vocab"];self.id_to_token={int(i):t for t,i in self.vocab.items()}
        self.merges=[tuple(m) for m in d["merges"]];self.bos_id=self.vocab.get(self.BOS,1)
        self.eos_id=self.vocab.get(self.EOS,2);self._trained=True
        self.special_token_ids={self.vocab[t] for t in (self.PAD,self.UNK,self.BOS,self.EOS) if t in self.vocab}

class StreamDecoder:
    """Decodificação token a token sem quebrar UTF-8 multibyte.

    Problema: em byte-level BPE, um caractere como ’ (U+2019, 3 bytes) pode
    ser dividido entre dois tokens. Decodificar cada token isoladamente
    produz mojibake ('âĢĻ'). Solução: reconstruir os bytes crus de cada
    token via tabela reversa GPT-2 e alimentar um decoder UTF-8 incremental,
    que retém sequências parciais até ficarem completas.
    """
    def __init__(self,tok):
        self.tok=tok
        self.u2b={v:k for k,v in BPETokenizer._bytes_to_unicode().items()}
        self.dec=codecs.getincrementaldecoder("utf-8")(errors="replace")
    def push(self,tid:int)->str:
        ts=self.tok.id_to_token.get(tid)
        if not ts:return ""
        if not self.tok._donor_mode:
            # Modo demo: cada token é uma peça inteira de caractere(s)
            return ts.replace("Ġ"," ").replace("Ċ","\n").replace(BPETokenizer.SPACE," ")
        try:
            raw=bytes(self.u2b[c] for c in ts)
        except KeyError:
            # Token especial/não byte-level (<|im_end|>, etc.) → literal UTF-8
            raw=ts.encode("utf-8")
        return self.dec.decode(raw)
    def flush(self)->str:
        return self.dec.decode(b"",final=True)