"""
engine/engine.py — MultiLayerEngine para Little Hawk
"""
import copy
import os
import warnings
import zipfile
import zlib

import numpy as np
from . import probe
from .transformer import LlamaLayer
from .mojo_kernels import prefill_layer_forward


def _npz_shapes(path):
    """Shapes lidos só do cabeçalho de cada .npy do .npz (não materializa os arrays)."""
    fmt = np.lib.format
    readers = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
    shapes = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                version = fmt.read_magic(f)
                if version not in readers:
                    raise ValueError(f"Pesos inválidos em '{path}': {name} usa .npy {version} não suportado")
                shape, _, dtype = readers[version](f)
            if dtype.hasobject:
                raise ValueError(f"Pesos inválidos em '{path}': {name} contém objetos Python")
            shapes[name[:-4]] = shape
    return shapes


# Cores para output (temporário, até mover para utils)


class MultiLayerEngine:
    supports_verify_chunk = True  # opt-in para speculative (engine/speculative.py)

    def __init__(self,d_model=128,n_heads=4,n_layers=2,sink_size=4,window_size=28,vocab_size=512,rope_base=10000.0,seed=42,eviction="fifo",n_kv_heads=None,init_weights=True):
        env_kv = os.getenv("LITTLE_HAWK_N_KV_HEADS")
        if n_kv_heads is None and env_kv is not None and env_kv != "":
            n_kv_heads = int(env_kv)
        self._n_kv_heads_req = n_kv_heads  # None = MHA clássico; load_weights resolve vs meta
        self.d_model=d_model;self.n_heads=n_heads;self.d_k=d_model//n_heads
        self.n_kv_heads=n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_kv_heads<1 or self.n_heads%self.n_kv_heads:
            raise ValueError(f"n_kv_heads={self.n_kv_heads} não divide n_heads={self.n_heads}")
        self.n_layers=n_layers;self.S=sink_size;self.W=window_size
        self.max_cap=sink_size+window_size;self.V=vocab_size;self.bos_id=1;self.eos_id=2
        self.eviction_name = eviction
        self.eviction = None
        if eviction == "nexus":
            from .eviction import NexusEviction
            self.eviction = NexusEviction(S=sink_size, W=window_size, seed=seed)
        elif eviction == "nexus-salience":
            from .eviction import NexusSalienceEviction
            self.eviction = NexusSalienceEviction(S=sink_size, W=window_size, seed=seed)
        # Logits do passo anterior → surprisal do token atual na chegada (só modos salience)
        self._prev_logits = None
        self._scores_err_warned = False
        # init_weights=False: quem vai chamar load_weights não paga por pesos aleatórios
        self.embed=self.W_lm=self.W_lm_t=self.norm_w=None
        self.layers=[]
        if init_weights:
            rng=np.random.default_rng(seed);s=0.02
            self.embed=rng.normal(0,s,(vocab_size,d_model)).astype(np.float32)
            self.W_lm=rng.normal(0,s,(d_model,vocab_size)).astype(np.float32)
            self.W_lm_t=np.ascontiguousarray(self.W_lm.T)  # [V,d] p/ sgemv rápido no step
            self.norm_w=np.ones(d_model,dtype=np.float32)
            self.layers=[]
            for _ in range(n_layers):
                inter=d_model*4
                self.layers.append(LlamaLayer(
                    W_q=rng.normal(0,s,(d_model,d_model)).astype(np.float32),
                    W_k=rng.normal(0,s,(self.n_kv_heads*self.d_k,d_model)).astype(np.float32),
                    W_v=rng.normal(0,s,(self.n_kv_heads*self.d_k,d_model)).astype(np.float32),
                    W_o=rng.normal(0,s,(d_model,d_model)).astype(np.float32),
                    rms_attn=np.ones(d_model,np.float32),
                    gate=rng.normal(0,s,(inter,d_model)).astype(np.float32),
                    up=rng.normal(0,s,(inter,d_model)).astype(np.float32),
                    down=rng.normal(0,s,(d_model,inter)).astype(np.float32),
                    rms_ffn=np.ones(d_model,np.float32),n_heads=n_heads,d_k=self.d_k,n_kv_heads=self.n_kv_heads))
        self._init_rope(rope_base);self._init_idx()
    def _init_rope(self,base):
        i=np.arange(0,self.d_k,2,dtype=np.float32);self.inv_freq=1.0/(base**(i/self.d_k))
        # Tabela de cos/sin por posição (0..max_cap-1): evita recalcular trig
        # e concatenar as metades a cada camada/token no decode.
        ang=np.outer(np.arange(self.max_cap,dtype=np.float32),self.inv_freq)
        self._rope_cos=np.cos(ang);self._rope_sin=np.sin(ang)
    def _init_idx(self):
        self.wbi=np.arange(self.W,dtype=np.int64);self.si=np.arange(self.S,dtype=np.int64)
    def load_weights(self,path):
        """Transacional: qualquer falha deixa o motor exatamente como estava.

        Ao recarregar um motor já carregado, pesos antigos e novos coexistem até o fim.
        """
        staged=copy.copy(self)
        try:
            staged._load_into(path)
        except (zipfile.BadZipFile,zlib.error,EOFError) as e:
            raise ValueError(f"Pesos inválidos em '{path}': arquivo corrompido ({e})") from e
        self.__dict__.update(staged.__dict__)

    def _load_into(self,path):
        data=np.load(path,allow_pickle=False)
        shapes=_npz_shapes(path)
        self.d_model=int(data["_meta_d_model"]);self.n_heads=int(data["_meta_n_heads"])
        self.d_k=self.d_model//self.n_heads;self.n_layers=int(data["_meta_n_layers"])
        self.V=int(data["_meta_vocab_size"]);self.bos_id=int(data["_meta_bos_id"])
        self.eos_id=int(data["_meta_eos_id"]);rope_base=float(data["_meta_rope_base"])
        req = self._n_kv_heads_req
        if req is None:
            # Sem pedido explícito: K/V nativos (GQA) se revelam pelo shape de W_k
            rows = shapes["L0_W_k"][0] if shapes.get("L0_W_k") else self.d_model
            native = 0 < rows < self.d_model and rows % self.d_k == 0
            req = rows // self.d_k if native else self.n_heads
        self.n_kv_heads = int(req)
        if self.n_kv_heads<1 or self.n_heads%self.n_kv_heads:
            raise ValueError(f"n_kv_heads={self.n_kv_heads} não divide n_heads={self.n_heads}")
        # ── Validação de integridade: chaves presentes + shapes coerentes ────
        expected={"embed":(self.V,self.d_model),"lm_head":(self.V,self.d_model),
                  "norm_w":(self.d_model,)}
        errs=[]
        for i in range(self.n_layers):
            expected.update({f"L{i}_W_{n}":(self.d_model,self.d_model) for n in "qo"})
            for n in ("W_k","W_v"):
                if f"L{i}_{n}" not in shapes:
                    errs.append(f"ausente: L{i}_{n}")
                elif shapes[f"L{i}_{n}"] not in (
                    (self.d_model,self.d_model),
                    (self.n_kv_heads*self.d_k,self.d_model),
                ):
                    errs.append(f"L{i}_{n}: shape {shapes[f'L{i}_{n}']} ≠ esperado "
                                f"({self.d_model},{self.d_model}) ou ({self.n_kv_heads*self.d_k},{self.d_model})")
            expected.update({f"L{i}_rms_{n}":(self.d_model,) for n in ("attn","ffn")})
            expected.update({f"L{i}_{n}":None for n in ("gate","up","down")})
            for n in ("b_q","b_k","b_v"):
                if f"L{i}_{n}" not in shapes:continue
                if n=="b_q":
                    expected[f"L{i}_{n}"]=(self.d_model,)
                elif shapes[f"L{i}_{n}"] not in ((self.d_model,),(self.n_kv_heads*self.d_k,)):
                    errs.append(f"L{i}_{n}: shape {shapes[f'L{i}_{n}']} ≠ esperado "
                                f"({self.d_model},) ou ({self.n_kv_heads*self.d_k},)")
        for key,shape in expected.items():
            if key not in shapes:errs.append(f"ausente: {key}");continue
            if shape is None:continue
            got=shapes[key]
            if got!=shape:errs.append(f"{key}: shape {got} ≠ esperado {shape}")
        inter=None
        for i in range(self.n_layers):
            g=shapes.get(f"L{i}_gate");d=shapes.get(f"L{i}_down")
            if g is None or d is None:continue  # ausência já registrada acima
            if len(g)!=2 or len(d)!=2 or g[1]!=self.d_model or d[0]!=self.d_model or g[0]!=d[1]:
                errs.append(f"L{i}: gate{g}/down{d} incoerentes com d_model={self.d_model}");continue
            if inter is None:inter=g[0]
            elif g[0]!=inter:errs.append(f"L{i}: intermediate {g[0]} ≠ {inter} (L0)")
            if shapes.get(f"L{i}_up")!=g:
                errs.append(f"L{i}_up: shape {shapes.get(f'L{i}_up')} ≠ esperado {g}")
        if errs:
            raise ValueError(f"Pesos inválidos em '{path}':\n  "+"\n  ".join(errs[:12])
                             +(f"\n  … +{len(errs)-12} erros" if len(errs)>12 else ""))
        # Solta as referências da cópia; o motor original só muda no sucesso
        self.embed=self.W_lm=self.W_lm_t=self.norm_w=None
        self.layers=[]
        self.embed=data["embed"].astype(np.float32,copy=False)
        lm=data["lm_head"].astype(np.float32,copy=False)   # [V,d] como salvo pelo transplant
        self.W_lm=lm.T                          # [d,V] mantido p/ compatibilidade
        self.W_lm_t=np.ascontiguousarray(lm)    # já contíguo do npz — sgemv rápido
        self.norm_w=data["norm_w"].astype(np.float32,copy=False)
        keys=set(data.keys())
        for i in range(self.n_layers):
            bq=data[f"L{i}_b_q"].astype(np.float32,copy=False) if f"L{i}_b_q" in keys else None
            bk=data[f"L{i}_b_k"].astype(np.float32,copy=False) if f"L{i}_b_k" in keys else None
            bv=data[f"L{i}_b_v"].astype(np.float32,copy=False) if f"L{i}_b_v" in keys else None
            self.layers.append(LlamaLayer(
                W_q=data[f"L{i}_W_q"].astype(np.float32,copy=False),W_k=self._take_kv_heads(data[f"L{i}_W_k"].astype(np.float32,copy=False)),
                W_v=self._take_kv_heads(data[f"L{i}_W_v"].astype(np.float32,copy=False)),W_o=data[f"L{i}_W_o"].astype(np.float32,copy=False),
                rms_attn=data[f"L{i}_rms_attn"].astype(np.float32,copy=False),
                gate=data[f"L{i}_gate"].astype(np.float32,copy=False),up=data[f"L{i}_up"].astype(np.float32,copy=False),
                down=data[f"L{i}_down"].astype(np.float32,copy=False),rms_ffn=data[f"L{i}_rms_ffn"].astype(np.float32,copy=False),
                n_heads=self.n_heads,d_k=self.d_k,b_q=bq,
                b_k=self._take_kv_heads(bk) if bk is not None else None,
                b_v=self._take_kv_heads(bv) if bv is not None else None,
                n_kv_heads=self.n_kv_heads))
        self._init_rope(rope_base);self._init_idx()
        # Re-inicializa evicção com novo S/W se necessário (ex: demo 28 → real 508)
        if self.eviction_name == "nexus":
            from .eviction import NexusEviction
            self.eviction = NexusEviction(S=self.S, W=self.W, seed=42)
        elif self.eviction_name == "nexus-salience":
            from .eviction import NexusSalienceEviction
            self.eviction = NexusSalienceEviction(S=self.S, W=self.W, seed=42)
          # Removido print direto para manter núcleo limpo
    def _take_kv_heads(self, w):
        """Fatia K/V expandidos pelo transplante (np.repeat por grupo) para n_kv_heads nativo."""
        if w.shape[0] == self.n_kv_heads * self.d_k:
            return np.ascontiguousarray(w)
        g = self.n_heads // self.n_kv_heads
        return np.ascontiguousarray(w.reshape(self.n_kv_heads, g, -1)[:, 0].reshape(
            (self.n_kv_heads * self.d_k,) + w.shape[1:]))

    def init_cache(self):
        sh=(1,self.n_kv_heads,self.max_cap,self.d_k)
        # Política de evicção reseta junto — evita contaminação entre gerações
        if self.eviction is not None and hasattr(self.eviction, "reset"):
            self.eviction.reset()
        # Cadeia de surprisal recomeça a cada geração
        self._prev_logits = None
        return [(np.zeros(sh,np.float32),np.zeros(sh,np.float32)) for _ in range(self.n_layers)]
    _rms_norm = staticmethod(LlamaLayer._rms_norm)
    def _salience_of(self, token_id):
        """-log P(token | contexto anterior) a partir dos logits do passo anterior."""
        if self._prev_logits is None:
            return 0.0
        lg = self._prev_logits.reshape(-1).astype(np.float64)
        m = lg.max()
        lse = np.log(np.exp(lg - m).sum()) + m
        return float(-(lg[token_id] - lse))

    def _on_scores_error(self,e,at):
        """update_scores nunca derruba o decode, mas a falha deixa de ser silenciosa."""
        if probe.ON:
            probe.emit("evict.scores_error",err=repr(e),at_shape=tuple(getattr(at,"shape",())))
        if not self._scores_err_warned:
            self._scores_err_warned=True
            warnings.warn(f"eviction.update_scores falhou ({type(e).__name__}: {e}); scores não atualizados",
                          RuntimeWarning,stacklevel=2)

    def step(self,token_id,caches,win_ptr,n_ctx):
        _ts=probe.now() if probe.ON else 0
        x=self.embed[token_id][np.newaxis,np.newaxis,:]
        sm0=0.0;new_caches=[]
        # Evicção Nexus: escolhe vítima por score e fornece o ctx real (ordem de recência)
        slot_override = None;ctx_override = None;ev_win_ptr = win_ptr
        salience_aware = self.eviction is not None and hasattr(self.eviction, "set_salience")
        if salience_aware:
            # Surprisal do token ATUAL vem dos logits do passo anterior (disponível na chegada)
            sal = self._salience_of(token_id)
        if self.eviction is not None and n_ctx > self.S:
            # A partir do fim dos sinks a política rastreia toda escrita (fill ou reservoir)
            slot_override, ev_win_ptr = self.eviction.next_slot(n_ctx)
            if n_ctx > self.max_cap:
                # Estacionária: leitura também vem da política (ordem real de recência)
                ctx_override = self.eviction.ctx_array()
            if salience_aware and slot_override is not None:
                self.eviction.set_salience(int(slot_override), sal)
        # Contexto e tabelas RoPE das chaves não dependem da camada: calcula 1×/token
        prep = self.layers[0]._prepare_attend(n_ctx, win_ptr, self.S, self.W, self.max_cap,
                                              self.wbi, self.si, ctx_override, self._rope_cos, self._rope_sin)
        for li,layer in enumerate(self.layers):
            kc,vc=caches[li]
            _tl=probe.now() if probe.ON else 0
            res = layer.attn_step(x,kc,vc,win_ptr,self.inv_freq,
                                          self.S,self.W,self.max_cap,
                                          self.wbi,self.si,n_ctx,
                                          slot_override=slot_override,ctx_override=ctx_override,
                                          rope_cos=self._rope_cos,rope_sin=self._rope_sin,
                                          prep=prep,need_attn=(li==0))
            # Compat: attn_step agora retorna 5 valores (out, kc, vc, sm, at); antigos retornavam 4
            if len(res) == 5:
                ao,kc,vc,sm,at = res
            else:
                ao,kc,vc,sm = res
                at = None
            if _tl:_ta=probe.now()
            x=x+ao;x=x+layer.ffn(x);new_caches.append((kc,vc))
            if _tl:
                _tf=probe.now()
                probe.emit("layer.attn",layer=li,dur_ns=_ta-_tl)
                probe.emit("layer.ffn",layer=li,dur_ns=_tf-_ta)
            if li==0:
                sm0=sm
                # Atualiza scores do reservoir com pesos de atenção da camada 0
                if self.eviction is not None and at is not None:
                    if ctx_override is None:
                        # FIFO: reconstrói ctx como em transformer.py
                        n_sink = min(n_ctx, self.S); n_win = max(0, min(n_ctx-self.S, self.W))
                        if n_win < self.W:
                            win_ctx = np.arange(self.S, self.S+n_win, dtype=np.int64)
                        else:
                            win_ctx = (self.wbi+win_ptr+1)%self.W+self.S
                        score_ctx = np.concatenate([self.si[:n_sink], win_ctx])
                    else:
                        score_ctx = ctx_override
                    try:
                        self.eviction.update_scores(score_ctx, at)
                    except Exception as e:
                        self._on_scores_error(e, at)
        _th=probe.now() if probe.ON else 0
        xn=self._rms_norm(x[:,0,:],self.norm_w)
        # lm_head via [V,d] contígua: sgemv orientado a linhas (~8ms vs ~14ms)
        logits=(self.W_lm_t @ xn[0].reshape(-1,1)).T
        if _th:probe.emit("lm_head",dur_ns=probe.now()-_th)
        if salience_aware:
            self._prev_logits = logits  # prediz o próximo token — cadeia de surprisal
        if self.eviction is not None and n_ctx > self.max_cap:
            new_win_ptr = ev_win_ptr
        else:
            # win_ptr só avança quando estamos na fase de janela
            new_win_ptr=(win_ptr+1)%self.W if n_ctx>self.S else win_ptr
        if _ts:probe.emit("step",n_ctx=n_ctx,dur_ns=probe.now()-_ts,evict=self.eviction_name)
        return logits,new_caches,new_win_ptr,sm0
    def prefill(self,tokens,caches=None):
        """Forward batched do prompt.

        T ≤ max_cap: um único forward GEMM com máscara causal (TTFT 10-20× menor).
        T > max_cap: chunked — primeiro max_cap batched (fill) + restante sequencial
        via step() com cache circular/position freeze. Estado final bit-a-bit
        equivalente ao loop de steps. Retorna (logits_do_último_token, caches, win_ptr, sm0).
        """
        ids=np.asarray(tokens,dtype=np.int64);T=int(ids.size)
        if T==0:
            caches=caches or self.init_cache()
            return np.zeros((1,self.V),np.float32),caches,0,0.0
        # Chunked para prompts maiores que a janela
        if T>self.max_cap:
            # Primeiro chunk batched (fill)
            logits,caches,win_ptr,sm=self.prefill(ids[:self.max_cap],caches)
            n_ctx=self.max_cap
            for tid in ids[self.max_cap:]:
                n_ctx+=1
                logits,caches,win_ptr,sm=self.step(int(tid),caches,win_ptr,n_ctx)
            return logits,caches,win_ptr,sm
        caches=caches or self.init_cache()
        x=self.embed[ids][np.newaxis]                      # [1,T,d]
        sm0=0.0;new_caches=[]
        pos=np.arange(T,dtype=np.int64)
        causal=np.tril(np.ones((T,T),dtype=bool))
        for li,layer in enumerate(self.layers):
            kc,vc=caches[li]
            # Forward do prefill (RMSNorm+QKV, atenção causal, FFN) isolado em
            # engine/mojo_kernels.py -- NumPy puro por padrão, kernel Mojo quando
            # LITTLE_HAWK_MOJO_PREFILL=1 e o binding estiver disponível.
            x,k_new,v_new,sm=prefill_layer_forward(x,layer,pos,self.inv_freq,causal,T,self.n_heads,self.d_k,self.d_model)
            # fase fill: slots 0..T-1 (sequenciais), imutáveis adiante
            kc[0,:,:T,:]=k_new;vc[0,:,:T,:]=v_new
            if li==0:sm0=sm
            new_caches.append((kc,vc))
        xn=self._rms_norm(x[0,-1],self.norm_w)
        logits=(self.W_lm_t@xn.reshape(-1,1)).T
        new_win_ptr=(T-self.S)%self.W if T>self.S else 0
        # Saliência por posição: logits completos [T,V] só no modo salience (custo extra
        # de um GEMM [T,d]@[d,V] aceitável só quando o sinal é usado)
        if self.eviction is not None and hasattr(self.eviction, "set_salience"):
            xn_all = self._rms_norm(x[0], self.norm_w)              # [T,d]
            lg_all = xn_all @ self.W_lm_t.T                          # [T,V]
            m = lg_all.max(axis=-1, keepdims=True)
            lsm = lg_all - m
            lsm = lsm - np.log(np.exp(lsm).sum(axis=-1, keepdims=True))
            # posição i prevê ids[i+1] → slot i+1 recebe -logp; BOS (slot 0) fica 0
            slots = np.arange(1, T, dtype=np.int64)
            vals = -lsm[np.arange(T - 1), ids[1:]]
            self.eviction.set_salience_array(slots, vals)
        # Sincroniza política de evicção com o estado pós-fill (slots S..T-1 vivos, em ordem)
        if self.eviction is not None and hasattr(self.eviction, "sync_after_fill"):
            self.eviction.sync_after_fill(T)
        if hasattr(self.eviction, "set_salience"):
            self._prev_logits = logits  # cadeia continua nos steps pós-fill
        return logits,new_caches,new_win_ptr,sm0