"""
engine/transformer.py — LlamaLayer para Little Hawk
"""
import math
import numpy as np
from .jit_kernels import _jit_rms_norm, _jit_silu_mul, _rope_numpy, _rope_apply

def _gqa_split(t, n_kv):
    """(B,H,...) → (B,n_kv,H/n_kv,...): grupos contíguos, como o `np.repeat` do transplante."""
    return t.reshape(t.shape[0], n_kv, t.shape[1] // n_kv, *t.shape[2:])


def _attn_scores(q, k, n_kv):
    """q (B,H,P,D), k (B,n_kv,L,D) → (B,H,P,L) sem expandir K em memória."""
    if n_kv == q.shape[1]:
        return q @ k.transpose(0, 1, 3, 2)
    return (_gqa_split(q, n_kv)[..., None, :] @ k.transpose(0, 1, 3, 2)[:, :, None, None]
            ).reshape(q.shape[0], q.shape[1], q.shape[2], k.shape[2])


def _attn_mix(at, v, n_kv):
    """at (B,H,P,L), v (B,n_kv,L,D) → (B,H,P,D) sem expandir V em memória."""
    if n_kv == at.shape[1]:
        return at @ v
    return (_gqa_split(at, n_kv)[..., None, :] @ v[:, :, None, None]
            ).reshape(at.shape[0], at.shape[1], at.shape[2], v.shape[3])


def _rope_tables(ctx, pos_ctx, pos_q, rope_cos, rope_sin, n_slots):
    """Fatiad/coleta as tabelas cos/sin das chaves (e da query) para uma ordem ctx."""
    if ctx.size == n_slots:
        pos_by_slot = np.empty(ctx.size, dtype=np.int64)
        pos_by_slot[ctx] = pos_ctx
        cos_k = rope_cos[pos_by_slot]; sin_k = rope_sin[pos_by_slot]
    elif np.array_equal(ctx, np.arange(ctx.size)):
        cos_k = rope_cos[:ctx.size]; sin_k = rope_sin[:ctx.size]
    else:
        cos_k = rope_cos[pos_ctx]; sin_k = rope_sin[pos_ctx]
    return cos_k, sin_k, rope_cos[pos_q], rope_sin[pos_q]


class LlamaLayer:
    def __init__(self,W_q,W_k,W_v,W_o,rms_attn,gate,up,down,rms_ffn,n_heads,d_k,b_q=None,b_k=None,b_v=None,n_kv_heads=None):
        self.n_heads=n_heads;self.d_k=d_k
        self.n_kv_heads=n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_kv_heads<1 or self.n_heads%self.n_kv_heads:
            raise ValueError(f"n_kv_heads={self.n_kv_heads} não divide n_heads={self.n_heads}")
        kv_dim=self.n_kv_heads*d_k
        if W_k.shape[0]!=kv_dim:
            raise ValueError(f"W_k shape {W_k.shape}: esperado ({kv_dim}, in) para n_kv_heads={self.n_kv_heads}")
        if W_v.shape[0]!=kv_dim:
            raise ValueError(f"W_v shape {W_v.shape}: esperado ({kv_dim}, in) para n_kv_heads={self.n_kv_heads}")
        if W_q.shape[0]!=W_q.shape[1] or W_o.shape!=W_q.shape:
            raise ValueError(f"W_q {W_q.shape}/W_o {W_o.shape}: esperado matriz quadrada d_model×d_model")
        if b_q is not None and b_q.shape!=(W_q.shape[0],):
            raise ValueError(f"b_q shape {b_q.shape}: esperado ({W_q.shape[0]},)")
        for name,b in (("b_k",b_k),("b_v",b_v)):
            if b is not None and b.shape!=(kv_dim,):
                raise ValueError(f"{name} shape {b.shape}: esperado ({kv_dim},) para n_kv_heads={self.n_kv_heads}")
        self.d_model=W_q.shape[0]
        # HF Linear: [out,in] → transpomos para x@W (contiguous para BLAS)
        self.W_q=np.ascontiguousarray(W_q.T);self.W_k=np.ascontiguousarray(W_k.T)
        self.W_v=np.ascontiguousarray(W_v.T);self.W_o=np.ascontiguousarray(W_o.T)
        self.rms_attn=rms_attn
        self.gate=np.ascontiguousarray(gate.T);self.up=np.ascontiguousarray(up.T)
        self.down=np.ascontiguousarray(down.T);self.rms_ffn=rms_ffn
        # Bias opcional (Qwen2)
        self.b_q=b_q;self.b_k=b_k;self.b_v=b_v
    @staticmethod
    def _rms_norm(x,w):
        return _jit_rms_norm(x, w)

    def _project_qkv(self, x_t):
        x_n=self._rms_norm(x_t,self.rms_attn);B=1
        _q=x_n@self.W_q;_k=x_n@self.W_k;_v=x_n@self.W_v
        if self.b_q is not None:_q=_q+self.b_q
        if self.b_k is not None:_k=_k+self.b_k
        if self.b_v is not None:_v=_v+self.b_v
        q=_q.reshape(B,1,self.n_heads,self.d_k).transpose(0,2,1,3)
        k=_k.reshape(B,1,self.n_kv_heads,self.d_k).transpose(0,2,1,3)
        v=_v.reshape(B,1,self.n_kv_heads,self.d_k).transpose(0,2,1,3)
        return q, k, v

    def _write_cache(self, k, v, k_cache, v_cache, n_ctx, win_ptr, S, slot_override):
        if slot_override is not None:
            slot = int(slot_override)
        elif n_ctx<=S: slot=n_ctx-1
        else:        slot=S+win_ptr
        k_cache[:,:,slot:slot+1,:]=k;v_cache[:,:,slot:slot+1,:]=v
        return k_cache, v_cache, slot

    def _compute_context(self, n_ctx, win_ptr, S, W, max_cap, wbi, si, ctx_override):
        n_sink=min(n_ctx,S);n_win=max(0,min(n_ctx-S,W))
        if ctx_override is not None:
            ctx=np.asarray(ctx_override,dtype=np.int64)
            pos_sink = np.arange(n_sink, dtype=np.int64)
            pos_win  = np.arange(S, S + len(ctx) - n_sink, dtype=np.int64)
            pos_q    = np.array([max_cap-1], dtype=np.int64)
        else:
            if n_win<W: win_ctx=np.arange(S,S+n_win,dtype=np.int64)
            else:       win_ctx=(wbi+win_ptr+1)%W+S
            ctx=np.concatenate([si[:n_sink],win_ctx])
            if n_ctx <= max_cap:
                pos_sink = np.arange(n_sink, dtype=np.int64)
                pos_win  = np.arange(S, S + len(win_ctx), dtype=np.int64)
                pos_q    = np.array([n_ctx-1], dtype=np.int64)
            else:
                pos_sink = np.arange(n_sink, dtype=np.int64)
                pos_win  = np.arange(S, S + len(win_ctx), dtype=np.int64)
                pos_q    = np.array([max_cap-1], dtype=np.int64)
        pos_ctx = np.concatenate([pos_sink, pos_win])
        return ctx, pos_ctx, pos_q

    def _prepare_attend(self, n_ctx, win_ptr, S, W, max_cap, wbi, si, ctx_override, rope_cos, rope_sin):
        """Contexto + tabelas RoPE das chaves: invariantes entre camadas no mesmo step."""
        ctx, pos_ctx, pos_q = self._compute_context(n_ctx, win_ptr, S, W, max_cap, wbi, si, ctx_override)
        if rope_cos is None:
            return ctx, pos_ctx, pos_q, None, None, None, None
        cos_k, sin_k, cos_q, sin_q = _rope_tables(ctx, pos_ctx, pos_q, rope_cos, rope_sin, max_cap)
        return ctx, pos_ctx, pos_q, cos_k, sin_k, cos_q, sin_q

    def _attend(self, q, k_cache, v_cache, ctx, pos_ctx, pos_q, inv_freq, rope_cos=None, rope_sin=None,
                cos_k=None, sin_k=None, cos_q=None, sin_q=None, need_attn=True):
        B=1
        reorder=False
        # Com tabela de RoPE, atende na ordem natural do cache quando possível:
        # fase estacionária (ctx permuta todos os slots) e fill (ctx é prefixo
        # 0..n_ctx-1) evitam o gather de K e V. A ordem das chaves não muda o
        # resultado (softmax e soma são permutação-invariantes); at volta em
        # ordem ctx quando pedido para preservar o contrato com a evicção.
        if rope_cos is None:
            kc=k_cache[:,:,ctx,:];vc=v_cache[:,:,ctx,:]
        else:
            if cos_k is None:
                cos_k,sin_k,cos_q,sin_q=_rope_tables(ctx,pos_ctx,pos_q,rope_cos,rope_sin,k_cache.shape[2])
            if ctx.size == k_cache.shape[2]:
                kc=k_cache;vc=v_cache;reorder=True
            elif np.array_equal(ctx,np.arange(ctx.size)):
                kc=k_cache[:,:,:ctx.size,:];vc=v_cache[:,:,:ctx.size,:]
            else:
                kc=k_cache[:,:,ctx,:];vc=v_cache[:,:,ctx,:]
        if rope_cos is None:
            qr=_rope_numpy(q,pos_q,inv_freq);kr=_rope_numpy(kc,pos_ctx,inv_freq)
        else:
            qr=_rope_apply(q,cos_q,sin_q)
            kr=_rope_apply(kc,cos_k,sin_k)
        sc=_attn_scores(qr,kr,self.n_kv_heads)/math.sqrt(self.d_k)
        sc=sc-sc.max(axis=-1,keepdims=True);at=np.exp(sc);at/=at.sum(axis=-1,keepdims=True)
        out=_attn_mix(at,vc,self.n_kv_heads).transpose(0,2,1,3).reshape(B,1,self.d_model)@self.W_o
        if need_attn:
            if reorder: at=at[...,ctx]
            return out, float(at[:,:,0,0].mean()*100), at
        return out, 0.0, None

    def attn_step(self,x_t,k_cache,v_cache,win_ptr,inv_freq,S,W,max_cap,wbi,si,n_ctx,slot_override=None,ctx_override=None,rope_cos=None,rope_sin=None,prep=None,need_attn=True):
        q, k, v = self._project_qkv(x_t)
        k_cache, v_cache, _ = self._write_cache(k, v, k_cache, v_cache, n_ctx, win_ptr, S, slot_override)
        if prep is None:
            prep = self._prepare_attend(n_ctx, win_ptr, S, W, max_cap, wbi, si, ctx_override, rope_cos, rope_sin)
        ctx, pos_ctx, pos_q, cos_k, sin_k, cos_q, sin_q = prep
        out, sm0, at = self._attend(q, k_cache, v_cache, ctx, pos_ctx, pos_q, inv_freq, rope_cos, rope_sin,
                                    cos_k, sin_k, cos_q, sin_q, need_attn)
        return out, k_cache, v_cache, sm0, at

    def ffn(self,x):
        x_n=self._rms_norm(x,self.rms_ffn)
        return _jit_silu_mul(x_n@self.gate, x_n@self.up)@self.down