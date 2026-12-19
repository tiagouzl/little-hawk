"""
engine/eviction.py — Políticas de evicção para StreamingKVCache

FIFO (atual): win_ptr circular, sobrescreve o mais antigo sem julgamento.
Nexus: usa scores de atenção (EMA) para decidir a vítima, mas o mecanismo
NÃO é reservoir/amostragem ponderada — é um filtro top-k + sorteio:
os k=min(32, |anel|) slots de MENOR score no anel intermediário (W-R)
são selecionados (argpartition) e a vítima é sorteada UNIFORMEMENTE
entre eles (rng.choice, seed fixa). A cauda recente (R slots mais
recentes) é protegida e os sinks ficam fora do anel (ver ANALISE.md §20;
comportamento validado no RULER).
"""

import numpy as np


class FIFOEviction:
    """Política atual — FIFO puro, O(1) e determinística."""

    def __init__(self, S=4, W=508):
        self.S, self.W = S, W
        self.win_ptr = 0

    def next_slot(self, n_ctx):
        if n_ctx <= self.S:
            return n_ctx - 1, self.win_ptr
        slot = self.S + self.win_ptr
        new_ptr = (self.win_ptr + 1) % self.W
        return slot, new_ptr

    def update_scores(self, scores, ctx, at_weights):
        pass  # FIFO ignora scores


class NexusEviction:
    """
    Filtro top-k + sorteio uniforme — NÃO é reservoir/amostragem ponderada.

    Mantém S sinks + cauda recente R intactos; a vítima sai do anel
    intermediário (W-R slots) assim:

    1. filtro: os k=min(32, |anel|) slots de MENOR score do anel
       (argpartition — seleção NÃO proporcional ao score);
    2. sorteio: rng.choice UNIFORME entre esses k (seed fixa → determinístico).

    A cauda recente (R slots mais recentes de self.order) nunca é vítima
    na hora da seleção; sinks ficam fora do anel por construção.

    - scores: array [max_cap] com massa de atenção acumulada (EMA)
    - R: tamanho da janela recente protegida (ex: 64)
    - alpha: decaimento EMA (0.9 = memória longa)
    """

    def __init__(self, S=4, W=508, R=64, alpha=0.9, seed=42):
        # R adaptativo: para W pequeno (demo 28) usa W//2, senão 64
        R = min(R, max(1, W // 2))
        self.S, self.W, self.R = S, W, R
        self.alpha = alpha
        self.max_cap = S + W
        self.win_ptr = 0
        self.rng = np.random.default_rng(seed)
        # scores por slot (apenas janela, sinks não participam)
        self.scores = np.zeros(self.max_cap, dtype=np.float32)
        # contador de evicções no anel intermediário (nome histórico "reservoir";
        # a seleção real é top-k + sorteio uniforme, ver docstring)
        self.n_reservoir = 0
        # Ordem de recência dos slots vivos (exclui sinks), mais antigo → mais novo.
        # Fonte da verdade para LEITURA (ctx_array) e ESCrita (next_slot) — corrige a
        # inconsistência em que win_ptr FIFO era usado para ler após escritas por override.
        self.order: list[int] = []

    def sync_after_fill(self, n_filled):
        """Sincroniza a ordem após prefill batched (slots 0..n_filled-1 escritos sequenciais)."""
        self.order = list(range(self.S, max(self.S, min(n_filled, self.max_cap))))

    def reset(self):
        """Zera estado entre gerações — scores são por slot-id e sem reset uma
        geração herda a proteção acumulada pelos tokens da geração anterior."""
        self.order = []
        self.scores = np.zeros(self.max_cap, dtype=np.float32)
        self.n_reservoir = 0
        self.win_ptr = 0

    def ctx_array(self):
        """Array completo de slots a atender: sinks + vivos em ordem de recência."""
        import numpy as _np

        return _np.array(list(range(self.S)) + self.order, dtype=_np.int64)

    def next_slot(self, n_ctx):
        """Escolhe o slot de escrita. Estacionário: sorteio uniforme (seed fixa)
        entre os k=32 slots de MENOR score do anel intermediário — a cauda
        recente R é protegida e os sinks ficam fora do anel (não é amostragem
        ponderada pelo score; contrato validado no RULER)."""
        # Fase de sinks: slots 0..S-1 sequenciais, fora da ordem de janela
        if n_ctx <= self.S:
            return n_ctx - 1, self.win_ptr
        # Ainda enchendo a janela (caminho direto sem prefill): slot sequencial
        if len(self.order) < self.W:
            slot = self.S + len(self.order)
            self.order.append(slot)
            return slot, (self.win_ptr + 1) % self.W
        # Fase estacionária: vítima apenas no anel intermediário — os R slots
        # mais recentes (cauda de self.order) NUNCA são vítimas, e todo token
        # novo entra como mais novo na ordem (corrige o congelamento da zona protegida).
        ring_size = self.W - self.R
        ring = self.order[:ring_size]
        ring_scores = self.scores[ring]
        k = min(32, len(ring))
        idx_sorted = np.argpartition(ring_scores, k - 1)[:k]
        chosen = self.rng.choice(idx_sorted)
        victim = int(ring[int(chosen)])
        # Corrige vazamento de reputação: zera EMA do ocupante anterior,
        # senão o novo token herda score fantasma (alto protege indevidamente,
        # baixo condena a reevicção prematura).
        self.scores[victim] = 0.0
        # Reutiliza o slot da vítima para o novo token, mas recencia-o no fim da ordem
        self.order.remove(victim)
        self.order.append(victim)
        self.n_reservoir += 1
        return victim, (self.win_ptr + 1) % self.W

    def update_scores(self, ctx, at_weights):
        """
        Atualiza EMA dos scores com pesos de atenção do step atual.
        ctx: índices de slots no cache (ex: [0,1,2,3, 4..511])
        at_weights: [1, n_heads, 1, n_ctx] (nosso caso) ou variantes — média sobre heads
        """
        # Normaliza para [n_ctx]
        w = np.asarray(at_weights)
        # at tipicamente [1, H, 1, n_ctx] → squeeze e média
        while w.ndim > 1 and w.shape[0] == 1:
            w = w[0]
        if w.ndim == 2:
            # [H, n_ctx] → média heads
            w = w.mean(axis=0)
        elif w.ndim == 3:
            # [H, 1, n_ctx] ou [1, H, n_ctx]
            w = w.mean(axis=tuple(range(w.ndim - 1)))
        w = w.reshape(-1)  # [n_ctx]
        # EMA: scores[ctx] = alpha*scores[ctx] + (1-alpha)*w
        if len(ctx) != len(w):
            m = min(len(ctx), len(w))
            ctx = ctx[:m]
            w = w[:m]
        self.scores[ctx] = self.alpha * self.scores[ctx] + (1 - self.alpha) * w.astype(np.float32)
        # Sinks mantêm score alto para nunca serem vítimas (não estão no anel)
        self.scores[: self.S] = 1.0


class NexusSalienceEviction(NexusEviction):
    """Filtro top-k + sorteio uniforme com piso de saliência — surpresa na
    chegada + EMA de atenção. Como em NexusEviction, a vítima é sorteada
    uniformemente entre os k menores scores do anel (NÃO proporcional ao
    score); aqui o score é o combinado abaixo.

    Motivação (ANALISE §20.2): atenção passada mede relevância retrospectiva;
    um token recém-chegado tem atenção zero por definição e é indistinguível
    de filler para o EMA. O surprisal -log P(token|contexto) está disponível
    NO instante da chegada (o softmax do forward já o produz) e dá "piso" de
    proteção que não decai por silêncio.

    score_combinado(slot) = w_attn · EMA(atenção) + w_sal · salience(slot)

    Limitação conhecida: surpresa captura fatos estatisticamente incomuns
    (números, nomes raros); fato semanticamente crítico mas lexicalmente banal
    ("a reunião é na terça-feira") tem surpresa baixa. Intrínseco a proxies de
    surpresa, não peculiar a esta implementação.
    """

    def __init__(self, S=4, W=508, R=64, alpha=0.9, seed=42, w_attn=1.0, w_sal=0.15):
        super().__init__(S=S, W=W, R=R, alpha=alpha, seed=seed)
        self.w_attn = w_attn
        self.w_sal = w_sal  # 10 nats → contribuição 1.5 vs atenção ≤1; filler ~3 nats → 0.45
        # Saliência congelada por slot (-log p na chegada); não decai com o tempo
        self.salience = np.zeros(self.max_cap, dtype=np.float32)

    def reset(self):
        super().reset()
        self.salience = np.zeros(self.max_cap, dtype=np.float32)

    def set_salience(self, slot, value):
        self.salience[int(slot)] = float(value)

    def set_salience_array(self, slots, values):
        idx = np.asarray(slots, dtype=np.int64)
        self.salience[idx] = np.asarray(values, dtype=np.float32)

    def _combined(self):
        return self.w_attn * self.scores + self.w_sal * self.salience

    def next_slot(self, n_ctx):
        # Fase de sinks: fora da ordem de janela
        if n_ctx <= self.S:
            return n_ctx - 1, self.win_ptr
        # Fill direto (sem prefill): sequencial
        if len(self.order) < self.W:
            slot = self.S + len(self.order)
            self.order.append(slot)
            return slot, (self.win_ptr + 1) % self.W
        # Estacionária: vítima = sorteio uniforme entre os k menores scores
        # COMBINADOS (EMA + saliência) do anel — mesma mecânica do NexusEviction
        ring_size = self.W - self.R
        ring = self.order[:ring_size]
        combined = self._combined()
        ring_scores = combined[ring]
        k = min(32, len(ring))
        idx_sorted = np.argpartition(ring_scores, k - 1)[:k]
        chosen = self.rng.choice(idx_sorted)
        victim = int(ring[int(chosen)])
        self.scores[victim] = 0.0
        self.salience[victim] = 0.0
        self.order.remove(victim)
        self.order.append(victim)
        self.n_reservoir += 1
        return victim, (self.win_ptr + 1) % self.W
