# Changelog — Little Hawk 🦅

Todas as mudanças notáveis neste projeto serão documentadas neste arquivo.

## [Unreleased]

### ✨ Novos
- Modelos **Instruct**: o transplante aceita `smollm2-135m-instruct` (além de `smollm2-135m`, `smollm2-360m` e `smollm2-1.7b`), o `chat` usa histórico com o template nativo do checkpoint (`<|im_start|>`/`<|im_end|>`) e avisa quando o checkpoint é modelo-base, sem template de conversa. O `tokenizer_config.json` do doador vira a fonte de verdade para BOS/EOS e chat template (divergência com o `_meta.json` gera warning e é corrigida), e tokens especiais do doador são proibidos na amostragem, exceto o EOS. O caminho Qwen passa `n_kv_heads` do meta para o engine (GQA nativo também no Qwen2.5-0.5B).
- Telemetria interna opt-in (`engine/probe.py`, desligada por padrão): `LITTLE_HAWK_PROBE=1` ativa um buffer circular de até 50.000 eventos (`LITTLE_HAWK_PROBE_RING`) com causas aninhadas — a API propaga um identificador `req-N` para a thread de inferência —, consulta por tag/causa, exportação JSONL e assinantes com exceções isoladas. Eventos carregam dimensões, identificadores e tempos, nunca texto de prompt ou de saída. Detalhes em `docs/TELEMETRIA.md`.
- API: tamanho do cache configurável por ambiente — `LITTLE_HAWK_SINK_SIZE` (padrão `4`) e `LITTLE_HAWK_WINDOW_SIZE` (padrão `508`) substituem os valores fixos do `load_model`, e o `/health` passa a reportar `sink_size`, `window_size` e `max_context_tokens`. `docs/PERFORMANCE_API.md` registra o perfil medido com janela de 1024 tokens no Aspire A515-54 (duas requisições Qwen2.5-0.5B simultâneas: ~49 s contra ~122 s com a janela padrão de 512, com uso de swap).

### 🔧 Correções
- Carregamento de pesos sem inicialização aleatória provisória: `MultiLayerEngine(init_weights=False)` não aloca pesos placeholder, e CLI, API, benchmarks e scripts de profiling passaram a usá-lo antes do `load_weights`. Os shapes são validados pelos cabeçalhos `.npy` dentro do `.npz`, sem materializar os arrays, e arquivo inválido ou corrompido levanta erro sem tocar nos pesos já carregados (`tests/test_load_memory.py`).

### ⚡ Performance (correção de métrica)
- Governor de CPU do host (`powersave` vs `performance`) muda o passo estacionário em ~35–40%: com `powersave` o passo registrado era ~97–113 ms/token; com `cpufreq performance` + medição quente o passo GQA=3+JIT fica em **~70 ms/token** (mín 64,5). Todos os benchmarks anteriores (incl. 0.9.5) rodaram com `powersave` — o "gap" de 48–59% do roofline era em boa parte governor, não latência de GEMV.
- Batch real (B=2–4) medido e **descartado**: o lm_head em B=4 custa ~7,7 ms/seq vs 10,8 ms/seq em B=1 (ganho ~1,3×, não os 1,9–3,6× do roofline) porque o GEMM [B,576]×[576,49152] em BLAS single-thread não entra no regime de streaming de pesos. A alavanca de batch não compensa a refatoração do engine; a frente foi fechada.

## [0.9.5] - 2026-12-20

### ⚡ Performance
- `step` estacionário bit-idêntico (~10–12% mais rápido): contexto (`ctx`/posições) e tabelas cos/sin das chaves (RoPE) são calculados 1× por token e reutilizados nas 30 camadas (`_prepare_attend`/`_rope_tables`), e a reordenação de `at` + telemetria `sm0` só roda na camada 0 (camadas >0 não alimentam evicção nem o retorno). A/B intercalado no mesmo processo com GQA=3, pesos reais e 1 thread: **121,6 → 112,7 ms/token (1,10×)** sem JIT e **105,7 → 97,0 ms/token (1,12×)** com `LITTLE_HAWK_JIT=1`.
- Tentativas descartadas por ficarem dentro do ruído ou piores: GEMV 1D (`x@W` com vetor) e orientação nativa `[out,in]` em FFN/QKV/lm_head (o FFN já roda perto do teto de banda medido, ~12 GB/s para ~318 MB/token, e o layout atual `[in,out]` é o mais rápido).
- Auditoria de micro-otimizações pós-`d52ae8d` (A/B intercalado, GQA=3+JIT, 30 rodadas): nenhum candidato superou o ruído (~±2–3 ms): RoPE/RMSNorm/SwiGLU em NumPy, softmax in-place ou fundido, `fastmath` na RoPE, K/V expandidos para shape MHA, GEMV QKV unido e cache K pré-rotado foram todos descartados. Roofline: 561,7 MB/token → teto de 46,2 ms @12,14 GB/s; o passo observado (77,8–97 ms) fica em 48–59% de utilização, com o restante explicado por DVFS (900–1600 MHz) e latência de GEMVs pequenos. Próximas alavancas reais são batch 2–4 (feature, ~1,9×/3,6× estimado por bytes) ou multi-thread/quantização, não micro-otimização.

### 🔧 Correções
- GQA: `n_kv_heads=0`/env vazio deixam de virar MHA silenciosamente; `0` e valores não divisíveis são rejeitados. `get_engine(n_kv_heads=...)` no caminho ONNX agora levanta erro explícito em vez de descartar o kwarg. `LlamaLayer` valida shapes de `W_v`, `W_q`/`W_o` e biases `b_q`/`b_k`/`b_v`.
- Testes GQA ampliados: `load_weights` com K/V expandidos e nativos, evicção `nexus`/`nexus-salience` equivalente ao MHA, `verify_chunk` em fase fill, validação de shapes e isolamento do env (default MHA pinado).

## [0.9.4] - 2026-12-19

### ⚡ Performance
- Reperfil pós-otimização de decode (pesos reais, 1 thread): FFN GEMVs são ~0,97 ms/camada (~23% do passo), não ~49%; variantes 2D/fundidas de `ffn`, `_project_qkv` e `_rope_apply` ficaram dentro do ruído e foram descartadas.
- JIT opt-in (`LITTLE_HAWK_JIT=1`): novo `_jit_rope_apply` funde a RoPE com tabela cos/sin em um laço Numba bit-idêntico à versão NumPy (~8–9× mais rápido: 1,48 → 0,17 ms por 1×9×512×64). A/B intercalado do `step` estacionário com pesos reais: **165,7 → 109,9 ms/token (~1,51×)**.
- README e docstring do `jit_kernels.py` atualizados com o perfil novo.
- GQA nativo opt-in (`LITTLE_HAWK_N_KV_HEADS=3` ou `MultiLayerEngine(d_model=576, n_heads=9, n_layers=30, n_kv_heads=3)`): cache K/V vira `(1, n_kv_heads, max_cap, d_k)`, a RoPE roda só nas cabeças KV e a atenção faz matmul agrupado sem expandir K/V em memória; `load_weights` fatia K/V expandidos pelo transplante na ordem do `np.repeat` (aceita também K/V já nativos). Equivalência ao MHA expandido: logits diff máx ~1,7e-5 após 80 steps com pesos reais, `tests/test_equivalence.py` contra HF passa, `prefill` e `verify_chunk` cobertos por testes. A/B intercalado do `step` estacionário (pesos reais, 1 thread): **164,9 → 114,2 ms/token (1,47×)** sem JIT e **117,7 → 99,1 ms/token (1,19×)** com `LITTLE_HAWK_JIT=1`; `_attend` por token 94,3 → 45,8 ms (sem JIT) e 41,2 → 30,0 ms (com JIT). Default continua MHA; `fast_step` e o backend ONNX rejeitam a flag explicitamente (`get_engine(n_kv_heads=...)` com ONNX também é rejeitado, em vez de descartar o kwarg). `n_kv_heads=0`/valor não divisível é rejeitado em vez de virar MHA silenciosamente.

## [0.9.3] - 2026-12-19

### 🔧 Correções
- Speculative (`verify_chunk`, fase estacionária): a permutação de posições por slot da janela agora é calculada para **todos** os slots a cada passo
  (`rankings = [S + (win_slots - win_ptr - j - 1) % W ...]`) em vez de só rotacionar um único rank. A query `t_j` via os candidatos anteriores com posição de rotação errada (erro ~1e-2 no toy, ~0,5 nos logits com pesos amplificados e argmax divergente); agora `verify_chunk` concorda com `k` `engine.step()` na ordem de ~1e-7. Testes de equivalência estacionária voltaram a usar tolerância apertada (1e-4) e cobrem pesos amplificados 4×.

## [0.9.2] - 2026-12-19

### ⚡ Performance
- Decode estacionário: RoPE usa tabela de cos/sin pré-computada (`_init_rope`, posições `0..max_cap-1`) e `_rope_apply` aplica as duas metades direto, sem recalcular sin/cos nem concatenar por camada/token. Valores bit-idênticos a `_rope_numpy`.
- Atenção atende na ordem natural do cache quando `ctx` cobre todos os slots (estacionária) ou é prefixo contíguo (fill), eliminando o gather de K e V; `at` volta em ordem `ctx` para preservar os scores da evicção. Testes cobrem FIFO e Nexus (logits/caches/scores equivalentes ao caminho antigo).
- Medido com pesos reais (`little_hawk_weights.npz`), A/B intercalado, 1 thread BLAS: `engine.step` estacionário **173,9 → 142,3 ms/token** (5,75 → 7,03 tok/s, **1,22×**); `attn_step` isolado 4,38 → 3,17 ms/camada (1,38×). Diferença máxima de logits ~8,7e-4 com argmax idêntico.
- Docstring de `engine/jit_kernels.py` corrigida: no decode real o lm_head era ~7% do passo estacionário, não ~75%.

## [0.9.1] - 2026-12-19

### 🔧 Correções
- Speculative: `verify_chunk` ramo estacionário agora persiste o V cache no buffer (antes retornava V stale; divergência real com aceitação ≥1 após `max_cap`). Testes comparam K e V e E2E greedy `speculative_k=4` vs `0`.
- Speculative: gate de `generate` consertado (`supports_verify_chunk` em `MultiLayerEngine`; antes `hasattr(engine, "verify_chunk")` era sempre falso) e agora respeita `sampling_config`/`sampler.config.max_tokens`, emite EOS de forma consistente e não ultrapassa `max_tokens` em rodadas com vários drafts aceitos.
- API: gerações em engines não thread-safe (evicção Nexus/Salience, ONNX) são serializadas por lock global; FIFO NumPy mantém concorrência. `/health` expõe evicção efetiva e `serialized`; cancelamento em espera do lock aborta antes do prefill.
- ONNX: `get_engine` consome `npz_path` e a API passa o caminho configurado; ONNX + evicção não-fifo emite aviso de fallback para FIFO.
- Tokenizer: `load_donor_vocab` busca `tokenizer.json` apenas no diretório exato do donor no cache HF, valida consistência de tamanho (com warning) e cai para o vocab embutido ou `RuntimeError("Vocabulário vazio…")`; não carrega mais tokenizer de outro modelo.
- Runtime: `generate` sem `sampling_config` usa `sampler.config.max_tokens` (não 80 fixo); painel seguro para engines sem janela (`max_cap<=0`/`W<=0`); remoção de código morto no speculative.
- Evicção Nexus: documentação alinhada ao comportamento real (top-k=32 menores scores + sorteio uniforme; algoritmo validado no RULER intocado).
- Docs: docstring ONNX alinhada ao CHANGELOG (600 steps, diff 1.5e-4, 1.21×).

### 🏗️ Infra
- `pyproject.toml` como fonte única de dependências no CI e Docker (`.[dev]`/`.[api]`); `requirements.txt` removido. Docker build + smoke test validados.
- `ruff check .` agora cobre `engine/`, `runtime/`, `cli/main.py`, `transplants/` e `examples/`; formatter mantém exclusão do legado compacto via Makefile.
- Resultados de benchmark movidos da raiz para `benchmarks/results/`; `scripts/perf_check.sh` e `scripts/roofline_bench.py` mantidos e validados.

## [0.9.0] - 2026-09-13

### ✨ Novos
- CLI: subcomando `chat` — modo interativo contínuo (`sair`/`exit`/`quit` encerra).
- Docs: `CONTRIBUTING.md` + link no README; README cobre `chat`, corrige números do hero e TOC.

### 🔧 Correções e refactors
- API: geração via `ThreadPoolExecutor` reutilizado (antes: `Thread` por request); aguarda término no cancel; `/health` expõe `max_concurrency`/`timeout_secs` (+3 testes).
- Engine: `attn_step` fatiado em `_project_qkv`/`_write_cache`/`_compute_context`/`_attend` (sem mudança de comportamento).
- Docker: usuário non-root (`appuser`) + `HEALTHCHECK` em `/health`.
- Transplants: `download_vocab(MODEL_ID)` explícito; reparado `qwen.py` corrompido (bloco colado 8x) e restaurado `expand_gqa` ainda em uso.

## [0.8.0] - 2026-08-26

### 🧬 Transplants SmolLM2 (135M / 360M / 1.7B)
- `--model smollm2-{135m,360m,1.7b}` no CLI de transplant; configs em `utils/config.py`.
- Fix BF16: `load_safetensors()` converte bfloat16→float32 via shift de bits (o NumPy não entende o dtype cru).

### 🎯 Evicção Nexus e Nexus-Salience (trilhas D/D2)
- Novo `engine/eviction.py`: FIFO explícito + reservoir ponderado por atenção + **piso de surpresa** (`nexus-salience`): score = w_attn·EMA(atenção) + w_sal·surprisal na chegada (capturado do forward, sem passada extra).
- Fix estrutural: ordem de recência explícita (`NexusEviction.order`) — a leitura deixou de assumir layout FIFO após escritas por override; reset entre gerações (`init_cache`).
- **Resultado RULER pareado (21 prompts, McNemar exato): nexus-salience 0.95 vs fifo 0.52 (p=0.004, 9/9 discordâncias)** — dominância em depth 0.1 (fora da janela de recência). Detalhes: ANALISE §20–20.4.

### 🔧 Correções
- Dockerfile: CMD `api:app` → `api.server:app`.
- Prefill batched: bias Q/K/V do Qwen somado antes do reshape (ValueError com >1 token).
- Prefill chunked para prompts > 512 tokens (primeiro chunk batched + restante sequencial).
- Rollback silencioso ONNX+eviction: agora avisa qualquer modo ≠ fifo.
- Dependências: fastapi/uvicorn movidos para extra `[api]`; colorama removido (morto) — "Sem frameworks" literal para o motor.

### ⚗️ Investigados e documentados (ANALISE §21 + PARECER_ROADMAP)
- **N-gram speculative decoding**: Fase A (verificador causal batched `verify_chunk`) validado contra sequencial; Fase B greedy → **neutro (0.995×)**: aceitação 100% mas ciclo speculator completo não gera speedup wall-clock.
  - **B0 (§21.4):** verify_chunk = **0.55× de k steps** (k=4) — KPI corrigido (era 1.90× vs 1 step). Breakdown: rope_k 43%, FFN 31%, av_out 10%.
  - **B1 (§21.5):** batch de rope_k testado → **1.6× mais lento** que chamadas individuais. Neste backend NumPy não há justificativa para substituição.
  - Trilha E: **CLOSED**. Alavancas de reabertura documentadas.
- Free-threading 3.13t: teto é bandwidth de memória — mantido 3.12 + Semaphore(2).
- Ops contrib ONNX (com.microsoft): ausentes do wheel pip — trilha cancelada.
- Mamba/MiniCache/BitNet/Saguaro avaliados e recusados com justificativa (PARECER_ROADMAP_2026.md).

---

## [0.7.0] - 2026-08-24

### ⚡ Prefill batched — TTFT até 20× menor
- `MultiLayerEngine.prefill(tokens)`: forward único do prompt com máscara causal + RoPE por posição (fase fill, T ≤ max_cap). Equivalência numérica vs steps sequenciais validada (logits/cache diff ~1e-05, win_ptr idêntico em T ∈ {1..512}).
- `runtime/inference.py`: fill do prompt agora usa prefill; excedente acima de `max_cap` continua sequencial. Engines sem `prefill` (ex.: OnnxEngine single-token) caem no loop original automaticamente.
- TTFT medido: prompt de 129 tokens passou de ~14 s para **<0,2 s**; GEMMs batched [T,d] aproveitam OpenBLAS muito melhor que GEMV sequenciais.
- 2 novos testes (`TestPrefill`): prefill == sequencial e prefill+steps == tudo sequencial.

## [0.6.0] - 2026-08-24

### 🚀 Backend ONNX Runtime (opt-in) — 1.21× no loop completo
- `engine/torch_model.py`: espelho PyTorch do motor (`LlamaLayerTorch` + `LittleHawkTorch`) com **cache circular 512 exportável** — `win_ctx` via `torch.where(n_win < W, arange, (wbi+win_ptr+1)%W+S)` + slice dinâmico, e **position freeze** (`pos_q = where(n_ctx ≤ 512, n_ctx-1, 511)`).
- `engine/onnx_engine.py`: reescrito para o grafo completo (embed → 30 camadas → norm → lm_head embutidos, 705 MB) com entradas `(input_ids, k_stack[30,1,9,512,64], v_stack, win_ptr, n_ctx)`; exporta sob demanda via `torch.onnx.export(..., opset_version=17, dynamo=False)` e **não** reusa exports antigos de `/tmp` (grafo stale divergia a partir da 1ª sobrescrita circular).
- `engine/__init__.py` + `cli/main.py`: `get_engine()` retorna `OnnxEngine` quando `LITTLE_HAWK_ONNX=1` (fallback NumPy automático).
- **Validação numérica 600 steps vs NumPy** (stream argmax compartilhado): diff máx de logits `1.5e-04`, top-1 `12/12` checkpoints, top-5 `5.00/5`; step 513 (1ª sobrescrita da janela circular) diff `1.8e-05` ✅.
- Bench OMP=1: ONNX **91 ms/step** vs NumPy 110 ms/step (**1.21×**); teto FFN-only medido antes: **6.62×** (294→44 ms).
- 🔬 **Quantização int8/4 avaliada e rejeitada**: `quantize_dynamic` (u8s8, 179 MB, 1.52×) destrói o top-5 (1.83/5 — outliers de ativação espremem escala min/max); `MatMulNBits` int8 weight-only mantém qualidade mas é 0.50× (kernel lento em GEMV batch-1). fp32 permanece o backend. Detalhes em `ANALISE.md §17`.

## [0.5.0] - 2026-08-24

### ⚡ P3 — Cython e ONNX (investigação completa)
- `engine/fast_step.py` inlined Python (1.13×, 66→58 ms/token) — melhor custo/benefício; `engine/cython_fast.pyx` compilado (Cython 3.3, 718 KB) mas 0.70× (mais lento, boxing) — rejeitado sem BLAS C-API.
- `scipy.linalg.blas.sgemv` 5.8× mais lento que NumPy (613→3561µs) — mesmo padrão `numba` 6.1×; OpenBLAS já ótimo para batch-1.
- `scripts/onnx_export.py` POC 1L 3.04×, 30L 6.62× (294→44 ms, 318 MB) via `onnxruntime` MKL fusion — teto para `v0.5.0`. `scripts/onnx_full.py` stub com KV cache + RoPE para próximo passo (`torch.export`).
- `pyproject.toml` extras `[cython]` e `[onnx]`, `engine/cython_fast.*` ignorados em `.gitignore`.

### 🧹 Qualidade
- `ruff.toml` 7→6 entradas (`utils/` promovido, `engine/runtime` lint-clean `EXE001/SIM118`), `ruff check` ✅ `27 passed`.

## [0.4.0] - 2026-08-23

### ⚡ Performance & JIT
- Adicionado extra opcional `[jit]` no `pyproject.toml` com dependência de `numba>=0.58.0`.
- Implementados kernels JIT (`@njit(fastmath=True, nogil=True)`) em `engine/jit_kernels.py` para **RMSNorm** (`_jit_rms_norm`) e fusão **SwiGLU** (`_jit_silu_mul`) — **opt-in** (requer numba + `LITTLE_HAWK_JIT=1`), com fallback NumPy **vetorizado** quando ausente.
- ⚠️ Medição honesta: no decode batch-1 os ganhos são nulos/levemente negativos (JIT 405 vs NumPy 358 ms/token) — RMSNorm/SwiGLU são ~2% do passo; o GEMV do `lm_head` domina (~75%). Próximo alvo real de otimização: quantização/caching do `lm_head`.
- Adicionado script padronizado de medição de latência `scripts/benchmark_latency.py` (latência média, p50, p95 e warm-up controlado) e profiler por componente `scripts/profile_step.py`.
- Mantida contiguidade de memória (`np.ascontiguousarray`) nas matrizes de peso transpostas do `LlamaLayer` para máxima eficiência em operações GEMV do BLAS.

### 🔬 lm_head: int8 avaliado e rejeitado; orientação contígua adotada
- Microbenchmark controlado: int8 por coluna é 3–4× MAIS LENTO que fp32 em NumPy puro (upcast por token) — rejeitado pelo critério de ganho vs perda numérica.
- Profiling corrigido: lm_head custa ~4% do passo (11 ms), não 75%; gargalo real é o dispatch das 30 camadas (~96%).
- Adotado `W_lm_t` `[V,d]` contíguo no hot path (−1.4 ms/token em A/B intercalado, erro 2e-7); +2 testes de regressão.

### 🐛 Correções de Bugs
- **P0**: Corrigido bug de incremento duplo de `win_ptr` em `scripts/test_long_context.py`.
- Deduplicada a função `_rms_norm` entre `engine.py` e `transformer.py`.
- Limpeza de imports locais e variáveis não utilizadas em `runtime/inference.py`.

### 📦 Modularização e Arquitetura
- Criado o módulo `transplants/` estruturado (`smollm.py` e `qwen.py`), desacoplando o comando CLI de scripts na raiz.
- Adicionada rota raiz `GET /` no servidor FastAPI (`api/server.py`) para servir a interface web diretamente.
- Removidos diretórios órfãos locais e referências desatualizadas a `setup.py`.

### 💬 Interface & Experiência
- Reformulada a interface `sse_demo.html` com visualizador gráfico em tempo real do **StreamingKVCache $O(1)$** (Attention Sinks vs Janela Deslizante) e métricas dinâmicas de throughput (tok/s) e latência.

---

## [0.3.0] - 2026-08-22
- Modularização inicial em submódulos (`engine`, `runtime`, `api`, `cli`, `utils`).
- Implementação de `StreamDecoder` para decodificação UTF-8 byte-safe.
- Correção do cálculo RoPE para convenção `rotate_half` HuggingFace.
- Implementação do servidor FastAPI assíncrono com SSE streaming e controle de concorrência.
