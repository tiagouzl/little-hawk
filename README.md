<div align="center">
  <h1>🦅 Little Hawk</h1>
  <p><b>LLM streaming engine em Python/NumPy puro</b></p>
  <p>
    <a href="https://github.com/tiagouzl/little-hawk/actions/workflows/ci.yml"><img src="https://github.com/tiagouzl/little-hawk/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="#licença"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License"></a>
    <a href="#estrutura-do-projeto"><img src="https://img.shields.io/badge/modular-estrutura-blue.svg" alt="Modular"></a>
  </p>
  <p>Sem PyTorch. Sem CUDA. Sem frameworks. Só matemática.</p>
</div>

---

```
attention and memory are the foundations of →
  the ability to remember things.
  memory is a part of the brain and memory...

30 camadas · ~97ms/token estacionária (GQA+JIT, 1 thread, governor powersave; ~70ms com cpufreq performance) · CPU · 8GB RAM · zero evicções
```

---

## Sumário

- [O que é](#o-que-é)
- [Arquitetura do Cache](#arquitetura-do-cache)
- [Políticas de Evicção](#políticas-de-evicção)
- [Decisões de Design](#decisões-de-design)
- [Modelos suportados](#modelos-suportados)
- [Instalação](#instalação)
- [Uso rápido](#uso-rápido)
- [Comandos CLI](#comandos-cli)
- [API FastAPI](#api-fastapi-servidor-opcional)
- [Benchmarks](#benchmarks)
- [Docker](#docker)
- [Telemetria em tempo real](#telemetria-em-tempo-real)
- [Testes](#testes)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Dependências](#dependências)
- [Hardware de referência](#hardware-de-referência)
- [FAQ](#faq)
- [Como contribuir](#como-contribuir)
- [Links úteis](#links-úteis)
- [Referências](#referências)
- [Licença](#licença)

---

## O que é

Little Hawk é uma implementação manual e completa de inferência autoregressiva para modelos da família LLaMA/Qwen. O objetivo não foi criar mais um wrapper — foi entender e reconstruir cada peça da pilha de inferência sem abstrações escondendo a matemática.

O motor implementa:

- **StreamingKVCache O(1)** — cache de atenção de tamanho constante que nunca cresce, baseado na arquitetura do [StreamingLLM](https://arxiv.org/abs/2309.17453)
- **Attention Sinks** — slots imutáveis que ancoram a atenção no token inicial, permitindo geração infinita sem degradação
- **RoPE com Position Freeze** — posições codificadas congeladas na fase estacionária, preservando as distâncias relativas corretas
- **GQA → MHA expansion** — expansão de grouped-query attention para multi-head attention por repetição de grupos
- **SwiGLU MLP** — feed-forward com ativação `silu(gate) * up @ down`, exatamente como implementado no LLaMA 2+
- **BPE tokenizer real** — integração com o `tokenizer.json` nativo dos modelos via biblioteca Rust (`tokenizers`)
- **Modelos Instruct** — transplante e `chat` com histórico usando o template nativo do checkpoint, BOS/EOS vindos do `tokenizer_config.json` do doador e tokens especiais proibidos na amostragem (exceto EOS)
- **Telemetria interna opt-in** — probes leves (`engine/probe.py`, `LITTLE_HAWK_PROBE=1`) com causas correlacionadas por requisição, sem registrar texto de prompt ou de saída; ver [docs/TELEMETRIA.md](docs/TELEMETRIA.md)

---

## Arquitetura do Cache

O problema central de inferência streaming é que o KV cache cresce linearmente com o número de tokens gerados. Em 10.000 tokens, a memória explode.

```
Cache tradicional:
  token 1   → KV[1]
  token 2   → KV[1], KV[2]
  token N   → KV[1], KV[2], ..., KV[N]   ← O(N) RAM

Little Hawk StreamingKVCache:
  ┌──────────────────────────────────────────────────┐
  │  Sink (4 slots)  │     Janela circular (508)      │
  │  tok[0..3] fixos │  tok[N-508..N] rotacionando    │
  └──────────────────────────────────────────────────┘
  Sempre 512 slots. Sempre. win_ptr avança módulo 508.
```

**Position Freeze:** quando o cache satura, as posições RoPE congelam. Q permanece em `pos=512`, sink em `0..3`, janela em `4..511`. O modelo sempre "enxerga" uma janela de tamanho fixo no mesmo lugar do espaço posicional — sem drift de atenção.

---

## Políticas de Evicção

A janela circular de 508 slots aceita três estratégias para escolher qual slot sobrescrever quando o cache satura (selecionável via `--eviction` no CLI ou `LITTLE_HAWK_EVICTION` na API):

| Política | Score da vítima | Garantia | Custo |
|---|---|---|---|
| `fifo` *(default)* | recência pura (`win_ptr` circular) | últimos 508 tokens sempre presentes | zero |
| `nexus` | EMA de atenção passada; protege sinks + cauda recente | experimental | +ε por step |
| `nexus-salience` | `w_attn·EMA(atenção) + w_sal·surpresa-na-chegada` | experimental recomendado p/ recall | +GEMM `[T,V]` no prefill |

**Por que `nexus-salience` existe:** atenção passada mede relevância *retrospectiva* — um token recém-chegado tem atenção zero por definição e é indistinguível de filler para o EMA. A surpresa `-log P(token|contexto)` está disponível no instante da chegada (o softmax do forward já a produz) e dá um "piso" de proteção que não decai por silêncio. Fatos estatisticamente raros (números, nomes incomuns) sobrevivem onde a recência não alcança.

**Resultado validado** (needle-in-haystack pareado, 21 prompts, SmolLM-135M, McNemar exato — detalhes em [ANALISE.md §20](ANALISE.md)):

| depth da agulha | fifo | nexus | nexus-salience |
|---|---|---|---|
| 0.10 (fora da janela FIFO) | 0.00 | 0.00 | **1.00** |
| 0.50 | 0.71 | 0.00 | 0.86 |
| 0.90 | 0.86 | 0.86 | 1.00 |
| **TOTAL** | **0.52** | **0.29** | **0.95** |

9/9 discordâncias pareadas a favor do salience (p=0.004). Limitação conhecida: surpresa captura fatos *estatisticamente* raros — um fato semanticamente crítico mas lexicalmente banal ("a reunião é na terça-feira") não gera sinal forte.

---

## Decisões de Design

### Por que StreamingKVCache em vez de cache crescente

A implementação ingênua de KV cache faz `cache.append(k, v)` a cada token. Isso gera dois problemas:

**Memória O(N):** a cada token gerado, o cache cresce. Em 10k tokens, o pico de RAM inviabiliza inferência em hardware modesto.

**RoPE drift:** Rotary Position Embedding codifica posição como ângulos em pares de dimensões. Se você descarta tokens antigos e renumera os restantes a partir de zero (`token 512 vira posição 0`), o espaço angular do embedding colapsa. O modelo foi treinado com uma progressão posicional específica — violar essa progressão causa degradação semântica e loops de repetição.

O Little Hawk resolve ambos com um cache particionado de tamanho fixo:

```
[ sink₀ | sink₁ | sink₂ | sink₃ | ← janela circular de 508 slots → ]
  fixo     fixo    fixo    fixo       win_ptr avança módulo 508
```

Total: sempre 512 slots. Zero alocação dinâmica. Zero evicção de memória.

### Por que Attention Sinks

O paper StreamingLLM (Xiao et al., 2023) documentou um fenômeno empírico: durante o treinamento, modelos autoregressivos aprendem a concentrar atenção nos primeiros tokens do contexto independentemente do conteúdo semântico desses tokens. Esses tokens funcionam como âncoras — slots para onde a atenção "escoa" quando não há destino mais relevante.

Se esses tokens são descartados pela janela deslizante, a distribuição de atenção fica instável e a geração degrada rapidamente. Reservar os primeiros `S=4` slots como sinks imutáveis preserva essas âncoras indefinidamente, permitindo geração de sequências arbitrariamente longas sem colapso de atenção.

### Por que Position Freeze em vez de posições crescentes

Duas abordagens existem para o problema de "como numerar posições depois que o cache satura":

**Posições crescentes (ALiBi, YaRN):** deixa a posição lógica crescer além do contexto de treino e usa mecanismos de extrapolação. Requer que o modelo tenha sido treinado com suporte explícito a extrapolação posicional.

**Position freeze (StreamingLLM):** congela todas as posições quando o cache satura. Sink permanece em `0..S-1`, janela em `S..S+W-1`, Q em `max_cap-1`. O modelo sempre opera dentro do intervalo posicional que viu no treino.

O Little Hawk usa position freeze porque os modelos suportados (SmolLM-135M, Qwen2.5-0.5B) não foram treinados com extrapolação explícita. A consequência direta é estabilidade — sem drift posicional, sem saída da distribuição de treino. O custo é que informação fora da janela é irrecuperável: os sinks preservam o tema do contexto inicial, mas não o histórico completo.

### Por que transplant em vez de carregar o modelo diretamente

Frameworks como PyTorch e Transformers carregam o modelo inteiro na RAM antes de qualquer operação. Para um Qwen2.5-0.5B, isso significa ~2GB de alocação imediata incluindo metadados, buffers e grafo computacional.

O transplant lê o `.safetensors` como bytes raw, converte `bfloat16→float32` via manipulação de bits (bf16 é exatamente os 16 bits mais significativos do float32), expande GQA manualmente, e serializa apenas os tensores necessários num `.npz` compacto. O resultado é carregado pelo motor sem nenhuma dependência de framework em runtime.

Dependências totais em inferência: `numpy`, `tokenizers`. Nada mais.

### Por que NumPy em vez de PyTorch

Clareza arquitetural. Cada operação no forward pass é uma chamada NumPy explícita sem abstrações de autograd, device management ou dispatch. Quem lê o código vê exatamente o que acontece em cada passo — nenhum comportamento emergente de framework.

Em termos de performance, NumPy chama OpenBLAS para GEMV, que é o kernel dominante em inferência token-a-token (matrix × vector, não matrix × matrix). O overhead de Python é real (~80ms dos ~150ms por token no Aspire A515-54) mas atacável com Numba nos hot paths sem mudar a arquitetura.

---

## Modelos suportados

| Modelo | Params | RAM (.npz) | Latência (CPU, 1 thread, p50) | Idiomas |
|---|---|---|---|---|
| SmolLM-135M | 135M | ~330 MB | ~134 ms/token (enchimento) / ~249 ms/token (estacionária, >512) | EN |
| SmolLM2-135M-Instruct | 135M | ~330 MB | mesma arquitetura do SmolLM-135M | EN |
| SmolLM2-360M / 1.7B | 360M / 1.7B | — | transplante suportado, sem benchmark publicado | EN |
| Qwen2.5-0.5B / 0.5B-Instruct | 500M | ~900 MB | ~400ms/token (estimado, 1 thread) | EN, PT, ZH, multilíngue |

> Medições de 24/08/2026 pós-correção RoPE (`afa1765`) em Aspire A515-54 (i5-10210U, 1 thread BLAS, `min_p=0.05`, 600 tokens, `OMP=1`) — anteriores às otimizações de 0.9.4/0.9.5 (GQA+JIT+prep hoje ficam em ~97–113 ms/token estacionário): pico RSS ~1.28 GB, cache O(1) 70.8 MB, `profile_layer.py` breakdown ~13 ms/camada → ~398 ms/token (30L). Valores oscilam ±60% por thermal throttling — comparar sempre A/B intercalado.

---

## Instalação

Requer **Python 3.10+**.

```bash
git clone https://github.com/tiagouzl/little-hawk
cd little-hawk

python3 -m venv venv
source venv/bin/activate

# Core de inferência — sem nenhum framework web
pip install numpy safetensors huggingface_hub tokenizers
```

Alternativamente, instale localmente como pacote (modo editável):

```bash
pip install -e .            # só o motor (sem FastAPI)
pip install -e ".[api]"     # motor + servidor FastAPI
pip install -e ".[dev]"     # + pytest, ruff, httpx (inclui [api])
# com JIT numba opcional:
pip install -e ".[jit]"
```

> O motor (`engine/`, `runtime/`) não importa FastAPI/uvicorn — eles são extra `[api]`, usados apenas por `api/server.py`. "Sem frameworks" é literal para quem só roda `infer`/`transplant`.

Os arquivos `.npz` gerados pelos transplants não são versionados (`*.npz` no `.gitignore`). Os `_meta.json` (vocabulário do doador) são versionados. Cada usuário extrai o `.npz` localmente a partir dos modelos em cache do HuggingFace. O `_meta.json` embute o vocabulário do doador — encode/decode funciona sem cache HF.

---

## Uso rápido

### Modo demo (sem download, pesos aleatórios)

Valida o pipeline completo imediatamente:

```bash
python little_hawk_cli.py infer --prompt "hello world"
```

> Compatibilidade: a invocação legada por flags (`python little_hawk_cli.py --prompt "..."`) continua funcionando e é traduzida automaticamente para `infer`.

### SmolLM-135M (inglês)

```bash
# Transplante — baixa ~540 MB, extrai 30 camadas (~3 min)
# (padrão sem --layers: 4 camadas — modo reduzido; use 30 para o modelo completo)
python little_hawk_transplant.py --layers 30

# Inferência
python little_hawk_cli.py infer \
  --weights little_hawk_weights.npz \
  --prompt "attention and memory are the foundations of"
```

### Qwen2.5-0.5B (multilíngue / português)

```bash
# Transplante — baixa ~1 GB, extrai 24 camadas
python little_hawk_transplant_qwen.py

# Inferência
python little_hawk_cli.py infer \
  --weights qwen_weights.npz \
  --prompt "atenção e memória são os fundamentos"
```

Validação rápida (sem inferência) — garante que os scripts compilam:

```bash
make check
```

---

## Comandos CLI

O CLI usa subcomandos para melhor organização:

```bash
# Ver ajuda geral
python little_hawk_cli.py --help

# Ver ajuda de um subcomando específico
python little_hawk_cli.py infer --help
```

### Subcomando `infer`

Executa inferência com o modelo:

```
--weights       Caminho para o .npz (omitir = modo demo)
--prompt        Texto de entrada (obrigatório)
--max-tokens    Tokens a gerar (padrão: 80)
--temperature   Temperatura de amostragem (padrão: 0.7)
--top-k         Top-K sampling (padrão: 40)
--top-p         Nucleus sampling (padrão: 0.92)
--rep-penalty   Penalidade de repetição (padrão: 1.15; 1.0 desativa)
--min-p         Min-P sampling (padrão: 0.0 = desativado; 0.05–0.1 estabiliza gerações longas)
--eviction      Política de evicção: fifo (default), nexus ou nexus-salience — ver [Políticas de Evicção](#políticas-de-evicção)
--no-panel      Sem painel de telemetria em tempo real
```

### Subcomando `chat`

Modo interativo / chat contínuo (mesmas opções de sampling do `infer`, sem `--prompt`):

```bash
python little_hawk_cli.py chat --weights little_hawk_weights.npz
```

Digite `sair`, `exit` ou `quit` para encerrar.

### Subcomando `transplant`

Transplanta pesos de modelo HuggingFace:

```
--model         smollm-135m, smollm2-135m, smollm2-135m-instruct,
                smollm2-360m, smollm2-1.7b ou qwen2.5-0.5b
--layers        Número de camadas a extrair
```

O transplante Qwen usa o checkpoint `Qwen/Qwen2.5-0.5B-Instruct` por padrão (`--model-id` no script aceita também o base). Para conversar com um checkpoint Instruct, use o subcomando `chat` com os pesos transplantados: ele monta o histórico no template nativo do modelo. Com modelo-base, o `chat` avisa que não há template de conversa e encerra — base é completador de texto, use o `infer`.

### Subcomando `api`

Inicia servidor FastAPI:

```
--weights       Caminho para o .npz
--host          Host do servidor (padrão: 0.0.0.0)
--port          Porta do servidor (padrão: 8000)
```

---

## API FastAPI (servidor opcional)

Suba o servidor:

```bash
make run-api
# ou
uvicorn api.server:app --reload
```

Chame o endpoint `/generate` (SSE):

```bash
curl -N -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"atenção e memória","max_tokens":32}'
```

Saída chega token a token (text/event-stream). Se `little_hawk_weights.npz` não existir, o servidor cai em modo demo.

Controles operacionais (variáveis de ambiente):

| Variável | Padrão | Função |
|---|---|---|
| `LITTLE_HAWK_MAX_CONCURRENCY` | `2` | Gerações simultâneas; demais ficam em fila |
| `LITTLE_HAWK_TIMEOUT_SECS` | `300` | Timeout por stream — emite evento de erro e cancela a inferência |
| `LITTLE_HAWK_WEIGHTS` | `little_hawk_weights.npz` | Caminho dos pesos |
| `LITTLE_HAWK_SINK_SIZE` | `4` | Slots de attention sink do cache |
| `LITTLE_HAWK_WINDOW_SIZE` | `508` | Slots da janela deslizante; `sink + window` é o contexto máximo |

O `/health` reporta `sink_size`, `window_size` e `max_context_tokens` efetivos. Janelas maiores eliminam a cauda sequencial do prefill em prompts longos, ao custo de mais RAM — perfil medido em [docs/PERFORMANCE_API.md](docs/PERFORMANCE_API.md).

A API também aceita `"min_p"` no corpo da requisição. A desconexão do cliente cancela a inferência de forma cooperativa.

---

## Benchmarks

Benchmarks automatizados de memória, latência e qualidade (re-sincronizados pós-RoPE `rotate_half`, `afa1765`):

```bash
# com pesos reais (SmolLM-135M, 1 thread — recomendado para baseline estável):
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/benchmark.py --gen-tokens 600 --json bench.json
# → pico RSS ~1.28 GB, cache 70.8 MB constante, p50 enchimento ~134 ms / estacionária ~249 ms

# comparação de perplexidade contra o contexto completo (requere torch CPU):
python scripts/benchmark.py --compare-hf
```

Métricas reportadas: pico RSS, pegada do cache O(1) (70.8 MB para 30 camadas, buffers reutilizados), ms/token por fase (enchimento vs estacionária) com p50/p95, NLL teacher-forced em texto único (mean ~4.42, ppl ~83) e detectores de drift na geração livre (`min_p=0.05` evita colapso).

Benchmark padronizado de latência, com warm-up e uma thread:

```bash
python scripts/benchmark_latency.py --weights little_hawk_weights.npz --tokens 100
```

Para investigar o custo de cada componente do forward pass (breakdown por estágio, 1 thread BLAS):

```bash
python scripts/profile_layer.py
```

O suporte JIT é opcional e **opt-in** (sem Numba o projeto usa NumPy vetorizado com mesma semântica). Requer `numba` + variável de ambiente:

```bash
pip install -e '.[jit]'          # instala numba>=0.58.0
LITTLE_HAWK_JIT=1 python little_hawk_cli.py infer --prompt "hello world"
LITTLE_HAWK_JIT=1 python scripts/profile_layer.py   # compara vs NumPy puro
LITTLE_HAWK_JIT=1 python scripts/benchmark_latency.py --weights little_hawk_weights.npz --tokens 100
```

> Nota de performance (medido em `0.9.4`, MHA, `engine/jit_kernels.py:1`): em decode batch-1 o ganho de JIT em RMSNorm/SwiGLU é nulo (~2% do passo); já a RoPE sobre o KV cache por camada (`_jit_rope_apply`, fused, bit-idêntico) é ~8–9× mais rápida que NumPy puro. Com pesos reais, 1 thread BLAS e `LITTLE_HAWK_JIT=1`, o passo estacionário caiu ~1,5× (165,7 → 109,9 ms/token no A/B intercalado). Com GQA=3 + otimizações posteriores, o passo estacionário atual fica em ~97 ms/token com JIT (~113 ms sem) **com o governor de CPU em `powersave`** — forçando `cpufreq performance` (e medindo quente) ele cai para **~70 ms/token**. JIT mantido como extra opcional opt-in.

GQA nativo também é **opt-in** (default = MHA, comportamento inalterado):

```bash
LITTLE_HAWK_N_KV_HEADS=3 LITTLE_HAWK_JIT=1 python -m cli.main infer --weights little_hawk_weights.npz --prompt "hello world"
```

> Medido com os pesos SmolLM-135M, 1 thread e A/B intercalado do passo estacionário: **164,9 → 114,2 ms/token (1,47×)** sem JIT e **117,7 → 99,1 ms/token (1,19×)** com `LITTLE_HAWK_JIT=1`. O cache K/V encolhe para `(1, n_kv_heads, 512, 64)`, a RoPE roda só nas cabeças KV e a atenção agrupa o matmul sem expandir K/V; `load_weights` fatia os pesos K/V expandidos pelo transplante. Equivalente ao MHA expandido (~1e-5 nos logits; `tests/test_equivalence.py` contra o HF passa com `LITTLE_HAWK_N_KV_HEADS=3`). O backend ONNX não suporta a flag.

> Otimização posterior (bit-idêntica) no passo estacionário: contexto e tabelas RoPE das chaves são calculados 1× por token e reutilizados nas camadas, e `at`/`sm0` só são produzidos na camada 0. A/B intercalado com GQA=3: **121,6 → 112,7 ms/token (1,10×)** sem JIT e **105,7 → 97,0 ms/token (1,12×)** com `LITTLE_HAWK_JIT=1`.

Teste estendido de contexto longo (>512 tokens, exercita position freeze):

```bash
python scripts/test_long_context.py --tokens 1500
```

> 💡 Para gerações longas (>512 tokens), use `--min-p 0.05`: mantém a saída estável ao evitar que tokens raros/byte-level sejam amostrados conforme a distribuição se achata.

---

## Docker

Build e run:

```bash
docker build -t little-hawk .
docker run --rm -p 8000:8000 little-hawk
```

Depois acesse o mesmo endpoint `/generate` via curl ou navegador.

> ⚠️ Pesos não são copiados para a imagem (ver `.dockerignore`). Para servir um modelo real, monte os arquivos de pesos e meta como volume ou aponte `LITTLE_HAWK_WEIGHTS`:
>
> ```bash
> docker run --rm -p 8000:8000 \
>   -v $PWD/little_hawk_weights.npz:/app/little_hawk_weights.npz \
>   -v $PWD/little_hawk_weights_meta.json:/app/little_hawk_weights_meta.json \
>   -e LITTLE_HAWK_WEIGHTS=/app/little_hawk_weights.npz \
>   little-hawk
> ```

---

## Telemetria em tempo real

O CLI exibe um painel atualizado a cada 8 tokens:

```
────────────────────────────────────────────
  LITTLE HAWK  30L · Attn+SwiGLU
────────────────────────────────────────────
  step          72
  win_ptr       76  / 508
  evicções       0
  latência   83.5 ms

  cache [sink|janela]
  [▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
  73/512 slots  (5% sink)

  sink L0 (tok[0])
  [░░░░░░░░░░░░░░░░░░░░] 0.8%

  último token
  'memory'
────────────────────────────────────────────
```

`evicções = 0` significa que o cache O(1) está funcionando — nenhuma realocação de memória ocorreu.

---

## Testes

Execute os testes unitários:

```bash
make test
# ou
python3 -m pytest tests/ -v
```

Os testes cobrem:
- Treino e encode/decode do tokenizer BPE
- Decode streaming byte-safe (UTF-8 multibyte dividido entre tokens)
- Cache O(1): shapes constantes e zero realocação após saturação
- Validação de integridade dos pesos no carregamento
- Sampling determinístico e penalidade de repetição
- API FastAPI (health, SSE, validação de entrada)

Equivalência numérica contra o HF Transformers (opcional; requer `torch` CPU + pesos transplantados):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu transformers
python -m pytest tests/test_equivalence.py -v
```

Lint e formatação (requere `ruff`):

```bash
ruff check .
ruff format --check .
```

---

## Estrutura do projeto

Projeto modular e organizado para facilitar manutenção, testes e extensibilidade:

```
little-hawk/
├── api/                  # Servidor FastAPI (api/server.py)
├── cli/                  # Interface de linha de comando
├── engine/               # Motor de inferência
│   └── jit_kernels.py    # Kernels Numba opcionais com fallback NumPy
├── runtime/              # Tokenizer e núcleo de inferência
├── utils/                # Utilitários e configs
├── scripts/              # Benchmarks, profiling e utilitários de pesos
├── examples/             # Exemplos de uso (ex: demo.py)
├── docs/                 # Documentação
├── data/                 # Dados/corpus/modelos (gitignored)
├── tests/                # Testes unitários + equivalência numérica
├── little_hawk_cli.py    # Wrapper CLI (compatibilidade)
├── pyproject.toml        # Build e empacotamento (PEP 517/621)
└── README.md
```

### Scripts utilitários

Baixe pesos de um modelo HuggingFace:

```bash
python scripts/download_weights.py <repo_id> <filename>
```

### Exemplos

Execute um exemplo de inferência:

```bash
python examples/demo.py
```

---

## Dependências

**Core de inferência** (obrigatórias — zero frameworks):

| Biblioteca | Para quê |
|---|---|
| `numpy` | Toda a álgebra linear |
| `safetensors` | Leitura dos pesos do HuggingFace sem torch |
| `huggingface_hub` | Download dos modelos (só no transplant) |
| `tokenizers` | BPE tokenizer Rust nativo |

**Extras opcionais:**

| Extra | Bibliotecas | Para quê |
|---|---|---|
| `[api]` | `fastapi`, `uvicorn` | Servidor HTTP/SSE (`api/server.py`) |
| `[dev]` | `pytest`, `ruff`, `httpx` (+`[api]`) | Testes e lint |
| `[jit]` | `numba` | Kernels JIT opt-in (RoPE ~8–9× mais rápida; RMSNorm/SwiGLU ~0) |
| `[onnx]` | `torch`, `onnx`, `onnxruntime` | Backend ONNX Runtime opt-in |
| `[equiv]` | `torch`, `transformers` | Teste de equivalência numérica vs HF |

Nenhum PyTorch. Nenhuma GPU. Nenhum framework web no core.

---

## Hardware de referência

Todos os benchmarks foram medidos em:

```
Acer Aspire A515-54
CPU: Intel Core i5-10210U (4 cores, sem AVX-512)
RAM: 8 GB DDR4-2666
GPU: nenhuma (Intel UHD Graphics integrada, não usada)
OS:  Linux Mint 22.3 (Zena, base Ubuntu 24.04) XFCE
```

---

## FAQ

**1. Preciso de GPU para rodar o Little Hawk?**

Não. O Little Hawk foi projetado para rodar 100% em CPU, sem dependências de CUDA ou PyTorch.

**2. O projeto suporta quantos tokens de contexto?**

O contexto é fixo em 512 tokens, com 4 slots reservados para attention sinks e 508 para janela circular. Isso garante uso constante de memória.

**3. Consigo usar outros modelos além de SmolLM-135M e Qwen2.5-0.5B?**

No momento, apenas esses dois modelos são suportados oficialmente, pois o pipeline de transplant foi ajustado para suas arquiteturas. Outros modelos podem exigir adaptações.

**4. Por que não usar PyTorch ou TensorFlow?**

O objetivo do projeto é didático e de engenharia: mostrar cada passo da inferência sem abstrações de frameworks, usando apenas NumPy e matemática explícita.

**5. Como reportar bugs ou sugerir melhorias?**

Abra uma issue no GitHub com detalhes do problema ou sugestão. Pull Requests são bem-vindos!

---

## Como contribuir

Contribuições são muito bem-vindas! Para colaborar com o Little Hawk:

1. Faça um fork deste repositório
2. Crie um branch para sua feature ou correção: `git checkout -b minha-feature`
3. Implemente sua alteração com testes, se possível
4. Garanta que o código está limpo rodando `ruff check .` e `pytest`
5. Abra um Pull Request explicando sua motivação e mudanças

Sugestões, issues e discussões são incentivadas! Veja também o [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Links úteis

- [Documentação oficial do FastAPI](https://fastapi.tiangolo.com/)
- [NumPy](https://numpy.org/)
- [HuggingFace Hub](https://huggingface.co/docs/hub/index)
- [Tokenizers](https://github.com/huggingface/tokenizers)

---

## Referências

- [StreamingLLM — Xiao et al., 2023](https://arxiv.org/abs/2309.17453) — base teórica do Attention Sink e StreamingKVCache
- [LLaMA 2 — Touvron et al., 2023](https://arxiv.org/abs/2307.09288) — arquitetura RMSNorm + SwiGLU + RoPE + GQA
- [RoPE — Su et al., 2021](https://arxiv.org/abs/2104.09864) — Rotary Position Embedding
- [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M) — modelo doador principal
- [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) — modelo multilíngue

---

## Licença

Distribuído sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
