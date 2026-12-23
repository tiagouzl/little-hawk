# Desempenho da API

A API permite ajustar a janela de contexto sem alterar o código:

- `LITTLE_HAWK_SINK_SIZE` — slots de sink (padrão `4`).
- `LITTLE_HAWK_WINDOW_SIZE` — slots da janela deslizante (padrão `508`).
- `LITTLE_HAWK_TIMEOUT_SECS` — timeout global do SSE (padrão `300`).

A capacidade total reportada em `/health` é `sink_size + window_size`.

## Perfil medido no Acer Aspire A515-54 (8 GB, Qwen2.5-0.5B)

O perfil experimental abaixo foi medido com duas requisições simultâneas,
prompt de 769 tokens e 32 tokens gerados por requisição:

```bash
LITTLE_HAWK_SINK_SIZE=4 \
LITTLE_HAWK_WINDOW_SIZE=1020 \
LITTLE_HAWK_MAX_CONCURRENCY=2 \
LITTLE_HAWK_TIMEOUT_SECS=300 \
OPENBLAS_NUM_THREADS=4 \
OMP_NUM_THREADS=4 \
python -m uvicorn api.server:app
```

Com `max_context_tokens=1024`, as duas requisições terminaram em cerca de
49 segundos. Com a capacidade padrão de 512, terminaram em cerca de 122
segundos nas mesmas condições. O pico RSS do servidor subiu de cerca de
2.070 MiB para 2.219 MiB. A execução também usou swap; portanto, o perfil
1024 é uma opção medida, não uma garantia de margem para qualquer carga.

As variáveis `OPENBLAS_NUM_THREADS` e `OMP_NUM_THREADS` devem ser definidas
antes da importação do NumPy. Quatro threads foram mais rápidas que a
configuração sem limite explícito nos testes deste processador; outros
computadores devem medir o próprio valor ideal.

Mantenha a janela padrão de 508 quando a prioridade for menor consumo de
memória. Prompts maiores que `max_context_tokens` ainda usam uma cauda
sequencial no `prefill`; este ajuste elimina essa cauda apenas quando o
prompt cabe na janela configurada.
