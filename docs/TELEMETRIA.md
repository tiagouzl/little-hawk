# Telemetria interna

O módulo `engine.probe` fornece eventos leves para investigar o runtime sem
acoplar o motor a um serviço externo. A instrumentação fica desligada por
padrão.

## Ativar

Antes de iniciar o processo:

```bash
LITTLE_HAWK_PROBE=1 python -m uvicorn api.server:app
```

Também é possível ativar/desativar durante a execução:

```python
from engine import probe

probe.enable()
probe.disable()
```

O buffer circular mantém até 50.000 eventos por padrão. Para alterar o limite,
defina `LITTLE_HAWK_PROBE_RING` antes de importar o módulo.

## Eventos e correlação

Cada evento contém `tag`, `t_ns` (relógio monotônico em nanossegundos) e
`cause`, além dos campos específicos do evento. A API cria um identificador
`req-N` para cada geração e propaga esse identificador para a thread que executa
a inferência. Assim, eventos de início, espera pelo lock, camadas e término
podem ser filtrados pela mesma causa.

Causas podem ser aninhadas com `probe.cause("nome")`; o filtro por causa inclui
a própria causa e seus descendentes, sem confundir prefixos como `req-1` e
`req-10`.

Para submeter trabalho manualmente a outra thread, capture o contexto uma vez
por submissão:

```python
with probe.cause("job-42"):
    future = executor.submit(probe.bind(funcao), argumento)
```

## Consultar e exportar

```python
probe.events(tag="layer.", cause="req-42")
probe.summary(tag="req.")
probe.dump_jsonl("probe.jsonl", cause="req-42")
```

O arquivo JSONL é gravado em UTF-8. O buffer suporta emissão e leitura
concorrentes; cada consulta trabalha sobre um snapshot consistente.

## Assinantes

`probe.subscribe(callback, tag="layer.")` recebe eventos cuja tag começa pelo
prefixo indicado. O callback é síncrono e roda na thread que emitiu o evento:
mantenha-o curto e não faça I/O bloqueante. Exceções de assinantes são isoladas
e registradas como `probe.sink_error`.

## Privacidade e limites

Os eventos do runtime devem conter dimensões, identificadores e tempos, nunca
texto de prompt ou de saída. O buffer é em memória e é perdido quando o
processo termina. Esta telemetria é uma ferramenta de diagnóstico local, não
substitui métricas persistentes, tracing distribuído, autenticação ou controles
operacionais de produção.
