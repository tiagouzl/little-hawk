#!/usr/bin/env bash
# perf_check.sh - confirma com contadores de hardware se o decode espera memória.
# Uso: ./scripts/perf_check.sh ./venv/bin/python -m cli.main ...
# Leitura: muitos ciclos parados em memória / LLC-load-misses altos reforçam
# "memory-bound"; poucos, com utilização baixa no roofline_bench, apontam para
# overhead de Python/NumPy.
set -u

if ! command -v perf >/dev/null 2>&1; then
  echo "perf não encontrado: sudo apt install linux-tools-$(uname -r)" >&2
  exit 1
fi

paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo "?")
if [ "$paranoid" != "?" ] && [ "$paranoid" -gt 1 ]; then
  echo "aviso: perf_event_paranoid=$paranoid; se os contadores vierem" \
       "'not supported', rode: sudo sysctl kernel.perf_event_paranoid=1" >&2
fi

EVENTS="cycles,instructions,cache-references,cache-misses"
available=$(perf list 2>/dev/null)
for ev in LLC-loads LLC-load-misses cycle_activity.stalls_mem_any cycle_activity.stalls_l3_miss; do
  if grep -q "$ev" <<<"$available"; then EVENTS="$EVENTS,$ev"; fi
done

echo "eventos: $EVENTS" >&2
perf stat -e "$EVENTS" -- "$@"

cat >&2 <<'EOF'

Para o flame graph (frames nativos da BLAS exigem símbolos):
  py-spy record --native -o decode.svg -- ./venv/bin/python <seu comando>
EOF
