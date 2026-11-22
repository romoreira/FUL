#!/usr/bin/env bash
# Fase 4, offline sobre as execuções já feitas (não usa Flower nem portas):
#   1. alvos da Fase 3 (targets.txt) -> figuras
#   2. varredura com todos os clientes como alvo -> figuras de novo (com tudo)
# Retomável: se parar no meio, rode de novo e ele continua de onde parou.
#
# Variáveis: OUT (padrão /mnt/d/ful_runs_p3), PY (python), SWEEP=0 para parar após a etapa 1,
#            EXTRA para argumentos extras do phase4.py (ex.: EXTRA="--runs p01 p02")
set -u
OUT=${OUT:-/mnt/d/ful_runs_p3}
PY=${PY:-python}
SWEEP=${SWEEP:-1}
EXTRA=${EXTRA:-}
CODE=$(cd "$(dirname "$0")" && pwd)
LOGS="$OUT/logs_phase4"
mkdir -p "$LOGS"
stamp() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(stamp)] etapa 1: alvos da Fase 3" | tee -a "$LOGS/phase4.log"
# shellcheck disable=SC2086
"$PY" "$CODE/phase4.py" --out "$OUT" --targets existing $EXTRA 2>&1 | tee -a "$LOGS/phase4.log"
"$PY" "$CODE/phase4_figures.py" --out "$OUT" 2>&1 | tee -a "$LOGS/phase4.log"

if [ "$SWEEP" = "1" ]; then
  echo "[$(stamp)] etapa 2: varredura com todos os clientes" | tee -a "$LOGS/phase4.log"
  # shellcheck disable=SC2086
  "$PY" "$CODE/phase4.py" --out "$OUT" --targets all $EXTRA 2>&1 | tee -a "$LOGS/phase4.log"
  "$PY" "$CODE/phase4_figures.py" --out "$OUT" 2>&1 | tee -a "$LOGS/phase4.log"
fi
echo "[$(stamp)] fim. Figuras e tabelas: $OUT/phase4_figs" | tee -a "$LOGS/phase4.log"
