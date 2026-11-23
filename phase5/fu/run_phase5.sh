#!/usr/bin/env bash
# Fase 5: histologia colorretal (Kather 2016) com o protocolo do CIFAR-10: SmallCNN, SGD lr 0.05, batch 64,
# ~78 passos locais por rodada, 8 clientes (Dirichlet 0.5), T = 30, R = 10.
#   1. treino federado (10 execuções)          -> $OUT/pNN
#   2. unlearning de todos os clientes          -> $OUT/pNN/unlearn/k*.json
#   3. figuras da histologia                    -> $OUT/figs_calibrated  (regra calibrada em 3 clientes da histologia)
#                                                -> $OUT/figs_cifar_threshold (regra com o limiar do CIFAR, sem recalibrar)
#   4. comparação CIFAR-10 x histologia         -> $OUT/figs_compare
# Retomável: rode de novo e ele continua de onde parou.
#
# Variáveis: DATA, OUT, CIFAR (pasta das execuções do CIFAR), RUNS (10), PY (python),
#            TRAIN_EXTRA (args extras do train, ex.: "--lr 0.02"), EXTRA (args extras do unlearn)
set -u
DATA=${DATA:-/mnt/d/DATASET_COLO/Kather_texture_2016_image_tiles_5000}
OUT=${OUT:-/mnt/d/ful_runs_p5cnn}
CIFAR=${CIFAR:-/mnt/d/ful_runs_p3}
RUNS=${RUNS:-10}
PY=${PY:-python}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
EXTRA=${EXTRA:-}
CODE=$(cd "$(dirname "$0")" && pwd)
LOGS="$OUT/logs"
mkdir -p "$LOGS"
stamp() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(stamp)] 1/4 treino federado ($RUNS execuções)" | tee -a "$LOGS/phase5.log"
# shellcheck disable=SC2086
"$PY" "$CODE/phase5.py" train --data "$DATA" --out "$OUT" --runs "$RUNS" $TRAIN_EXTRA 2>&1 | tee -a "$LOGS/phase5.log"

echo "[$(stamp)] 2/4 unlearning de todos os clientes" | tee -a "$LOGS/phase5.log"
# shellcheck disable=SC2086
"$PY" "$CODE/phase5.py" unlearn --out "$OUT" --targets all $EXTRA 2>&1 | tee -a "$LOGS/phase5.log"

echo "[$(stamp)] 3/4 figuras da histologia" | tee -a "$LOGS/phase5.log"
"$PY" "$CODE/phase4_figures.py" --out "$OUT" --sub unlearn --dest "$OUT/figs_calibrated" 2>&1 | tee -a "$LOGS/phase5.log"
"$PY" "$CODE/phase4_figures.py" --out "$OUT" --sub unlearn --dest "$OUT/figs_cifar_threshold" \
    --fixed-nu 0.6232193104904615 2>&1 | tee -a "$LOGS/phase5.log"

if ls "$CIFAR"/p*/phase4/k*.json >/dev/null 2>&1; then
  echo "[$(stamp)] 4/4 comparação CIFAR-10 x histologia" | tee -a "$LOGS/phase5.log"
  "$PY" "$CODE/compare_datasets.py" --cifar "$CIFAR" --medical "$OUT" --dest "$OUT/figs_compare" 2>&1 | tee -a "$LOGS/phase5.log"
else
  echo "[$(stamp)] 4/4 pulada: resultados do CIFAR não encontrados em $CIFAR" | tee -a "$LOGS/phase5.log"
fi
echo "[$(stamp)] fim. Figuras: $OUT/figs_calibrated, $OUT/figs_cifar_threshold, $OUT/figs_compare" | tee -a "$LOGS/phase5.log"
