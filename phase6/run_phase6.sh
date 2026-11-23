#!/usr/bin/env bash
# Fase 6: PathMNIST (MedMNIST v2) com o protocolo e o motor do CIFAR-10.
#   1. treino federado (10 execuções)               -> $OUT/pNN              (phase6.py)
#   2. unlearning de todos os clientes               -> $OUT/pNN/phase4/k*.json  (phase4.py, o mesmo do CIFAR)
#   3. figuras e tabelas                             -> $OUT/figs              (regra calibrada nos clientes 2, 6, 7)
#                                                    -> $OUT/figs_cifar_threshold (limiar do CIFAR, sem recalibrar)
#   4. comparação CIFAR-10 x PathMNIST               -> $OUT/figs_compare
# Retomável: rode de novo e ele continua de onde parou.
#
# Variáveis: DATA (pasta do pathmnist.npz), OUT, CIFAR (execuções do CIFAR), RUNS (10), PY (python),
#            TARGETS (all), TRAIN_EXTRA (args extras do treino), EXTRA (args extras do phase4.py)
set -u
DATA=${DATA:-/mnt/d/DATASET_MEDMNIST}
OUT=${OUT:-/mnt/d/ful_runs_p6}
CIFAR=${CIFAR:-/mnt/d/ful_runs_p3}
RUNS=${RUNS:-10}
PY=${PY:-python}
TARGETS=${TARGETS:-all}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
EXTRA=${EXTRA:-}
CODE=$(cd "$(dirname "$0")" && pwd)
LOGS="$OUT/logs"
mkdir -p "$LOGS"
stamp() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(stamp)] 1/4 treino federado ($RUNS execuções)" | tee -a "$LOGS/phase6.log"
# shellcheck disable=SC2086
"$PY" "$CODE/phase6.py" train --data "$DATA" --out "$OUT" --runs "$RUNS" $TRAIN_EXTRA 2>&1 | tee -a "$LOGS/phase6.log"

echo "[$(stamp)] 2/4 unlearning (alvos: $TARGETS)" | tee -a "$LOGS/phase6.log"
# shellcheck disable=SC2086
"$PY" "$CODE/phase4.py" --out "$OUT" --targets "$TARGETS" $EXTRA 2>&1 | tee -a "$LOGS/phase6.log"

echo "[$(stamp)] 3/4 figuras e tabelas" | tee -a "$LOGS/phase6.log"
"$PY" "$CODE/phase4_figures.py" --out "$OUT" --dest "$OUT/figs" 2>&1 | tee -a "$LOGS/phase6.log"
"$PY" "$CODE/phase4_figures.py" --out "$OUT" --dest "$OUT/figs_cifar_threshold" \
    --fixed-nu 0.6232193104904615 2>&1 | tee -a "$LOGS/phase6.log"

if ls "$CIFAR"/p*/phase4/k*.json >/dev/null 2>&1; then
  echo "[$(stamp)] 4/4 comparação CIFAR-10 x PathMNIST" | tee -a "$LOGS/phase6.log"
  "$PY" "$CODE/compare_datasets.py" --cifar "$CIFAR" --medical "$OUT" --name PathMNIST --sub phase4 \
      --dest "$OUT/figs_compare" 2>&1 | tee -a "$LOGS/phase6.log"
else
  echo "[$(stamp)] 4/4 pulada: resultados do CIFAR não encontrados em $CIFAR" | tee -a "$LOGS/phase6.log"
fi
echo "[$(stamp)] fim. Figuras: $OUT/figs, $OUT/figs_cifar_threshold, $OUT/figs_compare" | tee -a "$LOGS/phase6.log"
