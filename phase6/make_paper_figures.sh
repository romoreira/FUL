#!/usr/bin/env bash
# Regenerates every data figure and table of the FedRIVER paper from the per-removal results.
# Reads only <run>/pNN/phase4/k*.json (and targets.txt); it does not train or unlearn anything.
#
# Variables: CIFAR (CIFAR-10 runs), PATHM (PathMNIST runs), DEST (output folder), PY (python)
set -euo pipefail
CIFAR=${CIFAR:-/mnt/d/ful_runs_p3}
PATHM=${PATHM:-/mnt/d/ful_runs_p6}
DEST=${DEST:-/mnt/d/fedriver_paper_figures}
PY=${PY:-python}
CODE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DEST"
cd "$CODE"

# an empty pNN/targets.txt hides the run's calibration clients (the root targets.txt applies only when it is absent)
for f in "$CIFAR"/p[0-9][0-9]/targets.txt "$PATHM"/p[0-9][0-9]/targets.txt; do
  if [ -f "$f" ] && [ ! -s "$f" ]; then
    echo "empty $f: remove it (rm \"$f\") so that the root targets.txt applies, then run again" >&2
    exit 1
  fi
done

echo "Fig. 3 (permeation) and the dataset comparison"
"$PY" compare_datasets.py --cifar "$CIFAR" --medical "$PATHM" --name PathMNIST --sub phase4 --dest "$DEST/compare"
cp "$DEST/compare/figM4_permeation.pdf" "$DEST/"

echo "Fig. 5 (server-only ablation)";    "$PY" fig30_big.py   --out "$CIFAR" --dest "$DEST" --prefix cifar_
echo "Fig. 6 (amplification, rotation)"; "$PY" fig31_split.py --out "$CIFAR" --dest "$DEST" --prefix cifar_
echo "Fig. 7 (schedule trade-off)";      "$PY" figM6_split.py --cifar "$CIFAR" --medical "$PATHM" --dest "$DEST"
echo "Fig. 8 (pre-removal indices)";     "$PY" fig26_split.py --out "$CIFAR" --dest "$DEST" --prefix cifar_
echo "Fig. 10 (failed removals)";        "$PY" figM5_big.py   --cifar "$CIFAR" --medical "$PATHM" --dest "$DEST"

echo "Table 4: CIFAR-10 (rule calibrated on clients 2, 6, 7) and PathMNIST (CIFAR-10 threshold, no recalibration)"
"$PY" phase4_figures.py --out "$CIFAR" --dest "$DEST/tables_cifar10"
"$PY" phase4_figures.py --out "$PATHM" --dest "$DEST/tables_pathmnist" --fixed-nu 0.6232193104904615

echo "Fig. 4 (traceability, federation-level CI), Fig. 9 (index trade-off), Tables 3 and 5 (costs, fidelity), review numbers"
"$PY" review_analysis.py --cifar "$CIFAR" --medical "$PATHM" --dest "$DEST/review"
cp "$DEST"/review/figs/cifar_fig19_traceability_cluster-a.pdf "$DEST"/review/figs/cifar_fig19_traceability_cluster-b.pdf \
   "$DEST"/review/figs/index_tradeoff.pdf "$DEST/"

echo "done: $DEST"
