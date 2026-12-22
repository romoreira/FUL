#!/usr/bin/env bash
# Builds the files of the Zenodo record. Reads the run folders and the git tag; writes only to $STAGE.
#
#   fedriver_results_cifar10.tar.gz      configs, partitions, w0/final weights, training metrics, per-removal results
#   fedriver_results_pathmnist.tar.gz    same for PathMNIST
#   fedriver_history_cifar10.tar         per-round history (rounds/), needed to rerun unlearning without retraining
#   fedriver_history_pathmnist.tar       same for PathMNIST
#   fedriver_paper_figures.tar.gz        figures and tables of the paper, regenerated from the results
#   FUL-<tag>.zip                        code snapshot of the tagged commit
#   SHA256SUMS.txt                       checksums of the files above
#
# Phase-3 artifacts (retrain_k*, unlearn_k*_tangent, persample.pt, models.pt) are not used by the paper and stay out.
# Variables: CIFAR, PATHM, STAGE, TAG
set -euo pipefail
CIFAR=${CIFAR:-/mnt/d/ful_runs_p3}
PATHM=${PATHM:-/mnt/d/ful_runs_p6}
STAGE=${STAGE:-/mnt/d/zenodo_fedriver}
TAG=${TAG:-v1.0.0}
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$STAGE"

results() {  # results <archive> <runs folder>
  echo "results: $2 -> $STAGE/$1"
  ( cd "$2" && tar -czf "$STAGE/$1" \
      --exclude='p[0-9][0-9]/rounds' --exclude='p[0-9][0-9]/retrain_*' --exclude='p[0-9][0-9]/unlearn_*' \
      --exclude='p[0-9][0-9]/persample.pt' --exclude='p[0-9][0-9]/models.pt' --exclude='p[0-9][0-9]/logs' \
      targets.txt $(ls partition_*.json 2>/dev/null) p[0-9][0-9] )
}
history() {  # history <archive> <runs folder>
  echo "history: $2 -> $STAGE/$1"
  ( cd "$2" && tar -cf "$STAGE/$1" p[0-9][0-9]/rounds )
}

results fedriver_results_cifar10.tar.gz   "$CIFAR"
results fedriver_results_pathmnist.tar.gz "$PATHM"
history fedriver_history_cifar10.tar      "$CIFAR"
history fedriver_history_pathmnist.tar    "$PATHM"

echo "figures"
CIFAR="$CIFAR" PATHM="$PATHM" DEST="$STAGE/fedriver_paper_figures" bash "$REPO/phase6/make_paper_figures.sh"
( cd "$STAGE" && tar -czf fedriver_paper_figures.tar.gz fedriver_paper_figures && rm -rf fedriver_paper_figures )

echo "code: tag $TAG"
git -C "$REPO" archive --format=zip --prefix="FUL-$TAG/" -o "$STAGE/FUL-$TAG.zip" "$TAG"

( cd "$STAGE" && sha256sum fedriver_*.tar* "FUL-$TAG.zip" > SHA256SUMS.txt )
ls -lh "$STAGE"
