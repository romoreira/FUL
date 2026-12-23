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
# Variables: CIFAR, PATHM, STAGE, TAG; SKIP_DATA=1 keeps the four data archives already in $STAGE (they do not change
# between code releases) and rebuilds only the figures, the code snapshot and the checksums.
set -euo pipefail
CIFAR=${CIFAR:-/mnt/d/ful_runs_p3}
PATHM=${PATHM:-/mnt/d/ful_runs_p6}
STAGE=${STAGE:-/mnt/d/zenodo_fedriver}
TAG=${TAG:-v1.1.0}
SKIP_DATA=${SKIP_DATA:-0}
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

if [ "$SKIP_DATA" = 1 ]; then
  for f in fedriver_results_cifar10.tar.gz fedriver_results_pathmnist.tar.gz fedriver_history_cifar10.tar fedriver_history_pathmnist.tar; do
    [ -f "$STAGE/$f" ] || { echo "SKIP_DATA=1 but $STAGE/$f is missing" >&2; exit 1; }
  done
  echo "data archives kept from $STAGE"
else
  results fedriver_results_cifar10.tar.gz   "$CIFAR"
  results fedriver_results_pathmnist.tar.gz "$PATHM"
  history fedriver_history_cifar10.tar      "$CIFAR"
  history fedriver_history_pathmnist.tar    "$PATHM"
fi

echo "figures"
rm -rf "$STAGE/fedriver_paper_figures" "$STAGE/fedriver_paper_figures.tar.gz"
CIFAR="$CIFAR" PATHM="$PATHM" DEST="$STAGE/fedriver_paper_figures" bash "$REPO/phase6/make_paper_figures.sh"
( cd "$STAGE" && tar -czf fedriver_paper_figures.tar.gz fedriver_paper_figures && rm -rf fedriver_paper_figures )

echo "code: tag $TAG"
rm -f "$STAGE"/FUL-*.zip
git -C "$REPO" archive --format=zip --prefix="FUL-$TAG/" -o "$STAGE/FUL-$TAG.zip" "$TAG"

( cd "$STAGE" && sha256sum fedriver_*.tar* "FUL-$TAG.zip" > SHA256SUMS.txt )
ls -lh "$STAGE"
