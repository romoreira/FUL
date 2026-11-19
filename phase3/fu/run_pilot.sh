#!/bin/bash
# run_pilot.sh — piloto completo sem supervisão. Tudo é gravado em $OUT (no D).
#   1. baseline (train), com ordem de batches fixa por execução
#   2. alvos: TARGETS="3 6 7", ou $OUT/targets.txt (mesmos alvos em todas as execuções), ou escolhe 3 pela
#      injeção média ||u|| (maior, mediana, menor) e grava em $OUT/targets.txt
#   3. para cada alvo: retrain (gabarito, + CORR rodadas extras), retrain b (outra ordem: piso de ruído),
#      retrain escalado (termo de Lie), unlearn, analyze
# Cada chamada sem RUN usa a próxima pasta livre: p01, p02, ...  Para 10 execuções, rode 10 vezes.
# Retomável: se cair no meio, a próxima chamada retoma a mesma execução (etapas com done.json são puladas).
# Uso (com o env do torch ativo, dentro da pasta do código):  ./run_pilot.sh
# Variáveis opcionais: OUT, RUN, DATA, ROUNDS, CORR, N, PORT, TARGETS, HP, PY
set -u
CODE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
DATASET=${DATASET:-cifar10}
DATA=${DATA:-/mnt/d/cifar_dataset}
OUT=${OUT:-/mnt/d/ful_runs}
if [ -z "${RUN:-}" ]; then  # próxima execução não concluída (pula as da versão antiga, sem ordem fixa)
  for i in $(seq -w 1 99); do
    d=$OUT/p$i
    [ -f "$d/pilot_done" ] && continue
    if [ -f "$d/cfg.json" ] && ! grep -q '"order_seed"' "$d/cfg.json"; then continue; fi
    RUN=$d; break
  done
fi
N=${N:-10}
ROUNDS=${ROUNDS:-30}
CORR=${CORR:-10}
PORT=${PORT:-8080}
HP=${HP:-"--num-clients $N --alpha 0.5 --epochs 1 --batch-size 64 --lr 0.05 --hv-probes 2 --hv-batches 10"}
PART=${PART:-$OUT/partition_cifar.json}
LOGS=$RUN/logs

mkdir -p "$OUT" "$LOGS"
exec > >(tee -a "$OUT/pilot.log") 2>&1

# reaproveita a partição do teste rápido, se existir, para todas as execuções usarem a mesma
if [ ! -f "$PART" ] && [ -f "$CODE/runs/partition_cifar.json" ]; then
  cp "$CODE/runs/partition_cifar.json" "$PART" && echo "[info] partição copiada do teste rápido para $PART"
fi

run_step() {  # run_step <nome> <pasta de saída> <args do server...>
  local name=$1 outdir=$2; shift 2
  if [ -f "$outdir/done.json" ]; then echo "[pular] $name (já concluído)"; return 0; fi
  local extra=()
  [ -f "$outdir/cfg.json" ] && extra=(--overwrite)
  echo "[$(date '+%F %T')] início $name"
  "$PY" "$CODE/server.py" --address "127.0.0.1:$PORT" "$@" "${extra[@]}" > "$LOGS/$name.server.log" 2>&1 &
  local sp=$!
  until (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
    kill -0 "$sp" 2>/dev/null || { echo "[erro] servidor de $name caiu: $LOGS/$name.server.log"; return 1; }
    sleep 2
  done
  local cps=()
  for ((i = 0; i < N; i++)); do
    "$PY" "$CODE/client.py" --cid "$i" --dataset "$DATASET" --data-root "$DATA" --partition "$PART" \
      --server "127.0.0.1:$PORT" > "$LOGS/$name.client_$i.log" 2>&1 &
    cps+=($!)
  done
  wait "$sp"; local rc=$?
  sleep 3
  kill "${cps[@]}" 2>/dev/null; wait "${cps[@]}" 2>/dev/null
  if [ "$rc" -ne 0 ] || [ ! -f "$outdir/done.json" ]; then
    echo "[erro] $name falhou (rc=$rc): $LOGS/$name.server.log"; return 1
  fi
  echo "[$(date '+%F %T')] fim $name"
}

pick_targets() {
  "$PY" - "$RUN/metrics.jsonl" <<'EOF'
import json, sys, statistics as st
u = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") != "train":
        continue
    for i, m in r["clients"].items():
        u.setdefault(int(i), []).append(m["u_norm"])
order = sorted(u, key=lambda i: -st.mean(u[i]))
for i in order:
    print(f"  cliente {i}: ||u|| médio = {st.mean(u[i]):.5f}", file=sys.stderr)
print(" ".join(str(i) for i in dict.fromkeys([order[0], order[len(order) // 2], order[-1]])))
EOF
}

echo "================ piloto: $RUN  ($(date '+%F %T'))"
run_step baseline "$RUN" --mode train --run "$RUN" --dataset "$DATASET" --data-root "$DATA" \
  --partition "$PART" --rounds "$ROUNDS" $HP || exit 1

if [ -n "${TARGETS:-}" ]; then
  echo "$TARGETS" > "$RUN/targets.txt"
elif [ -f "$RUN/targets.txt" ]; then
  :
elif [ -f "$OUT/targets.txt" ]; then
  cp "$OUT/targets.txt" "$RUN/targets.txt"
else
  pick_targets > "$RUN/targets.txt"
  cp "$RUN/targets.txt" "$OUT/targets.txt"
fi
TARGETS=$(cat "$RUN/targets.txt")
echo "[info] alvos: $TARGETS"

for K in $TARGETS; do
  run_step "retrain_k$K"        "$RUN/retrain_k$K"        --mode retrain --run "$RUN" --target "$K" \
    --extra-rounds "$CORR" || continue
  run_step "retrain_k${K}_b"      "$RUN/retrain_k${K}_b"      --mode retrain --run "$RUN" --target "$K" \
    --tag b --reshuffle || continue
  run_step "retrain_k${K}_scaled" "$RUN/retrain_k${K}_scaled" --mode retrain --run "$RUN" --target "$K" --scaled || continue
  run_step "unlearn_k$K"        "$RUN/unlearn_k${K}_tangent" --mode unlearn --run "$RUN" --target "$K" \
    --correction-rounds "$CORR" || continue
  U="$RUN/unlearn_k${K}_tangent"
  if [ ! -f "$U/summary.json" ]; then
    "$PY" "$CODE/analyze.py" --unlearn "$U" --retrain "$RUN/retrain_k$K" "$RUN/retrain_k${K}_b" \
      --scaled "$RUN/retrain_k${K}_scaled" --csv "$OUT/results.csv" | tee "$LOGS/analyze_k$K.log"
  fi
done
touch "$RUN/pilot_done"
echo "================ piloto concluído ($(date '+%F %T')). Resultados: $OUT/results.csv"
