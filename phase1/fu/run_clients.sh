#!/bin/bash
# Sobe N clientes em background (use o mesmo comando em train, retrain e unlearn).
# uso: ./run_clients.sh 10 mnist ~/data runs/partition_mnist.json [127.0.0.1:8080]
N=$1; DATASET=$2; ROOT=$3; PART=$4; ADDR=${5:-127.0.0.1:8080}
mkdir -p logs
for ((i=0; i<N; i++)); do
  python client.py --cid "$i" --dataset "$DATASET" --data-root "$ROOT" --partition "$PART" --server "$ADDR" \
    > "logs/client_$i.log" 2>&1 &
done
wait
