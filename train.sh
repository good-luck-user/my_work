#!/bin/bash

python -m my_model.models.train \
  --model-version v2 \
  --seq-len 96 \
  --pred-len 96 \
  --root-path dataset/ETT-small \
  --data-path ETTm1.csv \
  --data ETTm1 \
  --features M \
  --target OT \
  --embed-size 256 \
  --hidden-size 512 \
  --dropout 0.08 \
  --batch-size 32 \
  --test-batch-size 64 \
  --num-epochs 80 \
  --learning-rate 0.0002 \
  --weight-decay 0.0002 \
  --patience 18 \
  --gpu-id 0 \
  --use-gpu