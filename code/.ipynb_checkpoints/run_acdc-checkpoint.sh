#!/bin/bash

# python train_ACDC_BCP.py \
#     --labelnum 7 \
#     --num 1 \
#     --seed 1337 \
#     > origin_train_ACDC_label7_seed1337_num1.log 2>&1 &

# python train_ACDC_BCP.py \
#     --labelnum 7 \
#     --num 1 \
#     --seed 2026 \
#     > origin_train_ACDC_label7_seed2026_num1.log 2>&1 &

python train_ACDC_BCP.py \
    --labelnum 14 \
    --num 1 \
    --seed 1337 \
    > origin_train_ACDC_label14_seed1337_num1.log 2>&1 &

python train_ACDC_BCP.py \
    --labelnum 14 \
    --num 1 \
    --seed 2026 \
    > origin_train_ACDC_label14_seed2026_num1.log 2>&1 &

wait

shutdown -h now
