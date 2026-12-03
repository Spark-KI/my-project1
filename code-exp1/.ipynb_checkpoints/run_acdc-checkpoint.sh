

#!/bin/bash



python train_ACDC_BCP.py \
    --labelnum 3 \
    --seed 1337 \
    --num 1 \
    --fg_bias 0.2 \
    --use_conf_weight 1 \
    --exp BCP_cw1 \
    > logs/exp1_train_ACDC_label3_seed1337_use_conf_weight1_num1.log 2>&1 &
    
python train_ACDC_BCP.py \
    --labelnum 3 \
    --seed 2026 \
    --num 2 \
    --fg_bias 0.2 \
    --use_conf_weight 1 \
    --exp BCP_cw1 \
    > logs/exp1_train_ACDC_label3_seed2026_use_conf_weight1_num2.log 2>&1 &
    

wait

shutdown -h now