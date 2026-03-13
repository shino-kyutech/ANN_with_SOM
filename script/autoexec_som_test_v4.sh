#!/bin/bash
pv=/pivot_FS_R8_gamma_FLIP_NEW_Q200_A500000_N0_10_L200_w30_n4_nn30_s601_k30_dsom_10K_qbp1000_q00_09_f10_sf0.6_u1_p1
som=/mnt/ssd/MNIST/som/torus_1025_1_5.som
info=NONE.info
num_input=10000
num_seed=6
nt=8
stride=5
mode=0
batch=0

for num_k in 200 250 300 350 400 450 500 ; do
#for stride in 2 3 4 5 6 ; do 
./som_test_v4.sh 0 5 $num_input 1 5 0 333 $som $info $info NONE.ppm NONE.ppm $pv $num_k $num_seed $mode $batch $stride 2 $nt
#done
done
