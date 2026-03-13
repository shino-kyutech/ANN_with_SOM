#!/bin/bash
date

qbp=200
air=0
n0=10
ls=1000

width=20
np=1
trunc=30
sfact=0.6
seed=701
size=som_10K
#qsize=10K
qsize=00
nflip=10
uhalf=1
spow=1
nn=30
nt=16
tp=1.0
ssize=1000

data=MNIST

for width in 18 20 22 ; do
#for qbp in 2 4 6 8 10 20 30 40 50 ; do
#seed=601
#for seed in 601 602 603 ; do
#for ssize in 1000 2000 3000 4000 8000 15000 20000 ; do
#for trunc in -100 -200 -300 -400 -500 ; do
#for air in 20000 40000 1000000 ; do
#air=400000
#nflip=10
#qsize=homemade_49_1_10K
#for qsize in homemade_var_10K hard_1K very_hard_1K easy_1K very_easy_1K ; do
#for np in 12 26 ; do
pv=pivot_FS_R7_FLIP_NEW_Q${qbp}_A${air}_N0_${n0}_L${ls}_w${width}_n${np}_nn${nn}_s${seed}_k${trunc}_d${size}_qbp${ssize}_q${qsize}_f${nflip}_sf${sfact}_u${uhalf}_p${spow}
./make_sketch_by_AIR_fs_NN_R7_FLIP_MNIST.sh $qbp $air $n0 $ls $width $np $trunc $sfact $seed $size $qsize $nflip $uhalf $spow $nn $nt $tp $ssize
./num_k_for_recall_without_bkt.sh $pv 0 0 1.0 1.0 0.2 0 0 00_09 $nt INTEL $data | tee score_MNIST/score_00_q_00_09_$pv.csv
./num_k_for_recall_without_bkt.sh $pv 0 9 1.0 1.0 0.2 0 0 00_09 $nt INTEL $data | tee score_MNIST/score_00_09_q_00_09_$pv.csv

done
#done
#done
date
