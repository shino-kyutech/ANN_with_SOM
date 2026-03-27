#!/bin/bash
dataset=PUBMED23
num_ftr_filtes=23
w_min=40
w_max=49
seed=1955
input_som=NONE.som
info=NONE.info
schedule="schedule_add.h"
num_stages=8
pivot=sketch_som_w63
num_k=500
num_seed=10
g_stride=4
r_steps=2
mode=0
output_som="xyz.som"
output_info="xyz.info"
num_thread=8
halfway=0
normalize=0

som_dir="/mnt/ssd/PUBMED23/som"
info_dir="/mnt/e/PUBMED23/info"

base="PUBMED23_1025"

query=00_09

for n in {10..19} ; do
seed=$((n * n))

#if [ $n -eq 10 ] ; then
#som="NONE.som"
#else
som="${som_dir}/${base}_${n}.som"
#fi
som2="${som_dir}/${base}_$((n+1)).som"

./som_train_v5.sh $dataset $num_ftr_filtes $w_min $w_max $seed $som $info $schedule $num_stages $pivot $num_k $num_seed $g_stride $r_steps $mode $som2 $info $num_thread $halfway $normalize 
./som_evaluate_indexing_by_bmu_v5.sh $dataset 0 $num_ftr_filtes $query $som2 $pivot 0 $num_k $num_seed $g_stride $r_steps $num_thread

done
