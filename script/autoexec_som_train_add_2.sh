#!/bin/bash
dataset=PUBMED23
num_ftr_filtes=23
w_min=0
w_max=49
seed=123
input_som=NONE.som
info=NONE.info
schedule="schedule_add_2.h"
num_stages=7
pivot=sketch_som_w63
num_k=300
num_seed=6
g_stride=5
r_steps=3
mode=2
output_som="xyz.som"
output_info="xyz.info"
num_thread=8
halfway=0
normalize=1

som_dir="/mnt/ssd/PUBMED23/som"
info_dir="/mnt/e/PUBMED23/info"
prefix="real_norm"

base="PUBMED23_513_add_2"

query=00_09

for n in {10..19} ; do
seed=$((2 * n))

#if [ $n -eq 10 ] ; then
#som="NONE.som"
#else
som="${som_dir}/${base}_${n}_${prefix}.som"
#fi
som2="${som_dir}/${base}_$((n+1))_${prefix}.som"

./som_train_v5.sh $dataset $num_ftr_filtes $w_min $w_max $seed $som $info $schedule $num_stages $pivot $num_k $num_seed $g_stride $r_steps $mode $som2 $info $num_thread $halfway $normalize 

#./som_train_v5.sh PUBMED23 10 0 59 10 $som_dir/PUBMED23_513_10_real_norm.som NONE.info schedule_add.h 7 sketch_som_w63 300 6 5 3 2 $som_dir/PUBMED23_513_11_real_norm.som $info_dir/PUBMED23_513_11_real_norm.info 8 0 1

#./som_evaluate_indexing_by_bmu_v5.sh $dataset 0 $num_ftr_filtes $query $som2 $pivot 0 $num_k $num_seed $g_stride $r_steps $num_thread
./som_build_bmu_bucket_v5.sh $dataset 0 $num_ftr_filtes $query "${base}_$((n+1))_${prefix}" $pivot 123 0 $num_k $num_seed 100000 150 20 4 2 8
done
