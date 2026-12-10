#!/bin/bash
param_desc="parameters:
dataset    = MNIST, DEEP1B, PUBMED23
input_som  = filename of learned SOM 
output_ftr = filename of ftr
num_samples = number f sampled data (0 for all)
seed        = random seed"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行

pr=som_make_ftr_from_learned_som_v9

dataset=$1; shift
input=$1; shift
output=$1; shift
num_samples=$1; shift
seed=$$1; shift

source ../src/set_directory.sh SSD $dataset

ulimit -Sn 4000

cflags="-O3 -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections -Wl,--gc-sections"

cflags="$cflags -DPARALLEL_ENUM=0"
cflags="$cflags -DPARA_ENUM_INF=0"

cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
if [ $num_samples -gt 0 ] ; then
cflags="$cflags -DNUM_SAMPLES=${num_samples}"
fi 
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
#cflags="$cflags -DNUM_SAMPLES=${}"
cflags="$cflags -DSOM_DATA_TYPE=DATA_UINT8"
cflags="$cflags -DMAX_GRID_Y=1300"
cflags="$cflags -DMAX_GRID_X=1300"
cflags="$cflags -DSEED=${seed}"
#cflags="$cflags -DNUM_K_FOR_BMU=${num_k}"
#cflags="$cflags -DVARIABLE_RESOLUTION"
#cflags="$cflags -DNUM_STAGES=${ns}"
cflags="$cflags -DTOROIDAL_SOM"
#cflags="$cflags -DINPUT_SOM_FILE=\"$input\""
#cflags="$cflags -DOUTPUT_PPM_FILE=\"$ppm\""
cflags="$cflags -DPARTITION_TYPE_QBP"

echo $cflags 

lb_list="bit_op ftr e_time sketch quick som rng"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

gcc $cflags $pr_dir/$pr.c $lb -o $pr.out -lm

if [ $? == 1 ] ; then
exit 1
fi

./$pr.out $input $output
