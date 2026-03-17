#!/bin/bash
param_desc="parameters:
dataset    = MNIST, PUBMED23, ... 
som_file   = input som file, NONE.som -> no input som
info_file  = input info file, NONE.info -> no input info"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行
dataset=$1; shift
som=$1; shift
info=$1; shift

pr=som_print_info

source ../src/set_directory.sh SSD $dataset

link_option="-Wl,--gc-sections"

cflags="-O3 -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DWITH_TIE_CARE"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
#cflags="$cflags -DPARTITION_TYPE_GHP"
cflags="$cflags -DTRAINING_PHASE"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
cflags="$cflags -DNUM_SAMPLES=${num_train}"
#cflags="$cflags -DSOM_DATA_TYPE=DATA_UINT8"
cflags="$cflags -DSOM_DATA_TYPE=DATA_FLOAT"
#cflags="$cflags -DSOM_DATA_TYPE=DATA_DOUBLE"
cflags="$cflags -DMAX_GRID_Y=1300"
cflags="$cflags -DMAX_GRID_X=1300"
cflags="$cflags -DPARTITION_TYPE_PQBP"
if [ $som != NONE.som ] ; then
cflags="$cflags -DINPUT_SOM_FILE=\"$som\""
fi
if [ $info != NONE.info ] ; then
cflags="$cflags -DINPUT_SOM_INFO_FILE=\"$info\""
fi

echo $cflags 

lb_list="bit_op ftr e_time sketch quick som_v5 rng"

#lb_list="som_v3"

lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

#gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm
gcc $cflags $pr_dir/$pr.c $lb $link_option -lm -o $pr.out

if [ $? == 1 ] ; then
exit 1
fi

./$pr.out $ds
