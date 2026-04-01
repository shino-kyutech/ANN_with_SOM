#!/bin/bash
param_desc="parameters:
dataset     = MNIST, DEEP1B, PUBMED23
bmu_bkt     = bmu_bkt file name"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行

dataset=$1; shift
bmubkt=$1; shift

pr=som_stats_bmu_bucket

source ../src/set_directory.sh SSD $dataset

cc_option="-O3 -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections"
cc_option_mt="-O3 -fopenmp  -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections"
link_option="-Wl,--gc-sections"

#vec_option="-march=native -fopt-info-vec-optimized -fopt-info-vec-missed"

#cc_option_sanitize="$cc_option -fsanitize=undefined"
cc_option_mt_sanitize="$cc_option_mt -fsanitize=undefined"

cflags=$cc_option
#    cflags="$cflags -fsanitize=address -g"
#    cflags="$cflags -fsanitize=undefined"
#cflags="$cflags -DPARALLEL_ENUM=0"
#cflags="$cflags -DPARA_ENUM_INF=0"

#cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_QBP"

echo "$cflags" 

#lb_list="bit_op ftr e_time sketch quick som_v5 rng"
lb_list="som_v6 rng"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

gcc $cflags $pr_dir/$pr.c $lb $link_option -lm -o $pr.out

if [ $? -ne 0 ] ; then
exit 1
fi

./$pr.out $bmubkt
