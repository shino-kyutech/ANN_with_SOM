#!/bin/bash
if [ $# -ne 2 ] ; then
echo "Usage> som_make_ftr_from_learned_som.sh <input_som> <output_ftr>"
echo "1.  input_som  = filename of learned SOM" 
echo "2.  output_ftr = filename of ftr" 

exit 1
fi

input=$1; shift
output=$1; shift

pr=som_make_ftr_from_learned_som_v3

dr=/mnt/u/MNIST

dataset=MNIST

pr_dir=/mnt/u/TeamDoubleFiltering-SOM/src
ds_dir=/mnt/u/MNIST/dataset
pv_dir=/mnt/u/MNIST/pivot

ulimit -Sn 4000

cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DPARALLEL_ENUM=0"
cflags="$cflags -DPARA_ENUM_INF=0"

cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
#cflags="$cflags -DNUM_SAMPLES=${}"
#cflags="$cflags -DNUM_TEST=${num_test}"
cflags="$cflags -DSOM_DATA_TYPE=DATA_UINT8"
cflags="$cflags -DMAX_GRID_Y=1300"
cflags="$cflags -DMAX_GRID_X=1300"
#cflags="$cflags -DSEED=${seed}"
#cflags="$cflags -DNUM_K_FOR_BMU=${num_k}"
#cflags="$cflags -DVARIABLE_RESOLUTION"
#cflags="$cflags -DNUM_STAGES=${ns}"
cflags="$cflags -DTOROIDAL_SOM"
#cflags="$cflags -DINPUT_SOM_FILE=\"$input\""
#cflags="$cflags -DOUTPUT_PPM_FILE=\"$ppm\""
cflags="$cflags -DPARTITION_TYPE_QBP"

echo $cflags 

lb_list="bit_op ftr e_time sketch quick som_v3 rng"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm

if [ $? == 1 ] ; then
exit 1
fi

./$pr $input $output
