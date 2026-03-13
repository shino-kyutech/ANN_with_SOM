#!/bin/bash
if [ $# -ne 11 ] ; then
echo "Usage> som.sh <num_ftr_filtes> <num_train> <num_test> <seed> <#stages> <use_synthetic_or_not> <output_som_file> <input_som_file> <ppm_file> <compact> <nt>"
exit 1
fi

nf=$1; shift
bt=$1; shift
nt=$1; shift
sd=$1; shift
ns=$1; shift
sy=$1; shift
output=$1; shift
input=$1; shift
ppm=$1; shift
compact=$1; shift
nthread=$1; shift

pr=som_train_v0

dr=/mnt/u/MNIST

dataset=MNIST

pr_dir=/mnt/u/TeamDoubleFiltering-SOM/src
ds_dir=/mnt/u/MNIST/dataset

from=0
to=$nf
prefix=mnist_

ulimit -Sn 4000

#range=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 0)

ds=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 1)

for ftr in $ds ; do 
    if [ ! -e $ftr ]; then
    echo "dataset file = $ftr does not exist"
    exit 1
    fi
done

tf=$ds_dir/${prefix}06.ftr

if [ ! -e $tf ]; then
    echo "dataset file (for test) = $tf does not exist"
    exit 1
fi

cflags0="$cflags0 -DNUM_THREADS=$nthread"

if [ $nthread == 1 ] ; then
    cflags="-O3 -Wall -Wno-strict-overflow"
    cflags="$cflags -DPARALLEL_ENUM=0"
    cflags="$cflags -DPARA_ENUM_INF=0"
else
    cflags="-O3 -fopenmp -Wall -Wno-strict-overflow"
    cflags="$cflags -DNUM_THREADS=$nthread"
    if [ $nthread == 2 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=1"
        cflags="$cflags -DPARA_ENUM_INF=1"
    elif [ $nthread == 4 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=2"
        cflags="$cflags -DPARA_ENUM_INF=2"
    elif [ $nthread == 8 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=3"
        cflags="$cflags -DPARA_ENUM_INF=3"
    elif [ $nthread == 16 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=4"
        cflags="$cflags -DPARA_ENUM_INF=4"
    elif [ $nthread == 32 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=5"
        cflags="$cflags -DPARA_ENUM_INF=5"
    else
    echo "Number of threads should be 1, 2, 4, 8 or 16."
    exit
    fi
fi

#cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_GHP"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
cflags="$cflags -DNUM_SAMPLES=${bt}"
cflags="$cflags -DNUM_TEST=${nt}"
cflags="$cflags -DMAX_GRID_Y=300"
cflags="$cflags -DMAX_GRID_X=300"
cflags="$cflags -DSEED=${sd}"
cflags="$cflags -DVARIABLE_RESOLUTION"
cflags="$cflags -DNUM_STAGES=${ns}"
cflags="$cflags -DTOROIDAL_SOM"

if [ $compact -eq 1 ] ; then
cflags="$cflags -DUSE_COMPACT_SOM"
fi

if [ $sy -eq 1 ] ; then
cflags="$cflags -DUSE_SYNTHETIC_DATA_ONLY"
fi
cflags="$cflags -DUSE_PRE_ALLOCATED_FTR_ID"

if [ $output != NONE ] ; then
cflags="$cflags -DOUTPUT_SOM_FILE=\"$output\""
fi
if [ $input != NONE ] ; then
cflags="$cflags -DINPUT_SOM_FILE=\"$input\""
fi
if [ $ppm != NONE ] ; then
cflags="$cflags -DOUTPUT_PPM_FILE=\"$ppm\""
fi

echo $cflags 

lb_list="bit_op ftr e_time sketch quick som"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm

#gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c $pr_dir/som.c -lm -o $pr
if [ $? == 1 ] ; then
exit 1
fi

./$pr $ds $tf
