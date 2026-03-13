#!/bin/bash
if [ $# -ne 7 ] ; then
echo "Usage> som.sh <num_ftr_filtes> <num_train> <num_test> <grid-x> <grid-y> <seed> <variable-resolution>"
exit 1
fi

nf=$1; shift
bt=$1; shift
nt=$1; shift
gy=$1; shift
gx=$1; shift
sd=$1; shift
vr=$1; shift

pr=som_v1

dr=/mnt/u/MNIST

dataset=MNIST

pr_dir=/mnt/u/TeamDoubleFiltering-SOM/src
#pv_dir=/app/pivot
ds_dir=/mnt/u/MNIST/dataset
#bk_dir=/app/bkt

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

cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_GHP"
cflags="$cflags -DNUM_SAMPLES=${bt}"
cflags="$cflags -DNUM_TEST=${nt}"
cflags="$cflags -DMAX_GRID_Y=${gy}"
cflags="$cflags -DMAX_GRID_X=${gx}"
cflags="$cflags -DSEED=${sd}"
if [ $vr -eq 1 ] ; then
cflags="$cflags -DVARIABLE_RESOLUTION"
fi

echo $cflags 

gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c -lm -o $pr
if [ $? == 1 ] ; then
exit 1
fi

./$pr $ds $tf
