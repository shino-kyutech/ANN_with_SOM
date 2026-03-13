#!/bin/bash
if [ $# -ne 1 ] ; then
echo "Usage> som.sh <num_ftr_filtes> <seed>"
exit 1
fi

nf=$1; shift
sd=$1; shift

dataset=MNIST
pr=som_make_synthetic_data
dr=/mnt/u/MNIST
dataset=MNIST
pr_dir=/mnt/u/TeamDoubleFiltering-SOM/src
ds_dir=/mnt/u/MNIST/ftr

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

echo $ds

cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_GHP"
cflags="$cflags -DUSE_SYNTHETIC_DATA_ONLY"
cflags="$cflags -DSEED=1234"

echo $cflags 

gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c -lm -o $pr
if [ $? == 1 ] ; then
exit 1
fi

./$pr $ds
