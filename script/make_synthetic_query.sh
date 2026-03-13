#!/bin/bash
if [ $# -ne 1 ] ; then
echo "Usage> som.sh <ftr_file_number> <seed>"
exit 1
fi

fn=$1; shift
sd=$1; shift

dataset=MNIST
pr=som_make_synthetic_query
dr=/mnt/u/MNIST
dataset=MNIST
pr_dir=/mnt/u/TeamDoubleFiltering-SOM/src
ds_dir=/mnt/u/MNIST/dataset

from=$fn
to=$fn
prefix=mnist_

ulimit -Sn 4000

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
cflags="$cflags -DSEED=9876"

echo $cflags 

gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c -lm -o $pr
if [ $? == 1 ] ; then
exit 1
fi

./$pr $ds
