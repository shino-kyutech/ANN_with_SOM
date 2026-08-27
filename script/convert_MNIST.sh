#!/bin/bash
if [ $# -ne 6 ] ; then
echo "Usage> convert_MNIST.sh <image_file> <label_file> <start> <num> <offset> <output.ftr>\n"
exit 1
fi

if [ ! -e $ftr ]; then
echo dataset file = $f does not exist
exit 1
fi

cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -DMNIST"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_GHP"

gcc $cflags ../src/convert_MNIST_idx_to_ftr.c ../src/ftr.c ../src/e_time.c ../src/rng.c -o convert_MNIST_idx_to_ftr
if [ $? == 1 ] ; then
exit 1
fi

./convert_MNIST_idx_to_ftr $1 $2 $3 $4 $5 $6
