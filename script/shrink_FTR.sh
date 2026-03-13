#!/bin/bash
if [ $# -ne 8 ] ; then
echo "Usage>"
echo "1. dataset    = DECAF or DEEP1B"
echo "2. ratio      = ratio of shrinkage"
echo "3. output.ftr = output ftr file shrinked"
echo "4. prefix     = prefix of input ftr files"
echo "5. from       = 0, 10, or 90"
echo "6. to         = 9, 19, or 99"
echo "7. sufix      = sufix"
echo "8. offset     = offset of data number to select"
exit 1
fi

dataset=$1; shift
ratio=$1; shift
output=$1; shift
prefix=$1; shift
from=$1; shift
to=$1; shift
sufix=$1; shift
offset=$1; shift

if [ $dataset != DECAF ] && [ $dataset != DEEP1B ]  && [ $dataset != MNIST ] ; then
echo "Invalid dataset: $dataset"
exit 1
fi

range=$(../src/expand_fn.sh ${prefix} ${from} ${to} ${sufix} 0)
ds=$(../src/expand_fn.sh ${prefix} ${from} ${to} ${sufix} 1)

for f in $ds ; do
    if [ ! -e $f ]; then
    echo dataset file = $f does not exist
    exit 1
    fi
done

# echo $ds

cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_GHP"
cflags="$cflags -DBLOCK_SIZE=1"
cflags="$cflags -DOFFSET=${offset}"


gcc $cflags ../src/shrink_FTR.c ../src/ftr.c ../src/e_time.c ../src/rng.c -o shrink_FTR
if [ $? == 1 ] ; then
exit 1
fi

./shrink_FTR $ratio $output $ds

