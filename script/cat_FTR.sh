#!/bin/bash
if [ $# -ne 5 ] ; then
echo "Usage>"
echo "1. dataset = DISA or DEEP1B or LAION2B"
echo "2. output ftr_file"
echo "3. prefix of input ftr_files"
echo "4. from"
echo "5. to"

exit 1
fi

dataset=$1; shift

if [ $dataset != DECAF ] && [ $dataset != DEEP1B ] && [ $dataset != LAION2B ] && [ $dataset != PUBMED23 ] && [ $dataset != MNIST ] ; then
echo "Invalid dataset: $dataset"
exit 1
fi

out=$1; shift
prefix=$1; shift
from=$1; shift
to=$1; shift

ds=$(../src/expand_fn.sh ${prefix} ${from} ${to} ".ftr" 1)

for f in $ds ; do
    if [ ! -e $f ]; then
    echo dataset file = $f does not exist
    exit 1
    fi
done

cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_GHP"

echo $cflags

gcc $cflags ../src/cat_FTR.c ../src/ftr.c ../src/e_time.c -o cat_FTR
if [ $? == 1 ] ; then
exit 1
fi

./cat_FTR $out $ds

