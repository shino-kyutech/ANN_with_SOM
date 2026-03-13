#!/bin/bash
if [ $# -ne 2 ] ; then
echo "Usage>"
echo "1. dataset    = DISA or DEEP1B or LAION2B"
echo "2. ftr_file   = ftr file"
exit 1
fi

pr=info_FTR

dataset=$1; shift
source ../src/set_directory.sh SSD $dataset

if [ $dataset != DECAF ] && [ $dataset != DEEP1B ] && [ $dataset != LAION2B ]  && [ $dataset != MNIST ]  && [ $dataset != PUBMED23 ] ; then
echo "Invalid dataset: $dataset"
exit 1
fi

ftr=$1; shift

if [ ! -e $ftr ]; then
echo dataset file = $f does not exist
exit 1
fi

link_option="-Wl,--gc-sections"

cflags="-O3 -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_GHP"

lb_list="ftr e_time sketch rng"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

gcc $cflags $pr_dir/$pr.c $lb $link_option -lm -o $pr

#gcc $cflags ../src/info_FTR.c ../src/ftr.c ../src/e_time.c -o info_FTR
if [ $? == 1 ] ; then
exit 1
fi

./info_FTR $ftr

