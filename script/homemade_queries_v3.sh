#!/bin/bash
if [ $# -ne 13 ] ; then
echo "Usage> "
echo "1. dataset     = DECAF, DEEP1B, LAION2B, or PUBMED23"
echo "2. storage     = HDD, INTEL, GEN4"
echo "3. prefix      = prefix of input ftr files"
echo "4. from        = 0, 10, or 90"
echo "5. to          = 9, 19, or 99"
echo "6. sufix       = sufix"
echo "7. sample_ds_size = size of sample dataset (100K, 1M, ... ), or ALL or RAMDOM"
echo "8. weight1     = ratio of weighted sum (-1 for variable weight)"
echo "9. weight2     = ratio of weighted sum (minimum variable weight * 10)"
echo "10. offset      = offset of data_id of made queries"
echo "11. seed       = random seed"
echo "12. #queries   = number of queries to be made"
echo "13. output.ftr = output ftr file"
exit 1
fi

dataset=$1; shift
storage=$1; shift
prefix=$1; shift
from=$1; shift
to=$1; shift
suffix=$1; shift
size=$1; shift
w1=$1; shift
w2=$1; shift
offset=$1; shift
seed=$1; shift
nq=$1; shift
ftr=$1; shift

cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"

source ../src/set_directory.sh $storage $dataset

range=$(../src/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 0)

ds=$(../src/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 1)

if [ $size == RANDOM ] ; then
  cflags="$cflags -DRANDOM_QUERY"
elif [ $size != ALL ] ; then
  if [ $dataset == LAION2B ] ; then
    sd="$ds_dir/laion2b_50_99_shrinked_${size}.ftr"
  else
    sd="$ds_dir/ds_sample_${size}.ftr"
  fi
  if [ ! -e $sd ]; then
    echo "sample dataset $sd does not exist."
    exit
  fi
  cflags="$cflags -DSAMPLE_DATASET=\"${sd}\""
  cflags="$cflags -DWEIGHT1=${w1}"
  cflags="$cflags -DWEIGHT2=${w2}"
fi
cflags="$cflags -DDATA_ID_OFFSET=${offset}"
cflags="$cflags -DNUM_SELECT=${nq}"
cflags="$cflags -DOUTPUT_FTR_FILE=\"${ftr}\""
cflags="$cflags -DSEED=$seed"

# unused but required parameters
cflags="$cflags -DFTR_ON_MAIN_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DPARTITION_TYPE_QBP"

echo $cflags

lb_list="ftr e_time"
lb=""

for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done
pr=homemade_queries_v2
gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm

if [ $? == 1 ] ; then
echo compile error
exit 1
fi

time ./$pr $ds
