#!/bin/bash
if [ $# -ne 5 ] ; then
echo "Usage> スクリプト.sh query.ftr num_k { DISA | DISA_SQRT | DEEP1B | LAION2B } sample.ftr"
echo "1. query.ftr   = query file" 
echo "2. num_k       = k"
echo "3. storage     = INTEL, HDD, GEN4 , ... "
echo "4. dataset     = DISA or DEEP1B, ... "
echo "5. sample/ftr  = sample dataset file"
exit 1
fi

qu=$1; shift
nk=$1; shift
st=$1; shift
da=$1; shift
sd=$1; shift
nt=16
pr=make_answer_by_sequential_search_v2

source ../src/set_directory.sh $st $da

ulimit -Sn 4000

qr="$qr_dir/$qu"; shift
if [ ! -e $qr ]; then
  echo query file = $qr does not exist.
  exit
fi

if [ $nt == 1 ] ; then
cflags="-O3 -Wall -Wno-strict-overflow"
else
cflags="-O3 -fopenmp -Wall -Wno-strict-overflow"
cflags="$cflags -DNUM_THREADS=$nt"
fi

cflags="$cflags -DCOMPILE_TIME"
if [ $da = "DISA" ] ; then
cflags="$cflags -DDECAF"
elif [ $da = "DISA_SQRT" ] || [ $dataset == "DECAF_SQRT" ] ; then
cflags="$cflags -DDECAF"
cflags="$cflags -DSQRT_FTR"
elif [ $dataset == "DECAF_F_1500" ] ; then
cflags="$cflags -DDECAF"
elif [ $da = "DEEP1B" ] ; then
cflags="$cflags -DDEEP1B"
elif [ $da = "LAION2B" ] ; then
cflags="$cflags -DLAION2B"
elif [ $da = "MNIST" ] ; then
cflags="$cflags -DMNIST"
else
echo "dataset should be { DISA | DEEP1B | LAION2B | MNIST }"
exit 
fi
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DWITHOUT_FILTERING"
cflags="$cflags -DNARROW_SKETCH"
cflags="$cflags -DPJT_DIM=24"
cflags="$cflags -DPARTITION_TYPE_QBP"
cflags="$cflags -DANSWER_WITH_DATA_ID"
cflags="$cflags -DQUERY=\"$qr\""
cflags="$cflags -DNUM_K=$nk"
cflags="$cflags -DPRINTOUT"

echo $cflags

ds=${ds_dir}/${sd}

if [ ! -e $ds ]; then
  echo dataset file = $ds does not exist
  exit 1
fi

#gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c $pr_dir/kNN_search.c -o $pr
gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c $pr_dir/sketch.c $pr_dir/bit_op.c $pr_dir/quick.c -lm -o $pr

if [ $? == 1 ] ; then
echo "compile error!"
exit 1
fi

time ./$pr $ds

