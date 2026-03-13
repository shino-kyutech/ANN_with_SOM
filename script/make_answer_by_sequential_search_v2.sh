#!/bin/bash
if [ $# -ne 7 ] ; then
echo "Usage> スクリプト.sh query.ftr <num_k> <dataset> <from> <to> #threads"
echo "1. query.ftr   = query file" 
echo "2. num_k       = k"
echo "3. storage     = INTEL, HDD, GEN4 , ... "
echo "4. dataset     = DISA or DISA_SQRT or DEEP1B or LAION2B"
echo "5. from        = file number of FROM"
echo "6. to          = file number of TO"
echo "7. #threads    = number of threads"
exit 1
fi

qu=$1; shift
nk=$1; shift
st=$1; shift
da=$1; shift
fr=$1; shift
to=$1; shift
nt=$1; shift
pr=make_answer_by_sequential_search_v2

if [ $da != "DISA" ] && [ $da != "DISA_SQRT" ] && [ $da != "DECAF" ] && [ $da != "DECAF_SQRT" ] && [ $da != "DECAF_F_1500" ] && [ $da != "DEEP1B" ] && [ $da != "LAION2B" ] && [ $da != "PUBMED23" ] && [ $da != "MNIST" ] ; then
echo "dataset should be { DISA | DISA_SQRT | DECAF | DECAF_SQRT | DEEP1B | LAION2B | PUBMED23 | MNIST }"
exit 
fi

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
if [ $da == "DISA" ] || [ $da == "DECAF" ] ; then
cflags="$cflags -DDECAF"
elif [ $da == "DECAF_SQRT" ] || [ $da == "DISA_SQRT" ] ; then
cflags="$cflags -DDECAF"
cflags="$cflags -DSQRT_FTR"
elif [ $da == "DECAF_F_1500" ] ; then
cflags="$cflags -DDECAF"
else
cflags="$cflags -D${da}"
fi
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DWITHOUT_FILTERING"
cflags="$cflags -DPARTITION_TYPE_QBP"
cflags="$cflags -DANSWER_WITH_DATA_ID"
cflags="$cflags -DQUERY=\"$qr\""
cflags="$cflags -DNUM_K=$nk"
cflags="$cflags -DPRINTOUT"

echo $cflags >&2

if [ $da = "DEEP1B" ] ; then
prefix=base_
elif [ $da = "LAION2B" ] ; then
prefix=laion2b_
elif [ $da = "PUBMED23" ] ; then
prefix=pubmed23_
elif [ $da = "MNIST" ] ; then
prefix=mnist_
else
prefix=fc6_
fi

range=$(../src/expand_fn.sh "${ds_dir}/${prefix}" ${fr} ${to} ".ftr" 0)
ds=$(../src/expand_fn.sh "${ds_dir}/${prefix}" ${fr} ${to} ".ftr" 1)

for f in $ds ; do
  if [ ! -e $f ]; then
    echo dataset file = $f does not exist
    exit 1
  fi
done

gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/sketch.c $pr_dir/e_time.c $pr_dir/bit_op.c $pr_dir/quick.c -lm -o $pr

if [ $? == 1 ] ; then
echo "compile error!"
exit 1
fi

time ./$pr $ds

