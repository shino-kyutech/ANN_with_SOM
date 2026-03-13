#!/bin/bash
if [ $# -ne 12 ] ; then
echo "Usage> "
echo "1. pivot       = pivot file (wihtout .csv)"
echo "2. from        = file number of FROM"
echo "3. to          = file number of TO"
echo "4. p_start     = first p of score_p"
echo "5. p_end       = last  p of score_p"
echo "6. p_step      = step  p of score_p"
echo "7. p_inf       = 0: without, 1: with score_inf"
echo "8. plus_sd     = 10 * factor of plus_sd, (ex. 6 for 0.6, 5 for 0.5: 0 for without PLUS_SD)"
echo "9. query_file  = query file number, (00 or 90)"
echo "10. #threads    = number of threads"
echo "11. storage    = HDD, INTEL, GEN4"
echo "12. dataset    = DEEP1B (default) or DISA (for YFCC100M)"
exit 1
fi

ulimit -Sn 4000

pivot=$1; shift
from=$1; shift
to=$1; shift
ps=$1; shift
pe=$1; shift
st=$1; shift
sinf=$1; shift
plussd=$1; shift
query=$1; shift
nt="$1"; shift
storage=$1; shift
data=$1; shift

source ../src/set_directory.sh $storage $data

pv="$pv_dir/${pivot}.csv"
if [ ! -e $pv ]; then
  echo pivot file = $pv does not exist.
  exit
fi

wd=$(../src/pivot_property.sh -w $pv)
dm=$(../src/pivot_property.sh -d $pv)
pt=$(../src/pivot_property.sh -p $pv)
np=$(../src/pivot_property.sh -n $pv)

if [ $data == DEEP1B ] ; then
    if [ $from -lt 0 ] ; then
    prefix=learn_00_34_shrinked_
    else
    prefix=base_
    fi
elif [ $data == LAION2B ] ; then
	prefix=laion2b_
elif [ $data == MNIST ] ; then
	prefix=mnist_
elif [ $data == PUBMED23 ] ; then
    prefix=pubmed23_
else
    prefix=fc6_
fi

range=$(../src/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 0)

ds=$(../src/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 1)

if [ $data = LAION2B ] ; then
qr="$qr_dir/laion2b_query_${query}.ftr"
elif [ $data == MNIST ] ; then
qr="$qr_dir/mnist_query_${query}.ftr"
else
qr="$qr_dir/query_${query}.ftr"
fi
if [ ! -e $qr ]; then
  echo query file = $qr does not exist.
  exit
fi

an="$qr_dir/answer_q_${query}_r_${range}.csv"
if [ ! -e $an ]; then
  echo answer file = $an does not exist. Try other file.
  an="$qr_dir/answer_q_${query}_l_${range}.csv"
  if [ ! -e $an ]; then
    echo other answer file = $an also does not exist.
    exit
  fi
fi


if [ $nt == 1 ] ; then
cflags="-O3 -Wall -Wno-strict-overflow"
else
cflags="-O3 -fopenmp -Wall -Wno-strict-overflow"
cflags="$cflags -DNUM_THREADS=$nt"
fi

cflags="$cflags -DCOMPILE_TIME"

if [ $data == "DECAF_SQRT" ] || [ $data == "DISA_SQRT" ] ; then
cflags="$cflags -DDECAF"
cflags="$cflags -DSQRT_FTR"
elif [ $data == "DISA" ] || [ $data == DECAF ] || [ $data == DECAF_F_1500 ] ; then
cflags="$cflags -DDECAF"
else
cflags="$cflags -D${data}"
fi

cflags="$cflags -DFTR_DIM=$dm"
cflags="$cflags -DPJT_DIM=$wd"
if [ $wd -gt 64 ] ; then
cflags="$cflags -DEXPANDED_SKETCH"
elif [ $wd -gt 32 ] ; then
cflags="$cflags -DWIDE_SKETCH"
else
cflags="$cflags -DNARROW_SKETCH"
fi
cflags="$cflags -DFTR_ON_MAIN_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
#cflags="$cflags -DPARTITION_TYPE_QBP"

if [ $pt == 3 ] ; then
cflags="$cflags -DPARTITION_TYPE_PQBP"
cflags="$cflags -DNUM_PART=$np"
else
cflags="$cflags -DPARTITION_TYPE_QBP"
fi

#cflags="$cflags -DFTR_ON=MAIN_MEMORY"
#cflags="$cflags -DFTR_ARRANGEMENT=SORT_BY_SKETCH_AFTER_LOADING"
#cflags="$cflags -DFILTERING_BY=SKETCH_ENUMERATION"

cflags="$cflags -DPIVOT_FILE=\"$pv\""
cflags="$cflags -DQUERY_FILE=\"$qr\""
cflags="$cflags -DANSWER_FILE=\"$an\""
cflags="$cflags -DP_START=$ps"
cflags="$cflags -DP_END=$pe"
cflags="$cflags -DP_STEP=$st"

if [ $sinf == 1 ] ; then
cflags="$cflags -DWITH_SCORE_INF"
fi
if [ $plussd -gt 0 ] ; then
cflags="$cflags -DPLUS_SD=0.${plussd}"
fi

echo $cflags

lb_list="bit_op ftr sketch quick e_time"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done
echo library = $lb
pr=num_k_for_recall_without_bkt
gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm

if [ $? == 1 ] ; then
echo compile error
exit 1
fi

time ./$pr $ds

