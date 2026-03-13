#!/bin/bash
if [ $# -ne 17 ] ; then
echo "Usage> som.sh <num_ftr_filtes> <num_train> <num_test> <seed> <#stages> <use_synthetic_or_not> <pivot> <num_k> <output_som_file> <input_som_file> <ppm_file> <compact> <mode> <nt> <w1_min> <w1_max> <refine_by_precise>"
exit 1
fi

nf=$1; shift
bt=$1; shift
nt=$1; shift
sd=$1; shift
ns=$1; shift
sy=$1; shift
pivot=$1; shift
num_k=$1; shift
output=$1; shift
input=$1; shift
ppm=$1; shift
compact=$1; shift
mode=$1; shift
nthread=$1; shift
w1_min=$1; shift
w1_max=$1; shift
refine=$1; shift

pr=som_train_v1

dataset=MNIST
source ../src/set_directory.sh SSD $dataset
#pr_dir=/mnt/u/TeamDoubleFiltering-SOM/src
#ds_dir=/mnt/u/MNIST/dataset
#pv_dir=/mnt/u/MNIST/pivot

echo pr_dir = $pr_dir
echo ds_dir = $ds_dir
echo pv_dir = $pv_dir

#pr_dir=/mnt/u/TeamDoubleFiltering-SOM/src
#ds_dir=/mnt/u/MNIST/dataset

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

tf=$ds_dir/${prefix}06.ftr

if [ ! -e $tf ]; then
    echo "dataset file (for test) = $tf does not exist"
    exit 1
fi

cflags0="$cflags0 -DNUM_THREADS=$nthread"

if [ $nthread == 1 ] ; then
    cflags="-O3 -Wall -Wno-strict-overflow"
    cflags="$cflags -DPARALLEL_ENUM=0"
    cflags="$cflags -DPARA_ENUM_INF=0"
else
    cflags="-O3 -fopenmp -Wall -Wno-strict-overflow"
    cflags="$cflags -DNUM_THREADS=$nthread"
    if [ $nthread == 2 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=1"
        cflags="$cflags -DPARA_ENUM_INF=1"
    elif [ $nthread == 4 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=2"
        cflags="$cflags -DPARA_ENUM_INF=2"
    elif [ $nthread == 8 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=3"
        cflags="$cflags -DPARA_ENUM_INF=3"
    elif [ $nthread == 16 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=4"
        cflags="$cflags -DPARA_ENUM_INF=4"
    elif [ $nthread == 32 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=5"
        cflags="$cflags -DPARA_ENUM_INF=5"
    else
    echo "Number of threads should be 1, 2, 4, 8 or 16."
    exit
    fi
fi

#cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
#cflags="$cflags -DPARTITION_TYPE_GHP"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
cflags="$cflags -DNUM_SAMPLES=${bt}"
cflags="$cflags -DNUM_TEST=${nt}"
cflags="$cflags -DMAX_GRID_Y=300"
cflags="$cflags -DMAX_GRID_X=300"
cflags="$cflags -DSEED=${sd}"
cflags="$cflags -DVARIABLE_RESOLUTION"
cflags="$cflags -DNUM_STAGES=${ns}"
cflags="$cflags -DTOROIDAL_SOM"
cflags="$cflags -DNUM_K_FOR_BMU=${num_k}"

if [ $refine -eq 1 ] ; then
cflags="$cflags -DREFINE_BY_PRECISE_SOM"
fi
if [ $compact -eq 1 ] ; then
cflags="$cflags -DUSE_COMPACT_SOM"
fi

if [ $sy -eq 1 ] ; then
cflags="$cflags -DUSE_SYNTHETIC_DATA_ONLY"
fi
cflags="$cflags -DUSE_PRE_ALLOCATED_FTR_ID"

cflags="$cflags -DW1_MIN=${w1_min}"
cflags="$cflags -DW1_MAX=${w1_max}"

if [ $output != NONE ] ; then
cflags="$cflags -DOUTPUT_SOM_FILE=\"$output\""
fi
if [ $input != NONE ] ; then
cflags="$cflags -DINPUT_SOM_FILE=\"$input\""
fi
if [ $ppm != NONE ] ; then
cflags="$cflags -DOUTPUT_PPM_FILE=\"$ppm\""
fi

if [ $mode -eq 1 ] ; then
cflags="$cflags -DCOMPARE_BMU_METHODS"
fi

if [ $mode -eq 2 ] ; then
cflags="$cflags -DCOMPARE_BMU_METHODS"
#cflags="$cflags -DREFINE_BMU"
fi

if [ $mode -gt 2 ] ; then
cflags="$cflags -DCOMPARE_BMU_METHODS"
#cflags="$cflags -DREFINE_BMU"
cflags="$cflags -DREFINE_STEPS=${mode}"
fi

if [ $mode -lt 0 ] ; then
#cflags="$cflags -DREFINE_BMU"
cflags="$cflags -DREFINE_STEPS=$((-${mode}))"
fi
cflags="$cflags -DUSE_DIST_TABLE"

if [ $pivot == NONE ] ; then
	cflags="$cflags -DPARTITION_TYPE_QBP"
fi
cflags="$cflags -DENABLE_STATS"

if [ $pivot != NONE ] ; then
echo $pv_dir
p1="${pv_dir}/${pivot}.csv"
if [ ! -e $p1 ]; then
  echo pivot file for filtering = $p1 does not exist.
  exit
fi
w1=$($pr_dir/pivot_property.sh -w $p1)
cflags="$cflags -DPJT_DIM=$w1"
echo PJT_DIM = $w1
dm=$($pr_dir/pivot_property.sh -d $p1)
echo FTR_DIM = $dm
cflags="$cflags -DFTR_DIM_ON_PIVOT=$w1"
pt1=$($pr_dir/pivot_property.sh -p $p1)
np1=$($pr_dir/pivot_property.sh -n $p1)
echo partition type of 1st pivot = $pt1, number of partitioned spaces = $np1
if [ $pt1 == 3 ] ; then
	cflags="$cflags -DPARTITION_TYPE_PQBP"
	cflags="$cflags -DNUM_PART=$np1"
else
	cflags="$cflags -DPARTITION_TYPE_QBP"
fi
cflags="$cflags -DPIVOT_FILE=\"$p1\""
cflags="$cflags -DPRIORITY=1"
fi

echo $cflags 

lb_list="bit_op ftr e_time sketch quick som"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm

#gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c $pr_dir/som.c -lm -o $pr
if [ $? == 1 ] ; then
exit 1
fi

./$pr $ds $tf
