#!/bin/bash
param_desc="parameters:
dataset     = MNIST, DEEP1B, PUBMED23
from        = first file number of ftr file
to          = last file number of ftr file
ftr_on      = 0 -> on secondary memory, 1 -> on main memory
use_bmu_bkt = 0 -> without using saved bmu_bkt, 1 -> using saved bmu_bkt
query       = query file
som         = filename of learned SOM 
pivot       = pivot file (NONE.pv -> BMU without filtering) 
random seed = random seed
enumeration = 0 -> without sketch enumeration, 1 -> with sketch enumeration, 2 -> without sketch enumeration & sketch filtering before final NN selection
num_k       = k (number of candidates by filtering), -k -> REFINE_AT_SKETCH_FILTERING
num_seed    = number of seed candidates for final refinement
batch_size  = size of batch mapping
num_sorts   = number of sorted lists by graycode
num_around  = number of candidates selected from graycode sorted list
g_stride    = 0 or 1 -> no stride (all), 2 or more -> only one od exach grid_stride
r_steps     = number of final refinement steps (-r_steps -> step by step)
num_thread  = number of threads"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行
pr=som_search_by_bmu_indexing_v6

dataset=$1; shift
from=$1; shift
to=$1; shift
ftr_on=$1; shift
use_bkt=$1; shift
query=$1; shift
som=$1; shift
pivot=$1; shift
seed=$1; shift
enum=$1; shift
num_k=$1; shift
num_seed=$1; shift
batch=$1; shift
num_sorts=$1; shift
num_around=$1; shift
g_stride=$1; shift
r_steps=$1; shift
nthread=$1; shift

source ../src/set_directory.sh SSD $dataset

#pr_dir=/mnt/e/TeamDoubleFiltering-SOM/src
#ds_dir=/mnt/e/MNIST/dataset
#pv_dir=/mnt/u/MNIST/pivot

echo pr_dir = $pr_dir
echo ds_dir = $ds_dir
echo pv_dir = $pv_dir

if [ $dataset == "MNIST" ] ; then
	qr_prefix=query_
	prefix=mnist_
elif [ $dataset == "PUBMED23" ] ; then
	qr_prefix=query_
	prefix=pubmed23_
elif [ $dataset == "LAION2B" ] ; then
	qr_prefix=laion2b_query_
	prefix=laion2b_
elif [ $dataset == "DECAF" ] ; then
	qr_prefix=query_
	prefix=fc6_
elif [ $dataset == "DEEP1B" ] ; then
	qr_prefix=query_
	prefix=base_
fi

ulimit -Sn 4000

range=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 0)

ds=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 1)

for ftr in $ds ; do 
    if [ ! -e $ftr ]; then
    echo "dataset file = $ftr does not exist"
    exit 1
    fi
done

qr="$qr_dir/${qr_prefix}${query}.ftr"
if [ ! -e $qr ]; then
  echo query file = $qr does not exist.
  exit
fi

an="$qr_dir/answer_q_${query}_r_${range}.csv"
if [ ! -e $an ]; then
  echo answer file = $an does not exist.
  exit
fi

som_file="${main}/som/${som}.som"
if [ ! -e $som_file ]; then
  echo som file = $som_file does not exist.
  exit
fi

if [ $use_bkt -eq 1 ] ; then
  bkt="${bk_dir}/${som}_${pivot}_r_${range}.bmtbkt"
  if [ ! -e $bkt ] ; then
    echo bmu_bkt file = $bkt does not exist.
    exit
  fi
fi

sketch="${main}/sk/${pivot}_r_${range}.sk"
if [ ! -e $sketch ] ; then
  echo sketch file = $sketch does not exist.
  exit
fi

cc_option="-O3 -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections"
cc_option_mt="-O3 -fopenmp  -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections"
link_option="-Wl,--gc-sections"

#vec_option="-march=native -fopt-info-vec-optimized -fopt-info-vec-missed"

#cc_option_sanitize="$cc_option -fsanitize=undefined"
#cc_option_mt_sanitize="$cc_option_mt -fsanitize=undefined"

if [ $nthread == 1 ] ; then
    cflags=$cc_option

#    cflags="$cflags -fsanitize=address -g"
#    cflags="$cflags -fsanitize=undefined"
    cflags="$cflags -DPARALLEL_ENUM=0"
    cflags="$cflags -DPARA_ENUM_INF=0"
else
    cflags=$cc_option_mt
#    cflags="$cflags $vec_option"
#    cflags=$cc_option_mt_sanitize
    cflags="$cflags -DNUM_THREADS=$nthread"
    cflags="$cflags -DPARALLEL_ENUM=0"
    cflags="$cflags -DPARA_ENUM_INF=0"
#    if [ $nthread == 2 ] ; then
#        cflags="$cflags -DPARALLEL_ENUM=1"
#        cflags="$cflags -DPARA_ENUM_INF=1"
#    elif [ $nthread == 4 ] ; then
#       cflags="$cflags -DPARALLEL_ENUM=2"
#       cflags="$cflags -DPARA_ENUM_INF=2"
#   elif [ $nthread == 8 ] ; then
#       cflags="$cflags -DPARALLEL_ENUM=3"
#        cflags="$cflags -DPARA_ENUM_INF=3"
#    elif [ $nthread == 16 ] ; then
#        cflags="$cflags -DPARALLEL_ENUM=4"
#        cflags="$cflags -DPARA_ENUM_INF=4"
#    elif [ $nthread == 32 ] ; then
#        cflags="$cflags -DPARALLEL_ENUM=5"
#        cflags="$cflags -DPARA_ENUM_INF=5"
#    else
#    echo "Number of threads should be 1, 2, 4, 8 or 16."
#    exit
#   fi
fi

#cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -D${dataset}"
cflags="$cflags -DQUERY_FILE=\"$qr\""
cflags="$cflags -DANSWER_FILE=\"$an\""
if [ $use_bkt -eq 1 ] ; then
cflags="$cflags -DBMU_BKT_FILE=\"$bkt\""
fi
cflags="$cflags -DSKETCH_FILE=\"${sketch}\""
cflags="$cflags -DWITH_TIE_CARE"
if [ $ftr_on -eq 1 ] ; then
cflags="$cflags -DFTR_ON_MAIN_MEMORY"
else
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
fi
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
#cflags="$cflags -DNUM_SAMPLES=${}"
cflags="$cflags -DSOM_DATA_TYPE=DATA_UINT8"
cflags="$cflags -DMAX_GRID_Y=1025"
cflags="$cflags -DMAX_GRID_X=1025"
cflags="$cflags -DSEED=${seed}"
cflags="$cflags -DNUM_SEED_CANDIDATES=${num_seed}"
if [ "$pivot" != "NONE.pv" ] ; then
    if [ $num_k -lt 0 ] ; then
    cflags="$cflags -DREFINE_AT_SKETCH_FILTERING"
    cflags="$cflags -DNUM_K_FOR_BMU=$((-${num_k}))"
    else
    cflags="$cflags -DNUM_K_FOR_BMU=${num_k}"
    fi
fi
if [ $r_steps -lt 0 ] ; then
cflags="$cflags -DREFINE_STEP_BY_STEP"
cflags="$cflags -DREFINEMENT_STEPS=$((-${r_steps}))"
else
cflags="$cflags -DREFINEMENT_STEPS=${r_steps}"
fi
#cflags="$cflags -DVARIABLE_RESOLUTION"
#cflags="$cflags -DNUM_STAGES=${ns}"
#cflags="$cflags -DTOROIDAL_SOM"
cflags="$cflags -DSOM_FILE=\"$som_file\""
if [[ $enum -eq 1 && $pivot != "NONE.pv"  && $batch -eq 0 ]] ; then
cflags="$cflags -DFILTERING_BY_SKETCH_ENUMERATION_C2N"
cflags="$cflags -DENUMERATION_BY_SINGLE_THREAD_ONLY"
elif [ $enum -eq 2 ] ; then
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DSKETCH_FILTERING_BEFORE_FINAL_SELECTION"
else
cflags="$cflags -DSEQUENTIAL_FILTERING"
fi
if [ $batch -gt 1 ] ; then
cflags="$cflags -DBATCH_SIZE=${batch}"
cflags="$cflags -DNUM_SORTS=${num_sorts}"
cflags="$cflags -DNUM_AROUND=${num_around}"
fi
cflags="$cflags -DGRID_STRIDE=${g_stride}"
cflags="$cflags -DENABLE_STATS"

if [ $pivot == "NONE.pv" ] ; then
    cflags="$cflags -DPARTITION_TYPE_QBP" # ダミー（これを定義しておかないとコンパイルエラー）
else
    echo $pv_dir
    p1="${pv_dir}/${pivot}.csv"
    if [ ! -e $p1 ]; then
        echo pivot file for filtering = $p1 does not exist.
        exit
    fi
    w1=$($pr_dir/pivot_property.sh -w $p1)
    cflags="$cflags -DPJT_DIM=$w1"

    if [ $w1 -gt 64 ] ; then
    cflags="$cflags -DEXPANDED_SKETCH"
    elif [ $w1 -gt 32 ] ; then
    cflags="$cflags -DWIDE_SKETCH"
    else
    cflags="$cflags -DNARROW_SKETCH"
    fi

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

echo "$cflags" 

#lb_list="bit_op ftr e_time sketch quick som"
lb_list="bit_op ftr e_time sketch quick som_v5 rng"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

gcc $cflags $pr_dir/$pr.c $lb $link_option -lm -o $pr.out

#gcc $cflags $pr_dir/$pr.c $pr_dir/ftr.c $pr_dir/e_time.c $pr_dir/som.c $pr_dir/sketch.c -lm -o $pr
if [ $? -ne 0 ] ; then
exit 1
fi

./$pr.out $ds
