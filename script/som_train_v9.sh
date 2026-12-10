#!/bin/bash
param_desc="parameters:
dataset        = MNIST, DEEP1B, PUBMED23
num_ftr_filtes = number of ftr files for training (mnist_00, ... , mnist_nn)
w_min          = min weight of mixing data to make synthetic data
w_max          = max weight of mixing data to make synthetic data
seed           = random seed
input_som      = input som file (additional learning), NONE.som -> no input (initial learning)
input_info     = input info file, NONE.info for no info file
schedule       = schedule file name
num_stages     = number of stages to expand
pivot          = pivot file for sketch, NONE.pv -> without ANN BMU selection
num_k          = k (number of candidates by filtering), -k -> REFINE_AT_SKETCH_FILTERING
num_seed       = number of seed candidates for final refinement
g_stride       = 0 or 1 -> no stride (all), 2 or more -> only one od exach grid_stride
r_steps        = number of final refinement steps
mode           = 0 -> map by BMU with or without ANN filtering, 1 -> compare BMU with and without ANN filtering, 2 -> measure TE only
output_som     = output som file, NONE.som -> no output
output_info    = output info file, NONE.info -> no output info
num_thread     = number of threads
halfway        = 0 or 1 -> normal sigma decay, 2 -> sigma decay halfway stop, 3 -> one 3rd ... 
normalize      = 0 -> without normalization"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行
dataset=$1; shift
num_ftr=$1; shift
w1_min=$1; shift
w1_max=$1; shift
seed=$1; shift
input=$1; shift
info_in=$1; shift
schedule=$1; shift
num_stages=$1; shift
pivot=$1; shift
num_k=$1; shift
num_seed=$1; shift
g_stride=$1; shift
r_steps=$1; shift
mode=$1; shift
output=$1; shift
info_out=$1; shift
num_thread=$1; shift
halfway=$1; shift
normalize=$1; shift

pr=som_train_v9
#dataset=MNIST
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
to=$num_ftr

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

#range=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 0)

ds=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 1)

for ftr in $ds ; do 
    if [ ! -e $ftr ]; then
    echo "dataset file = $ftr does not exist"
    exit 1
    fi
done

link_option="-Wl,--gc-sections"
#gcc -fsanitize=address -g -O1 your_program.c -o your_program
if [ $num_thread == 1 ] ; then
    cflags="-O3 -Wall -Wno-strict-overflow -ffunction-sections -fdata-sections"
#    cflags="$cflags -fsanitize=address -g"
    cflags="$cflags -DPARALLEL_ENUM=0"
    cflags="$cflags -DPARA_ENUM_INF=0"
else
    cflags="-O3 -fopenmp -Wall -Wno-strict-overflow  -ffunction-sections -fdata-sections"
#    cflags="$cflags -fsanitize=address -g"
    cflags="$cflags -DNUM_THREADS=$num_thread"
    if [ $num_thread == 2 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=1"
        cflags="$cflags -DPARA_ENUM_INF=1"
    elif [ $num_thread == 4 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=2"
        cflags="$cflags -DPARA_ENUM_INF=2"
    elif [ $num_thread == 8 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=3"
        cflags="$cflags -DPARA_ENUM_INF=3"
    elif [ $num_thread == 16 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=4"
        cflags="$cflags -DPARA_ENUM_INF=4"
    elif [ $num_thread == 32 ] ; then
        cflags="$cflags -DPARALLEL_ENUM=5"
        cflags="$cflags -DPARA_ENUM_INF=5"
    else
    echo "Number of threads should be 1, 2, 4, 8 or 16."
    exit
    fi
fi

#cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -DMEMORY_LIMIT=676e8"
cflags="$cflags -D${dataset}"
cflags="$cflags -DWITH_TIE_CARE"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
#cflags="$cflags -DPARTITION_TYPE_GHP"
cflags="$cflags -DTRAINING_PHASE"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
cflags="$cflags -DNUM_SAMPLES=${num_train}"
#cflags="$cflags -DSOM_DATA_TYPE=DATA_UINT8"
cflags="$cflags -DSOM_DATA_TYPE=DATA_FLOAT"
#cflags="$cflags -DSOM_DATA_TYPE=DATA_DOUBLE"
#cflags="$cflags -DMAX_GRID_Y=1300"
#cflags="$cflags -DMAX_GRID_X=1300"
if [ $input != NONE.som ] ; then
cflags="$cflags -DINPUT_SOM_FILE=\"$input\""
fi
if [ $info_in != NONE.info ] ; then
cflags="$cflags -DINPUT_SOM_INFO_FILE=\"$info_in\""
fi
cflags="$cflags -DSCHEDULE_FILE=\"$schedule\""
cflags="$cflags -DNUM_STAGES=${num_stages}"
cflags="$cflags -DSEED=${seed}"
cflags="$cflags -DNUM_SEED_CANDIDATES=${num_seed}"
if [ $pivot != NONE ] ; then
    if [ $num_k -lt 0 ] ; then
    cflags="$cflags -DREFINE_AT_SKETCH_FILTERING"
    cflags="$cflags -DNUM_K_FOR_BMU=$((-${num_k}))"
    else
    cflags="$cflags -DNUM_K_FOR_BMU=${num_k}"
    fi
fi
cflags="$cflags -DGRID_STRIDE=${g_stride}"
cflags="$cflags -DREFINEMENT_STEPS=${r_steps}"
#cflags="$cflags -DTOROIDAL_SOM"

cflags="$cflags -DENABLE_STATS"

cflags="$cflags -DW1_MIN=${w1_min}"
cflags="$cflags -DW1_MAX=${w1_max}"
if [ $output != NONE.som ] ; then
cflags="$cflags -DOUTPUT_SOM_FILE=\"$output\""
fi
if [ $info_out != NONE.info ] ; then
cflags="$cflags -DOUTPUT_SOM_INFO_FILE=\"$info_out\""
fi
if [ $mode -eq 1 ] ; then
cflags="$cflags -DREPORT_ANN_BMU"
cflags="$cflags -DMEASURE_TE"
elif [ $mode -eq 2 ] ; then
cflags="$cflags -DMEASURE_TE"
fi
if [ $pivot == NONE.pv ] ; then
	cflags="$cflags -DPARTITION_TYPE_QBP"
fi
if [ $pivot != NONE.pv ] ; then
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
    cflags="$cflags -DNUM_K_FOR_BMU=${num_k}"
    cflags="$cflags -DREFINEMENT_STEPS=${r_steps}"
    cflags="$cflags -DUSE_GS_SR"
fi
if [ $halfway -gt 1 ] ; then
cflags="$cflags -DSIGMA_DECAY_HALFWAY_STOP=${halfway}"
fi
if [ $normalize -ne 0 ] ; then
cflags="$cflags -DNORMALIZE_UNIT_WEIGHTS"
fi

echo $cflags 

lb_list="bit_op ftr e_time sketch quick som rng"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done

#gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm
gcc $cflags $pr_dir/$pr.c $lb $link_option -lm -o $pr.out

if [ $? == 1 ] ; then
exit 1
fi

./$pr.out $ds
