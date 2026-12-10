#!/bin/bash
param_desc="parameters:
dataset    = MNIST, DEEP1B, PUBMED23
from       = first file number of ftr file
to         = last file number of ftr file
num_test   = number of test data
w_min      = min weight of mixing data to make synthetic data
w_max      = max weight of mixing data to make synthetic data
mix_mode   = 0 -> same label, 1: -> different label, 2: -> any
seed       = random seed
input_som  = filename of learned SOM 
input_info = filename of input som_info (NONE.info -> no input info)
output_info = filename of som info (NONE.info -> no output info)
output_ppm = filename of ppm (NONE.ppm -> no output) 
heatmap    = filename of ppm for heat map (NONE.ppm -> no output)
pivot_file = pivot file (NONE.pv -> BMU without filtering) 
enumeration = 0 -> without sketch enumeration, 1 -> with sketch enumeration
num_k      = k (number of candidates by filtering), -k -> REFINE_AT_SKETCH_FILTERING
num_seed   = number of seed candidates for final refinement
init_seed  = initial seed factor (at the multi-stage GS) (0 -> unused, 1, 2, 3 -> initial_seed_multiplier)
shrink     = 4 -> by quater, other -> by half
mode       = 0 -> map by BMU with or without ANN filtering, 1 -> compare BMU with and without ANN filtering, 2 -> measure TE, 3 -> shuffle som_weight
batch_size = 0 or 1 -> online mapping, 2 or more -> batch mapping
num_sorts   = number of sorted lists by graycode
num_around = number of candidates selected from graycode sorted list
g_stride   = 0 or 1 -> no stride (all), 2 or more -> only one od exach grid_stride
r_steps    = number of final refinement steps (-r_steps -> step by step)
output_bmu = filename of bmu
input_bmu  = filename of bmu
num_thread = number of threads
coverage   = 1 -> MEASURE_COVERAGE"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行

dataset=$1; shift
from=$1; shift
to=$1; shift
num_test=$1; shift
w1_min=$1; shift
w1_max=$1; shift
mix=$1; shift
seed=$1; shift
input=$1; shift
input_info=$1; shift
info=$1; shift
ppm=$1; shift
heatmap=$1; shift
pivot=$1; shift
enum=$1; shift
num_k=$1; shift
num_seed=$1; shift
init_seed=$1; shift
shrink=$1; shift
mode=$1; shift
batch=$1; shift
num_sorts=$1; shift
num_around=$1; shift
g_stride=$1; shift
r_steps=$1; shift
output_bmu=$1; shift
input_bmu=$1; shift
nthread=$1; shift
coverage=$1; shift

pr=som_test_v10.0

source ../src/set_directory.sh SSD $dataset

if [ ! -e $input ] ; then
    echo SOM file = $input does not exist.
    exit
fi
if [ ! -e $input_bmu ] ; then
    echo BMU file = $input_bmu does not exist.
    exit
fi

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

#range=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 0)

ds=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 1)

for ftr in $ds ; do 
    if [ ! -e $ftr ]; then
    echo "dataset file = $ftr does not exist"
    exit 1
    fi
done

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
cflags="$cflags -DMEMORY_LIMIT=676e8"
cflags="$cflags -D${dataset}"
cflags="$cflags -DWITH_TIE_CARE"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DFACTOR_INF=1.05"
cflags="$cflags -DFACTOR_INF2=100"
#cflags="$cflags -DNUM_SAMPLES=${}"
#cflags="$cflags -DSOM_DATA_TYPE=DATA_UINT8"
cflags="$cflags -DSOM_DATA_TYPE=DATA_FLOAT"
cflags="$cflags -DNUM_TEST=${num_test}"
cflags="$cflags -DW1_MIN=${w1_min}"
cflags="$cflags -DW1_MAX=${w1_max}"
cflags="$cflags -DMIX_MODE=${mix}"
cflags="$cflags -DMAX_GRID_Y=1025"
cflags="$cflags -DMAX_GRID_X=1025"
cflags="$cflags -DSEED=${seed}"
cflags="$cflags -DNUM_SEED_CANDIDATES=${num_seed}"
if [ $init_seed -gt 0 ] ; then
cflags="$cflags -DINITIAL_SEED_MULTIPLIER=${init_seed}"
fi
if [ $shrink -eq 4 ] ; then
cflags="$cflags -DSHRINK_BY_QUATER"
fi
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
cflags="$cflags -DINPUT_SOM_FILE=\"$input\""
if [ "${input_info}" != "NONE.info" ] ; then
cflags="$cflags -DINPUT_SOM_INFO_FILE=\"${input_info}\""
fi
if [ "$ppm" != "NONE.ppm" ] ; then
cflags="$cflags -DOUTPUT_PPM_FILE=\"$ppm\""
fi
if [ "$heatmap" != "NONE.ppm" ] ; then
cflags="$cflags -DHEATMAP_PPM_FILE=\"$heatmap\""
fi
if [ "$info" != "NONE.info" ] ; then
cflags="$cflags -DOUTPUT_SOM_INFO_FILE=\"$info\""
fi
if [ $mode -eq 1 ] ; then
cflags="$cflags -DREPORT_ANN_BMU"
cflags="$cflags -DMEASURE_TE"
elif [ $mode -eq 3 ] ; then
cflags="$cflags -DREPORT_ANN_BMU"
cflags="$cflags -DSHUFFLE_WEIGHTS"
elif [ $mode -eq 2 ] ; then
cflags="$cflags -DMEASURE_TE"
fi
cflags="$cflags -DINDIVISUAL_COST"
if [[ $enum -eq 1 && $pivot != "NONE.pv"  && $batch -eq 0 ]] ; then
cflags="$cflags -DFILTERING_BY_SKETCH_ENUMERATION_C2N"
cflags="$cflags -DENUMERATION_BY_SINGLE_THREAD_ONLY"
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

if [ $output_bmu != "NONE.bmu" ] ; then
cflags="$cflags -DOUTPUT_BMU_FILE=\"$output_bmu\""
fi
if [ $input_bmu != "NONE.bmu" ] ; then
cflags="$cflags -DINPUT_BMU_FILE=\"$input_bmu\""
fi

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
if [ $coverage -eq 1 ] ; then
cflags="$cflags -DMEASURE_COVERAGE"
fi

echo "$cflags" 

#lb_list="bit_op ftr e_time sketch quick som"
lb_list="bit_op ftr e_time sketch quick som rng"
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
