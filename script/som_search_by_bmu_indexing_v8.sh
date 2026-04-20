#!/bin/bash
param_desc="parameters:
dataset     = MNIST, DEEP1B, PUBMED23
from        = first file number of ftr file
to          = last file number of ftr file
ftr_on      = 0 -> on secondary memory, 1 -> on main memory
query       = query file
som         = filename of learned SOM 
pivot       = pivot file (NONE.pv -> BMU without filtering) 
smap_pivot  = pivot file for QPSMAP (NONE.pv -> without using QPSMAP filtering) 
smap_order  = 0 -> as is, 1 -> sorted in bmu_idx order
q_bit       = quantize bit
q_range     = quantize range
plus_half   = plus in recover (PLUS_HALF), or -1 -> use lower bound
use_pd      = 0: without, 1: use pd
p_1st       = 10 * p of D~p for 1st filtering
p_2nd       = 10 * p of D~p for 2nd filtering
enumeration = 0 -> without sketch enumeration, 1 -> with sketch enumeration, 2 -> without sketch enumeration & sketch filtering before final NN selection
num_thread  = number of threads"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行
pr=som_search_by_bmu_indexing_v8

dataset=$1; shift
from=$1; shift
to=$1; shift
ftr_on=$1; shift
query=$1; shift
som=$1; shift
pivot=$1; shift
pivot2=$1; shift
smap_order=$1; shift
qbit=$1; shift		# QPSMAP の量子化ビット数（1, 2, 3, 4, 6）
qrange=$1; shift	# 量子化の範囲．標準偏差の倍数で指定．±qrange*sigma の範囲を量子化し，それ以外は最大または最小に丸める
phalf=$1; shift		# 部分復元距離を計算するときに，量子化値にこの値をプラスして用いる．通常 0.5 
use_pd=$1; shift	# PD (Product Decomposition 直積分解（旧：座標分割）を使用するかどうか．PUBMED23では使用（1を指定）
sp1="$1"; shift		# 1次索引（スケッチ）の部分復元距離関数 D_p の p の10倍（PUBMED23では10）
sp2="$1"; shift		# 2次索引（QPSMAP）の部分復元距離関数 D_p の p の10倍 （PUBMED23では25，本当に25が良かったか要確認）
enum=$1; shift
nthread=$1; shift

source ../src/set_directory.sh SSD $dataset

#pr_dir=/mnt/e/TeamDoubleFiltering-SOM/src
#ds_dir=/mnt/e/MNIST/dataset
#pv_dir=/mnt/u/MNIST/pivot
sm_dir=${main}/smap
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

bkt="${bk_dir}/${som}_${pivot}_r_${range}.bmtbkt"
if [ ! -e $bkt ] ; then
  echo bmu_bkt file = $bkt does not exist.
  exit
fi

sketch="${main}/sk/${pivot}_r_${range}.sk"
if [ ! -e $sketch ] ; then
  echo sketch file = $sketch does not exist.
  exit
fi

if [ $pivot == "NONE.pv" ] ; then
    cflags="$cflags -DPARTITION_TYPE_QBP" # ダミー（これを定義しておかないとコンパイルエラー）
else
    p1="${pv_dir}/${pivot}.csv"
    if [ ! -e $p1 ]; then
        echo pivot file for filtering = $p1 does not exist.
        exit
    fi
    w1=$($pr_dir/pivot_property.sh -w $p1)
    dm=$($pr_dir/pivot_property.sh -d $p1)
    pt1=$($pr_dir/pivot_property.sh -p $p1)
    np1=$($pr_dir/pivot_property.sh -n $p1)
fi

if [ $pivot2 != "NONE.pv" ] ; then
    p2="$pv_dir/${pivot2}.csv"
    if [ ! -e $p2 ]; then
    echo pivot file of qpsmap for 2nd filtering = $p2 does not exist.
    exit
    fi
    w2=$($pr_dir/pivot_property.sh -w $p2)
    d2=$($pr_dir/pivot_property.sh -d $p2)
    pt=$($pr_dir/pivot_property.sh -p $p2)
    np=$($pr_dir/pivot_property.sh -n $p2)

    qqbit=$qbit
    if [ $qbit -eq 6 ] ; then
        if [ $smap_order -eq 0 ] ; then
            sm="$sm_dir/${pivot2}_${range}_3-bit.sm"
        else
            sm="$sm_dir/${som}_${pivot}_${pivot2}_${range}_3-bit.sm"
        fi
        qqbit=3
    else
        if [ $smap_order -eq 0 ] ; then
            sm="$sm_dir/${pivot2}_${range}_${qbit}-bit.sm"
        else
            sm="$sm_dir/${som}_${pivot}_${pivot2}_${range}_${qbit}-bit.sm"
        fi
    fi
    if [ ! -e $sm ] ; then
        echo qpsmap file $sm does not exist.
        exit
    fi
    smap_dim=$($pr_dir/qpsmap_header.sh $sm DIM)
    quantize_bit=$($pr_dir/qpsmap_header.sh $sm BIT)
    if [ $smap_dim -ne $w2 ] ; then
        echo "invalid smap_dim (SMAP_DIM = $w2, DIM in $sm = $smap_dim) "
        exit
    fi

    if [ $quantize_bit -ne $qqbit ] ; then
        echo "invalid quantize_bit (QUANTIZE_BIT = $qqbit, DIM in $sm = $quantize_bit)" 
        exit
    fi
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
cflags="$cflags -DFTR_DIM=$dm"
cflags="$cflags -DPJT_DIM=$w1"
cflags="$cflags -DQUERY_FILE=\"$qr\""
cflags="$cflags -DANSWER_FILE=\"$an\""
cflags="$cflags -DBMU_BKT_FILE=\"$bkt\""
cflags="$cflags -DSKETCH_FILE=\"${sketch}\""
if [ $pivot2 != "NONE.pv" ] ; then
    cflags="$cflags -DSMAP_DIM=$w2"
    cflags="$cflags -DSMAP_PIVOT_FILE=\"$p2\""
    cflags="$cflags -DQPSMAP_FILE=\"$sm\""
    if [ $smap_order -eq 0 ] ; then
        cflags="$cflags -DQPSMAP_ARRANGEMENT_ASIS"
    else
        cflags="$cflags -DQPSMAP_ARRANGEMENT_IN_BMU_IDX_ORDER"
    fi
fi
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
cflags="$cflags -DENABLE_STATS"

if [ $pivot == "NONE.pv" ] ; then
    cflags="$cflags -DPARTITION_TYPE_QBP" # ダミー（これを定義しておかないとコンパイルエラー）
else
    cflags="$cflags -DPJT_DIM=$w1"
    if [ $w1 -gt 64 ] ; then
    cflags="$cflags -DEXPANDED_SKETCH"
    elif [ $w1 -gt 32 ] ; then
    cflags="$cflags -DWIDE_SKETCH"
    else
    cflags="$cflags -DNARROW_SKETCH"
    fi
    if [ $pt1 == 3 ] ; then
        cflags="$cflags -DPARTITION_TYPE_PQBP"
        cflags="$cflags -DNUM_PART=$np1"
    else
        cflags="$cflags -DPARTITION_TYPE_QBP"
    fi
    cflags="$cflags -DPIVOT_FILE=\"$p1\""
    cflags="$cflags -DPRIORITY=1"
    cflags="$cflags -DSCORE_P_1ST=${sp1}"
fi
if [ $pivot2 != "NONE.pv" ] ; then
    if [ $pt == 3 ] ; then
        cflags="$cflags -DSMAP_PARTITION_TYPE_PQBP"
        if [ $use_pd -eq 0 ] ; then
            cflags="$cflags -DSMAP_NUM_PART=$np"
        else
            cflags="$cflags -DSMAP_NUM_PART=1"
            cflags="$cflags -DUSE_PD"
            cflags="$cflags -DIGNORE_MED"
        fi
    else
        cflags="$cflags -DSMAP_PARTITION_TYPE_QBP"
    fi
    if [ $qbit -lt 8 ] ; then
        if [ $qbit == 3 ] ; then
            cflags="$cflags -DQUANTIZE_BIT=$qbit"
            cflags="$cflags -DUSE_PACKED_3BIT"
        elif [ $qbit == 6 ] ; then
            cflags="$cflags -DQUANTIZE_BIT=3"
            cflags="$cflags -DUSE_PACKED_6BIT"
        else
            cflags="$cflags -DQUANTIZE_BIT=$qbit"
    # cflags="$cflags -DUSE_PACKED_4BIT"
        cflags="$cflags -DTINY_IN_CHAR"
        fi	
    else
        if [ $qbit == 600 ] ; then
        cflags="$cflags -DUSE_PACKED_6BIT"
        qbit=332
        fi
        cflags="$cflags -DQUANTIZE_MIXED_MOD3"
        qb0=$(($qbit / 100))
        qb1=$((($qbit - $qb0 * 100) / 10))
        qb2=$(($qbit - $qb0 * 100 - $qb1 * 10))
        if [ $(($qb0 + $qb1 + $qb2)) -ne 8 ] ; then
        echo invalid quantize mixed bits: sum of bits should be 8.
        exit
        fi
        cflags="$cflags -DQUANTIZE_BIT_0=$qb0"
        cflags="$cflags -DQUANTIZE_BIT_1=$qb1"
        cflags="$cflags -DQUANTIZE_BIT_2=$qb2"
        qbmax=$(($qb0 > $qb1 ? $qb0 : $qb1))
        qbmax=$(($qbmax > $qb2 ? $qbmax : $qb2))
        cflags="$cflags -DQUANTIZE_BIT=$qbmax"
        cflags="$cflags -DTINY_IN_CHAR"
    fi

    cflags="$cflags -DQUANTIZE_RANGE=$qrange"
    #if [ $phalf -lt 0 ] ; then
    #cflags="$cflags -DUSE_LOWER_BOUND"
    #else
    cflags="$cflags -DPLUS_HALF=$phalf"
    #fi
    cflags="$cflags -DSCORE_P_2ND=${sp2}"
fi

echo "$cflags" 

#lb_list="bit_op ftr e_time sketch quick som"
if [ $pivot2 != "NONE.pv" ] ; then
lb_list="bit_op ftr e_time sketch smap quick som rng"
else
lb_list="bit_op ftr e_time sketch quick som rng"
fi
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
