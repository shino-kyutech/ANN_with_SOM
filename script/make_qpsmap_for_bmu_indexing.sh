#!/bin/bash
param_desc="parameters:
dataset       = PUBMED23, MNIST, ...
som           = som file
sketch pivot  = pivot file for sketch
smap pivot    = pivot file for qpsmap
from          = first of range of ftr files
to            = end of range of ftr files
q_bit         = quantize bit
q_range       = quantize range
use pd        = (0: without, 1: use pd)
num_threads   = number of threads"

../src/parameter_check.sh "$param_desc" "$@"
if [ $? -ne 0 ]; then
    exit 1
fi

# 引数の数が正しい場合、ここから処理を実行
pr=make_qpsmap_for_bmu_indexing

dataset=$1; shift
som=$1; shift		# som のファイル名（拡張子は除く．BMU_BKTファイル名を決めるためだけに使う）
pivot1=$1; shift	# sketch のピボットファイル名（拡張子は除く．BMU_BKTファイル名を決めるためだけに使う）
pivot2=$1; shift    # smap のピボットファイル名（拡張子を除く）
from=$1; shift      # QPSMAP を作成する FTR ファイルの範囲の先頭
to=$1; shift        # QPSMAP を作成する FTR ファイルの範囲の最後
qbit=$1; shift		# QPSMAP の量子化ビット数（1, 2, 3, 4）
qrange=$1; shift	# 量子化の範囲．標準偏差の倍数で指定．±qrange*sigma の範囲を量子化し，それ以外は最大または最小に丸める
use_pd=$1; shift	# PD (Product Decomposition 直積分解（旧：座標分割）を使用するかどうか．PUBMED23では使用（1を指定）LAION2Bでは未使用（0）
nt="$1"; shift		# スレッド数（PUBMED23では，主に8を使用．1のときにはプログラムが未対応の可能性あり）

source ../src/set_directory.sh SSD $dataset

echo pr_dir = $pr_dir
echo ds_dir = $ds_dir
echo pv_dir = $pv_dir
sm_dir="${main}/smap"
echo sm_dir = $sm_dir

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

#set -x

ulimit -Sn 10000
#ulimit -a

range=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 0)

ds=$($pr_dir/expand_fn.sh "${ds_dir}/${prefix}" ${from} ${to} ".ftr" 1)

for ftr in $ds ; do 
    if [ ! -e $ftr ]; then
    echo "dataset file = $ftr does not exist"
    exit 1
    fi
done

p1="$pv_dir/${pivot1}.csv"
if [ ! -e $p1 ]; then
  echo pivot file for 1st filtering = $p1 does not exist.
  exit
fi
w1=$($pr_dir/pivot_property.sh -w $p1)
echo PJT_DIM = $w1
dm=$($pr_dir/pivot_property.sh -d $p1)
echo FTR_DIM = $dm
pt1=$($pr_dir/pivot_property.sh -p $p1)
np1=$($pr_dir/pivot_property.sh -n $p1)
echo partition type of 1st pivot = $pt1, number of partitioned spaces = $np1

p2="$pv_dir/${pivot2}.csv"
if [ ! -e $p2 ]; then
  echo pivot file of qpsmap = $p2 does not exist.
  exit
fi

bkt="${bk_dir}/${som}_${pivot1}_r_${range}.bmtbkt"
if [ ! -e $bkt ]; then
  echo bmu bucket file = $bkt does not exist.
  exit
fi

sm="$sm_dir/${som}_${pivot2}_${range}_${qbit}-bit.sm"

w2=$($pr_dir/pivot_property.sh -w $p2)
echo SMAP_DIM = $w2
d2=$($pr_dir/pivot_property.sh -d $p2)
pt=$($pr_dir/pivot_property.sh -p $p2)
np=$($pr_dir/pivot_property.sh -n $p2)
echo partition type of smap = $pt, number of partitioned spaces = $np

if [ $nt == 1 ] ; then
    cflags="-O3 -Wall -Wno-strict-overflow"
else
    cflags="-O3 -fopenmp -Wall -Wno-strict-overflow"
fi
cflags="$cflags -DNUM_THREADS=$nt"
cflags="$cflags -DMEMORY_LIMIT=115e9"       # MAX_RAM で決めた方がいい 

cflags="$cflags -DCOMPILE_TIME"				# プログラム編集時に利用する parm.h の定義を無効にするスイッチ
cflags="$cflags -D$dataset"
cflags="$cflags -DFTR_DIM=$d2"
cflags="$cflags -DPJT_DIM=$w1"
if [ $w1 -gt 64 ] ; then
cflags="$cflags -DEXPANDED_SKETCH"
elif [ $w1 -gt 32 ] ; then
cflags="$cflags -DWIDE_SKETCH"
else
cflags="$cflags -DNARROW_SKETCH"
fi
cflags="$cflags -DSMAP_DIM=$w2"

cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"

if [ $qbit == 3 ] ; then
    cflags="$cflags -DQUANTIZE_BIT=$qbit"
    cflags="$cflags -DUSE_PACKED_3BIT"
elif [ $qbit == 6 ] ; then
    cflags="$cflags -DQUANTIZE_BIT=3"
    cflags="$cflags -DUSE_PACKED_6BIT"
else
    cflags="$cflags -DQUANTIZE_BIT=$qbit"
    cflags="$cflags -DTINY_IN_CHAR"
fi
cflags="$cflags -DQUANTIZE_RANGE=$qrange"
cflags="$cflags -DPARTITION_TYPE_QBP" # ダミー（これを定義しておかないとコンパイルエラー）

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

cflags="$cflags -DBLOCK_SIZE=100000"

cflags="$cflags -DPIVOT_FILE=\"$p1\""
cflags="$cflags -DBMU_BKT_FILE=\"$bkt\""
cflags="$cflags -DSMAP_PIVOT_FILE=\"$p2\""
cflags="$cflags -DQPSMAP_FILE=\"$sm\""

echo $cflags

lb_list="bit_op ftr e_time sketch smap quick som_v6 rng"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done
echo library = $lb

gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm

if [ $? == 1 ] ; then
exit 1
fi

time ./$pr $ds
