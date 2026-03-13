#!/bin/bash
if [ $# -ne 20 ] ; then
echo "Usage>"
echo "1. TRIAL_QBP  = QBP による候補選択数（NUM_TRIAL_QBP）"
echo "2. TRIAL_AIR  = AIRにおける各ピボット選択の試行回数 (NUM_TRIAL_AIR)"
echo "3. N0         = AIRにおける初期再サンプリングサイズ"
echo "4. TRIAL_LS   = Local Search による候補選択数（NUM_TRIAL_LS）"
echo "5. WIDTH      = スケッチの幅（ビット数）" 
echo "6. NUM_PART   = 空間分割数（QBP -> 1, PQBP -> 2 or more）" 
echo "7. TRUNC_AT   = 評価時の打切り候補数の割合 ％ の10倍"
echo "8. SC_FACTOR  = スコア集計の選外調整パラメータD, 0 -> SCORE_TRUNC"
echo "9. SEED       = 初期設定のSEED"
echo "10. SIZE      = サンプルデータセットのサイズ (half, one_4th, one_9th)"
echo "11. SIZE_2    = サンプルデータセット2のサイズ (half, one_4th, one_9th)"
echo "12. SIZE_QBP  = サンプルデータセット（QBP用）のサイズ (half, one_4th, one_9th)"
echo "13. QSIZE     = サンプルクエリセットのサイズ (1K, 2K, 5K)"
echo "14. NUM_FLIP  = ピボットの中心の座標をフリップする次元数, 0 -> REPLACE_WHOLE"
echo "15. QBP_FROM  = 1: dataset_1, 2: dataset_2"
echo "16. USE_HALF  = 最大再サンプリングサイズがクエリ数の何分の1かを指定(1: 全部, 2: 2分の1)"
echo "17. SCORE_POW = 評価のスコアを集計するときにSCORE_POW乗する"
echo "18. NUM_NN    = 評価するときにNUM_NN近傍も用いる"
echo "19. #THREAD   = スレッド数"
echo "20. T_POWER   = スケジュール調整パラメータ"
exit 1
fi

source ../src/set_directory.sh GEN4 PUBMED23

qbp=$1; shift
air=$1; shift
n0=$1; shift
ls=$1; shift
width=$1; shift
np=$1; shift
trunc=$1; shift
sfact=$1; shift
seed=$1; shift
size=$1; shift
size2=$1; shift
sizeq=$1; shift
qsize=$1; shift
nflip=$1; shift
QBPfrom=$1; shift
uhalf=$1; shift
spow=$1; shift
nn=$1; shift
nt=$1; shift
tp=$1; shift

sd="$ds_dir/learn_2_${size}.ftr"
s2="$ds_dir/learn_${size2}.ftr"
sq="$ds_dir/learn_${sizeq}.ftr"
qr="$qr_dir/query_${qsize}.ftr"
an="$qr_dir/answer_2_q_${qsize}_${size}.csv"
a2="$qr_dir/answer_q_${qsize}_${size2}.csv"

pv="$pv_dir/pivot_FS_R6_FLIP_NEW_Q"${qbp}"_A"${air}"_N0_"${n0}"_L"${ls}"_w"${width}"_n"${np}"_nn"${nn}"_s"${seed}"_k"${trunc}"_d"${size}"_qbp"${sizeq}"_q"${qsize}"_f"${nflip}"_sf"${sfact}"_u"${uhalf}"_p"${spow}".csv"

if [ $nt -eq 1 ] ; then
cflags="-O3 -Wall -Wno-strict-overflow"
cflags="$cflags -DNUM_THREADS=1"
else
cflags="-O3 -fopenmp -Wall -Wno-strict-overflow"
cflags="$cflags -DNUM_THREADS=$nt"
cflags="$cflags -DTRAINING_PARALLEL"
fi
cflags="$cflags -DUSE_HALF=${uhalf}"
cflags="$cflags -DSCORE_P=10"
cflags="$cflags -DSCORE_POW=${spow}"
cflags="$cflags -DFTR_ON_SECONDARY_MEMORY"
cflags="$cflags -DFTR_ARRANGEMENT_ASIS"
cflags="$cflags -DSEQUENTIAL_FILTERING"
cflags="$cflags -DCOMPILE_TIME"
cflags="$cflags -DPUBMED23"
cflags="$cflags -DSAMPLE_DATASET=\"$sd\""
cflags="$cflags -DSAMPLE_DATASET_2=\"$s2\""
cflags="$cflags -DSAMPLE_DS_QBP=\"$sq\""
cflags="$cflags -DQUERY_FILE=\"$qr\""
cflags="$cflags -DANSWER_FILE=\"$an\""
cflags="$cflags -DANSWER_FILE_2=\"$a2\""
cflags="$cflags -DPIVOT_FILE=\"$pv\""
cflags="$cflags -DSEED=$seed"
if [ $np -eq 1 ] ; then
cflags="$cflags -DPARTITION_TYPE_QBP"
cflags="$cflags -DSKETCH_PARTITION=2"
else
cflags="$cflags -DPARTITION_TYPE_PQBP"
cflags="$cflags -DSKETCH_PARTITION=3"
cflags="$cflags -DNUM_PART=$np"
fi
cflags="$cflags -DPJT_DIM=$width"
if [ $width -gt 64 ] ; then
cflags="$cflags -DEXPANDED_SKETCH"
elif [ $width -gt 32 ] ; then
cflags="$cflags -DWIDE_SKETCH"
else
cflags="$cflags -DNARROW_SKETCH"
fi
cflags="$cflags -DNUM_TRIAL_QBP=$qbp"
cflags="$cflags -DSAMPLE_SIZE_QBP=5000"
cflags="$cflags -DSAMPLE_SIZE_RADIUS=1000"
if [ $qbp -eq 0 ] ; then
cflags="$cflags -DRANDOM_QBP"
fi
cflags="$cflags -DUSE_AIR"
if [ $nn -ne 1 ] ; then
cflags="$cflags -DNUM_NN=$nn"
fi
if [ $QBPfrom -eq 2 ] ; then
cflags="$cflags -DQBP_FROM_DATASET_2"
fi
cflags="$cflags -DNUM_TRIAL_AIR=$air"
cflags="$cflags -DNUM_TRIAL_LS=$ls"
cflags="$cflags -DTRUNCATE_AT=$trunc"
cflags="$cflags -DREUSE=10"
cflags="$cflags -DT_POWER=${tp}"
cflags="$cflags -DEVAL_PRECISION=precision_resample_by_sequential_filtering"
cflags="$cflags -DEVAL_BY_SEQUENTIAL_FILTERING"
if [ $nflip -eq 0 ] ; then
cflags="$cflags -DREPLACE_WHOLE -DREPLACE_TRIAL=10"
cflags="$cflags -DNUM_FLIPS=1"
else
cflags="$cflags -DVAR_FLIP"
cflags="$cflags -DNUM_FLIPS=$nflip"
fi
cflags="$cflags -DINTERMEDIATE"
cflags="$cflags -DEVAL_MODE=1"
cflags="$cflags -DN0=${n0}"
cflags="$cflags -DSCORE_FACTOR=${sfact}"
cflags="$cflags -DSCORE_NEW"

while [ "$1" != "" ]
do
  cflags="$cflags -D$1"
  shift
done

echo $cflags

grep "model name" /proc/cpuinfo | tail -1

lb_list="bit_op ftr e_time sketch quick pivot_selection"
lb=""
for l in $lb_list ; do
  lb="$lb $pr_dir/$l.c"
done
echo library = $lb
pr=make_sketch_by_AIR
gcc $cflags $pr_dir/$pr.c $lb -o $pr -lm

if [ $? == 1 ] ; then
exit 1
fi

grep "model name" /proc/cpuinfo | tail -1
#                                              score_1 partition 10*K seed
time ./$pr
