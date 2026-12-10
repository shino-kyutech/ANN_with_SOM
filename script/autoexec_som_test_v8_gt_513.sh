pivot=NONE.pv
#pivot=sketch_som_w30
#som=/mnt/e/MNIST/som/MNIST_513_10_2_5_2.som
som=/mnt/ssd/MNIST/som/MNIST_sketch_som_w30_g_5_n_6_s_3_k_300_513_medium.som
gtbmu=/mnt/ssd/MNIST/bmu/MNIST_sketch_som_w30_g_5_n_6_s_3_k_300_513_medium_gt_1K.bmu
info=NONE.info
ppm=NONE.ppm
num_input=1000
nk=300
#ns=6
nseeds=4
nt=8
g_stride=5
r_steps=4
mode=0
batch=0

# BMUのGT (正解）を求める．
# スケッチを使わない．=> g_stride = 1 で行う．

#./som_test_v8.sh $ds $fr $to $ni $w1 $w2 $mm $sd $som $inf $inf_o $ppm $heat $pv $enum $k $n $mode $batch $nsort $na $g $s $bmu $bmu_i $nt 

#for gnsk in "5 2 2 10" "5 2 2 8" "5 2 2 6" "5 2 2 4" "5 2 2 2" "5 2 2 1" ; do
#            47.11%     43.4%     37.68%    30.19%    20.14%    12.16%
gnsk="1 2 2 10"
set -- $gnsk
g=$1
n=$2
s=$3
k=$4
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n     1 0 150 20 $g      $s      $gtbmu NONE.bmu $nt

