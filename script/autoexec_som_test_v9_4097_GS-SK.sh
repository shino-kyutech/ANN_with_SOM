#!/bin/bash
schedule=base
pivot=NONE.pv
#pivot=sketch_som_w30
#schedule=tiny
#schedule=base
#schedule=base
som=/mnt/ssd/MNIST/som/MNIST_sketch_som_w30_g_5_n_8_s_3_k_500_4097_add_tiny.som
bmu=/mnt/ssd/MNIST/bmu/MNIST_sketch_som_w30_g_5_n_8_s_3_k_500_4097_add_tiny_gt_100.som
info=NONE.info
ppm=NONE.ppm
num_input=100
nk=500
#ns=6
nseeds=4
nt=8
g_stride=5
r_steps=4
mode=0
batch=0

# gs を大きくする rs はその半分くらいにする．ns は訪問ユニット数が同じくらいになるように調整する．

#rs=1  ->  v = 9
#rs=2  ->  v = 25
#rs=3  ->  v = 49
#rs=4  ->  v = 81

#gs		rs		v		ns		
#-------------------------
#2		1		9		26		244
#3		1		9		26		244
#3		2		25		8		200
#3		2		25		10		250
#4		2		25		8		200
#4		2		25		10		250
#5		2		25		8		200
#5		2		25		10		250
#5		3		49		5		245
#6		3		49		5		245
#7		3		49		5		245
#7		4		81		3		243
#8		4		81		3		243
#                                                                                   $nk $seeds $init_seed $shrink           $stride $steps
# naive
#./som_test_v9.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9     1          0 1 0 150 20 0       0       NONE.bmu $bmu $nt
#exit
#./som_test_v9.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9     1          0 1 0 150 20 0       0       NONE.bmu $bmu 1
if false ; then
pivot=NONE.pv
for gnsk in "-1 12 1 500" "-1 21 1 500" "-1 36 1 500" ; do
set -- $gnsk
g=$1
n=$2
s=$3
k=$4
sm=4
nt=8
./som_test_v9.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n $sm 0   1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done
exit
fi

k=500
nt=1
#                    grid-stride
#                      |  num_k
#                      |   | num_seed
#                      |   |  |  initial_seed_multiplier
#                      |   |  |   | refinement_steps
#                      v   v  v   v  v
# ANN-BMU,  float, 8, -20, 7, 2, 10, 1, 81.9800, 0.2448, 0.2343, 0.0000, 0.0099, 369 (Delta)
# ANN-BMU,  float, 8, -5, 18, 8, 4, 1, 90.5300, 0.2666, 0.2495, 0.0000, 0.0164, 640 (Delta)
# ANN-BMU,  float, 8, -5, 19, 8, 4, 1, 90.9900, 0.2847, 0.2667, 0.0000, 0.0173, 670 (Delta)
# ANN-BMU,  float, 8, -5, 35, 15, 2, 1, 95.6000, 0.3911, 0.3667, 0.0000, 0.0234, 1201 (Delta)
# ANN-BMU,  float, 8, -5, 35, 15, 5, 1, 95.6000, 0.3992, 0.3737, 0.0000, 0.0245, 1201 (Delta)
# ANN-BMU,  float, 8, -5, 35, 15, 7, 1, 95.3000, 0.3885, 0.3636, 0.0000, 0.0238, 1029 (Delta)
pivot=sketch_som_w30
for gkns in "-20 7 2 10" "-5 18 8 4" "-5 35 15 2" ; do
set -- $gkns
g=$1
k=$2
n=$3
sm=$4
s=1
nt=8
./som_test_v9.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n $sm 0   1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done
exit
#for g in -5 -6 -7 ; do
g=-5
#for s in 1 2 ; do
#for n in {2..5} ; do
n=10
s=1
for k in {15..20} ; do
for n in {8..12} ; do
#k=40
#for sm in {1..5} ; do
sm=4
nt=8
./som_test_v9.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n $sm 0   1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done
done
#done
exit
