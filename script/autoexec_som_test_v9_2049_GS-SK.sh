#!/bin/bash
schedule=base
#pivot=NONE.pv
pivot=sketch_som_w30
#schedule=tiny
#schedule=base
#schedule=base
som=/mnt/ssd/MNIST/som/MNIST_sketch_som_w30_g_5_n_8_s_3_k_500_2049_add.som
bmu=/mnt/ssd/MNIST/bmu/MNIST_sketch_som_w30_g_5_n_8_s_3_k_500_2049_add_gt_1M.bmu
info=NONE.info
ppm=NONE.ppm
num_input=10000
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

k=500
nt=1

pivot=sketch_som_w30
#for g in -127 -128 ; do
g=-128
#for s in 1 2 ; do
for n in 10 15 20 25 30 ; do
#n=30
s=1
#for k in {15..20} ; do
#for n in {8..12} ; do
#k=300
for k in 50 60 90 80 90 100 ; do
#for sm in {1..5} ; do
sm=4
nt=8
./som_test_v9.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n $sm 0   1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done
done
#done
exit
