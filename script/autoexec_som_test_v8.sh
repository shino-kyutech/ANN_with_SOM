#!/bin/bash
schedule=base
#pivot=NONE.pv
pivot=sketch_som_w30
#schedule=tiny
#schedule=medium
#schedule=base
som=/mnt/ssd/MNIST/som/MNIST_513_${schedule}_base.som
bmu=/mnt/ssd/MNIST/bmu/gt_513_${schedule}_base.bmu
info=NONE.info
ppm=NONE.ppm
num_input=10000
nk=300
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
#                                                                                   $nk $seeds            $stride $steps
# naive
#./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 0       0       NONE.bmu $bmu $nt
#exit
#./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 0       0       NONE.bmu $bmu 1

#nt=8
#n=8
#s=3
#nk=500
#pivot=NONE.pv
#for g in {2..7} ; do 
#./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $n     1 0 150 20 $g      $s      NONE.bmu $bmu $nt
#done
for gsnk in "5 8 3 500" "8 8 4 100" "8 9 4 100" "8 10 4 100" "10 3 5 150" "10 2 5 50" ; do
set -- $gsnk
g=$1
n=$2
s=$3
k=$4
pivot=NONE.pv
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n     1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done

for gsnk in "5 8 3 500" "5 6 3 300" "5 2 2 150" "5 2 2 50" ; do
set -- $gsnk
g=$1
n=$2
s=$3
k=$4
pivot=sketch_som_w30
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n     1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done
exit

gsnk="1 1 0 500"
set -- $gsnk
g=1
n=1
s=0
pivot=sketch_som_w30

for k in 500 1000 1500 2000 2500 3000 3500 4000 4500 5000 ; do
  ./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot  0 $k $n     1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done
exit


pivot=NONE.pv
for n in {2..5} ; do
for s in {3..5} ; do
for g in {5..10} ; do 
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $n     1 0 150 20 $g      $s      NONE.bmu $bmu $nt
done
done
done

exit


#exit

for nt in 1 8 ; do
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 26     1 0 150 20 2       1       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 26     1 0 150 20 3       1       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 8      1 0 150 20 3       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 10     1 0 150 20 3       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 8      1 0 150 20 4       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 10     1 0 150 20 4       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 8      1 0 150 20 5       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 10     1 0 150 20 5       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 5      1 0 150 20 5       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 5      1 0 150 20 6       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 6      1 0 150 20 7       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 5      1 0 150 20 7       4       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 4      1 0 150 20 8       4       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 4      1 0 150 20 9       4       NONE.bmu $bmu $nt
done
#exit


#gs		rs		v		ns		
#-------------------------
#2		1		9		16		144
#3		1		9		16		144
#3		2		25		5		125
#3		2		25		6		150
#4		2		25		5		125
#4		2		25		6		150
#5		2		25		5		125
#5		2		25		6		150
#5		3		49		3		147
#6		3		49		3		147
#7		3		49		3		147
#7		4		81		2		162
#8		4		81		2		162
#                                                                                   $nk $seeds            $stride $steps
# naive
#./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 0       0       NONE.bmu $bmu $nt
#./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 0       0       NONE.bmu $bmu 1


#exit

for nt in 1 8 ; do
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 16     1 0 150 20 2       1       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 16     1 0 150 20 3       1       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 5      1 0 150 20 3       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 6      1 0 150 20 3       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 5      1 0 150 20 4       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 6      1 0 150 20 4       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 5      1 0 150 20 5       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 6      1 0 150 20 5       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 3      1 0 150 20 5       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 3      1 0 150 20 6       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 3      1 0 150 20 7       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 2      1 0 150 20 7       4       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 2      1 0 150 20 8       4       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 2      1 0 150 20 9       4       NONE.bmu $bmu $nt
done
#exit


#gs		rs		v		ns		
#-------------------------
#2		1		9		9		81
#3		1		9		9		81
#3		2		25		3		75
#3		2		25		4		100
#4		2		25		3		75
#4		2		25		4		100
#5		2		25		3		75
#5		2		25		4		100
#5		3		49		2		98
#6		3		49		2		98
#7		3		49		2		98
#7		4		81		1		81
#8		4		81		1		81
#                                                                                   $nk $seeds            $stride $steps
# naive
#./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 0       0       NONE.bmu $bmu $nt
#./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 0       0       NONE.bmu $bmu 1


for nt in 1 8 ; do
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 2       1       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 9      1 0 150 20 3       1       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 3      1 0 150 20 3       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 4      1 0 150 20 3       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 3      1 0 150 20 4       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 4      1 0 150 20 4       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 3      1 0 150 20 5       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 4      1 0 150 20 5       2       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 2      1 0 150 20 5       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 2      1 0 150 20 6       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 2      1 0 150 20 7       3       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 1      1 0 150 20 7       4       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 1      1 0 150 20 8       4       NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk 1      1 0 150 20 9       4       NONE.bmu $bmu $nt
done
exit

for seeds in 1 2 3 ; do
for stride in 4 5 6 7 8 9 10 11 12 ; do
steps=$(($stride/2))
echo seeds = $seeds, stride = $stride, steps = $steps
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $seeds 1 0 150 20 $stride $steps NONE.bmu $bmu $nt
done
done
#done

exit

for ns in 1 2 3 4 5 6 7 8 9 10 ; do
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 4 2 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 5 2 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 5 3 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 6 2 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 6 3 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 7 2 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 7 3 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 7 4 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 8 2 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 8 3 NONE.bmu $bmu $nt
./som_test_v8.sh MNIST 0 5 $num_input 1 5 0 222 $som $info $info $ppm $ppm $pivot 0 $nk $ns 1 0 150 20 8 4 NONE.bmu $bmu $nt
done
