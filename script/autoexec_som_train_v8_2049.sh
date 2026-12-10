#!/bin/bash
#1. dataset        = MNIST, DEEP1B, PUBMED23
#2. num_ftr_filtes = number of ftr files for training (mnist_00, ... , mnist_nn)
#3. w_min          = min weight of mixing data to make synthetic data
#4. w_max          = max weight of mixing data to make synthetic data
#5. seed           = random seed
#6. input_som      = input som file (additional learning), NONE.som -> no input (initial learning)
#7. input_info     = input info file, NONE.info for no info file
#8. schedule       = schedule file name
#9. num_stages     = number of stages to expand
#10. pivot          = pivot file for sketch, NONE.pv -> without ANN BMU selection
#11. num_k          = k (number of candidates by filtering), -k -> REFINE_AT_SKETCH_FILTERING
#12. num_seed       = number of seed candidates for final refinement
#13. g_stride       = 0 or 1 -> no stride (all), 2 or more -> only one od exach grid_stride
#14. r_steps        = number of final refinement steps
#15. mode           = 0 -> map by BMU with or without ANN filtering, 1 -> compare BMU with and without ANN filtering, 2 -> measure TE only
#16. output_som     = output som file, NONE.som -> no output
#17. output_info    = output info file, NONE.info -> no output info
#18. num_thread     = number of threads
#19. halfway        = 0 or 1 -> normal sigma decay, 2 -> sigma decay halfway stop, 3 -> one 3rd ...
#20. normalize      = 0 -> without normalization
ds=MNIST
nf=5
w1=1
w2=5
sd=123
som=NONE.som
info=NONE.info
sc=schedule_base.h
ns=7
pv=sketch_som_w63
nk=300
num_seed=6
gs=5
rs=3
mode=0
outsom=NONE.som
outinfo=NONE.info
nt=8
hw=0
nm=0

#    95\% & GS-BMU&	8&	10&	4&	 & 1.03 \\
#    95\% & SK-BMU&	5&	6&	3&	300 & 0.36 \\
som_dir=/mnt/ssd/MNIST/som
# naive
#./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h $ns NONE.pv 100 2 0 0 0 $som_dir/MNIST_513_base_naive.som NONE.info 8 0 0
# GS-BMU & SK-BMU
#gs=8
#num_seed=10
#rs=4
#pv=NONE.pv
#./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 $pv $nk $num_seed $gs $rs 0 NONE.som NONE.info 8 0 0

ns=9
gs=5
num_seed=6
rs=3
nk=300
pv=sketch_som_w30
nt=8
hw=0
nm=0
som_dir=/mnt/ssd/MNIST/som
outsom=${ds}_${pv}_g_${gs}_n_${num_seed}_s_${rs}_k_${nk}_2049_medium.som
outinfo=NONE.info

./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_medium.h $ns $pv $nk $num_seed $gs $rs 0 $som_dir/$outsom $outinfo 8 0 0

exit

# GS-BMU
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_tiny.h 7 NONE.pv 100 2 10 5 0 NONE.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_tiny.h 7 sketch_som_w30 500 2 5 2 0 NONE.som NONE.info 8 0 0
exit
# GS+SR
#echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 100 6 5 3 1 NONE.som NONE.info 8 0 0
#./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 100 6 5 3 1 NONE.som NONE.info 8 0 0
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 NONE.pv 100 6 5 3 0 $som_dir/MNIST_513_base_base.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 NONE.pv 100 6 5 3 0 $som_dir/MNIST_513_base_base.som NONE.info 8 0 0

# ANN-BMU-1
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 100 2 5 2 1 NONE.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 100 2 5 2 1 NONE.som NONE.info 8 0 0
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 100 2 5 2 0 $som_dir/MNIST_513_base_ann1.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 100 2 5 2 0 $som_dir/MNIST_513_base_ann1.som NONE.info 8 0 0

# ANN-BMU-2
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 150 4 5 2 1 NONE.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 150 4 5 2 1 NONE.som NONE.info 8 0 0
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 150 4 5 2 0 $som_dir/MNIST_513_base_ann2.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 150 4 5 2 0 $som_dir/MNIST_513_base_ann2.som NONE.info 8 0 0

# ANN-BMU-1
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 200 5 5 2 1 NONE.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 200 5 5 2 1 NONE.som NONE.info 8 0 0
echo ./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 200 5 5 2 0 $som_dir/MNIST_513_base_ann3.som NONE.info 8 0 0
./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 sketch_som_w30 200 5 5 2 0 $som_dir/MNIST_513_base_ann3.som NONE.info 8 0 0
