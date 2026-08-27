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
ds=PUBMED23
nf=23
w1=0
w2=5
sd=123
som=NONE.som
info=NONE.info
sc=schedule_base.h
ns=7
pv=sketch_som_w30
nk=300
num_seed=8
gs=5
rs=3
mode=0
outsom=${ds}_${pv}_g_${gs}_n_${num_seed}_s_g{rs}.som
outinfo=NONE.info
nt=8
hw=0
nm=0

som_dir=/mnt/ssd/PUBMED23/som
# naive
#./som_train_v8.sh MNIST 5 1 5 123 NONE.som NONE.info schedule_base.h 7 NONE.pv 100 2 0 0 0 $som_dir/MNIST_513_base_naive.som NONE.info 8 0 0
# GS-BMU & SK-BMU
gs=8
num_seed=9
rs=4
pv=NONE.pv
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 $pv $nk $num_seed $gs $rs 0 NONE.som NONE.info 8 0 0

gs=5
num_seed=6
rs=3
nk=300
pv=sketch_som_w30
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 $pv $nk $num_seed $gs $rs 0 NONE.som NONE.info 8 0 0

exit

# GS-BMU & SK-BMU
gs=5
num_seed=8
rs=3
pv=NONE.pv
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_tiny.h 7 $pv $nk $num_seed $gs $rs 0 NONE.som NONE.info 8 0 0

gs=5
num_seed=8
rs=3
nk=500
pv=sketch_som_w30
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_tiny.h 7 $pv $nk $num_seed $gs $rs 0 NONE.som NONE.info 8 0 0

exit

# GS-BMU
pv=NONE.pv
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 NONE.pv $nk $num_seed $gs $rs 0 $som_dir/${out_som} NONE.info 8 0 0

# GS-BMU-2
gs=10
num_seed=3
rs=5
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 NONE.pv $nk $num_seed $gs $rs 0 $som_dir/${out_som} NONE.info 8 0 0

# GS-BMU-3
num_seed=2
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 NONE.pv $nk $num_seed $gs $rs 0 $som_dir/${out_som} NONE.info 8 0 0

# SK-BMU
pv=shetch_som_w30
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 NONE.pv $nk $num_seed $gs $rs 0 $som_dir/${out_som} NONE.info 8 0 0

# SK-BMU-2
nk=150
gs=5
num_seed=2
rs=2
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 NONE.pv $nk $num_seed $gs $rs 0 $som_dir/${out_som} NONE.info 8 0 0

# ANN-BMU-3
nk=50
./som_train_v8.sh $ds $nf $w1 $w2 123 NONE.som NONE.info schedule_base.h 7 NONE.pv $nk $num_seed $gs $rs 0 $som_dir/${out_som} NONE.info 8 0 0
