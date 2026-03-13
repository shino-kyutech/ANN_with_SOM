#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "parm.h"
#include "config.h"
#include "ftr.h"
//#include "kNN_search.h"
#include "sketch.h"
#include "bit_op.h"
#include "quick.h"
#include "pivot_selection.h"

int main(int argc, char *argv[])
{
	#ifdef _OPENMP
	#if defined(NUM_THREADS) && NUM_THREADS > 1
	omp_set_num_threads(NUM_THREADS);
	#endif
	int nt = omp_get_max_threads();
	#else
	int nt = 1;
	#endif
	fprintf(stderr, "number of threads = %d\n", nt);
	char *sample_dataset 	= SAMPLE_DATASET;
	#ifdef QBP_ONLY
		char *query_file 		= NULL;
		char *answer_file 		= NULL;
	#else
		char *query_file 		= QUERY_FILE;
		#ifndef EVAL_BY_RANK_SCORE
		char *answer_file 		= ANSWER_FILE;
		#endif
		#ifdef DUAL_SAMPLE_DS
		char *sample_dataset_2 	= SAMPLE_DATASET_2;
		char *answer_file_2 	= ANSWER_FILE_2;
		#endif
	#endif
	char *pivot_file		= PIVOT_FILE;
	#ifdef USING_PRE_ROTATED_PIVOT
	char *pre_rotated_pivot_file = PRE_ROTATED_PIVOT_FILE;
	#endif
	#ifdef SAMPLE_DS_QBP
	char *sample_dataset_QBP = SAMPLE_DS_QBP;
	#else
	char *sample_dataset_QBP = SAMPLE_DATASET;
	#endif
	fprintf(stderr, "SEED = %d, FTR_DIM = %d, PJT_DIM = %d\n", SEED, FTR_DIM, PJT_DIM);
	srandom(SEED);
	#if defined(PARTITION_TYPE_QBP)
	int partition_type = QBP;
	fprintf(stderr, "partition type = QBP\n");
	#elif defined(PARTITION_TYPE_PQBP)
	int partition_type = PQBP;
	fprintf(stderr, "partition type = PQBP\n");
	#elif defined(PARTITION_TYPE_SQBP)
	int partition_type = SQBP;
	fprintf(stderr, "partition type = SQBP\n");
	#elif defined(PARTITION_TYPE_CSQBP)
	int partition_type = CSQBP;
	fprintf(stderr, "partition type = CSQBP\n");
	#else
	#error "PARTITION_TYPE_QBP or PARTITION_TYPE_PQBP or PARTITION_TYPE_SQBP should be defined."
	#endif
	#if defined(DUAL_SAMPLE_DS)
	struct_work_for_pivot_selection *work = new_work_for_pivot_selection(partition_type, sample_dataset, sample_dataset_2, sample_dataset_QBP, query_file, answer_file, answer_file_2);
	#elif defined(EVAL_BY_RANK_SCORE)
	struct_work_for_pivot_selection *work = new_work_for_pivot_selection(partition_type, sample_dataset, sample_dataset_QBP, query_file);
	#else
	struct_work_for_pivot_selection *work = new_work_for_pivot_selection(partition_type, sample_dataset, sample_dataset_QBP, query_file, answer_file);
	#endif

#ifdef QBP_ONLY
xyz=0;
	fprintf(stderr, "select_pivot_QBP ... \n");
	select_pivot_QBP(work, nt);
	fprintf(stderr, "select_pivot_QBP - DONE\n");
	write_pivot(pivot_file, work->pivot);
	fprintf(stderr, "QBP ONLY done\n");
#else
	clock_t start,end;
	time_t s_t, e_t;
	start = clock(); s_t = time(NULL);
//	int sample_size_QBP = SAMPLE_SIZE_QBP;
//	if(work->ds_sample_QBP->num_data < sample_size_QBP) sample_size_QBP = work->ds_sample_QBP->num_data;
//	ftr_sample sample = {sample_size_QBP, (ftr_type *)malloc(sample_size_QBP * sizeof(ftr_type))};
//	get_sample(work->ds_sample_QBP, &sample);
//	fprintf(stderr, "get_sample OK\n");
	#ifdef RANDOM_QBP
		select_pivot_random(work->pivot, work->med, work->ds_sample_QBP);
		fprintf(stderr, "select_pivot_random OK\n");
	#elif defined(USING_PRE_ROTATED_PIVOT)
		int rotation[FTR_DIM];
		read_rotation(pre_rotated_pivot_file, rotation);
		fprintf(stderr, "read pivot with rotation OK. ");
		pre_rotation_dataset(work->ds_sample, rotation);
		pre_rotation_dataset(work->ds_query, rotation);
		for(int i = 0; i < sample_size_QBP; i++) {
			pre_rotation_ftr(sample.ftr[i], rotation);
		}
		for(int q = 0; q < work->ds_query->num_data; q++) {
			pre_rotation_ftr(work->query_sketch[q]->query.ftr, rotation);
		}
		fprintf(stderr, "rotation data and queries OK\n");
	#elif defined(INPUT_PIVOT_FILE)
		read_pivot(INPUT_PIVOT_FILE, work->pivot);
		fprintf(stderr, "Read pivot from %s OK\n", INPUT_PIVOT_FILE);
	#elif !defined(EVAL_BY_RANK_SCORE) // EVAL_BY_RANK_SCOREのときは，workを作成するときに初期設定する
		fprintf(stderr, "select_pivot_QBP ... \n");
		select_pivot_QBP(work, nt);
		fprintf(stderr, "select_pivot_QBP - DONE\n");
	#endif
	#ifdef DISTANCE_PRESERVATION
	fprintf(stderr, "DISTANCE_PRESERVATION: ");
	#endif
	#ifdef TRUNCATE_AT
	fprintf(stderr, "AIR starts: NUM_TRIAL_AIR = %d, TRUNCATE_AT = %d%%, EVAL_MODE = %d", NUM_TRIAL_AIR, TRUNCATE_AT, EVAL_MODE);
	#else
	fprintf(stderr, "AIR starts: NUM_TRIAL_AIR = %d", NUM_TRIAL_AIR);
	#endif
	#ifdef EVAL_BY_RANK_SCORE
	fprintf(stderr, ", EVAL_BY_RANK_SCORE, #QUERY = %d, #DATA = %d", NUM_SAMPLE_QUERIES, NUM_SAMPLE_DATA);
	#endif
	#ifdef HYBRID_REPLACE_FLIP
		fprintf(stderr, ", HYBRID_REPLACE_FLIP");
	#endif
	#ifdef REPLACE_WHOLE
		fprintf(stderr, ", REPLACE_WHOLE, REPLACE_TRIAL = %d\n", REPLACE_TRIAL);
	#else
		#ifdef VAR_FLIP
		fprintf(stderr, ", VAR_FLIP, NUM_FLIPS = %d\n", NUM_FLIPS);
		#else
		fprintf(stderr, ", FIX_FLIP, NUM_FLIPS = %d\n", NUM_FLIPS);
		#endif
	#endif
	#if defined(EVAL_BY_RANK_SCORE)
	optimize_pivot_by_rank_score_AIR(work);
	#elif defined(USING_CORRELATION)
	optimize_pivot_by_correlation_AIR(work);
	#else
	optimize_pivot_by_precision_AIR_flip(work);
	#endif
//	#ifdef PARTITION_TYPE_SQBP
//	for(int j = 0; j < PJT_DIM; j++) {
//		printf("used[%3d] = %3d  ", j, work->pivot->num_used[j]);
//	}
//	printf("\n");
//	#endif
	end = clock(); e_t = time(NULL);
	#ifdef USING_PRE_ROTATED_PIVOT
	write_pivot_with_rotation(pivot_file, work->pivot, rotation);
	#else
	write_pivot(pivot_file, work->pivot);
	#endif
	#ifdef DISTANCE_PRESERVATION
	fprintf(stderr, "DISTANCE_PRESERVATION: ");
	#endif
	#ifdef NUM_TRIAL_QBP
	fprintf(stderr, "TIME, %.2f, %5ld, NUM_TRIAL_QBP, %d\n", (double)(end-start)/CLOCKS_PER_SEC, e_t - s_t, NUM_TRIAL_QBP);
	#else
	fprintf(stderr, "TIME, %.2f, %5ld\n", (double)(end-start)/CLOCKS_PER_SEC, e_t - s_t);
	#endif
	#ifdef NUM_NN
	fprintf(stderr, "NUM_THREADS = %d, NUM_NN = %d\n", NUM_THREADS, NUM_NN);
	#else
	fprintf(stderr, "NUM_THREADS = %d, NUM_NN = %d\n", NUM_THREADS, 1);
	#endif
#endif

	return 0;
}
