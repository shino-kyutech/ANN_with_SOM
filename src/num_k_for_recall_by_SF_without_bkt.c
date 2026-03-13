// コマンドラインの引数で与えられた複数の特徴データのスケッチを作成する．
// バケットは作成しないで，特徴データのスケッチを操作して精度（recall）を求める．
// 引数1: ftrファイル1
// 引数2: ftrファイル2
// ...
// 以下のものはマクロで定義して与える
// ピボットファイル（csv形式），スケッチ幅（w）
#include <stdio.h>
#include <string.h>
#include "parm.h"
#include "bit_op.h"
#include "config.h"
#include "ftr.h"
//#include "kNN_search.h"
#include "sketch.h"
#include "e_time.h"

// バケットファイル（.bkt）を用いないで，特徴データのスケッチを作り，それを用いて，recallのために必要な候補数k'のデータ数に対する割合（k'/n）を求める
int main(int argc, char *argv[])
{
	double p_start = P_START, p_end = P_END, p_step = P_STEP;
	#if !defined(WITH_SCORE_INF) && !defined(WITH_SCORE_HAMMING)
	int num_p = (p_end - p_start + 0.005) / p_step + 1;
	double pl[num_p];
    for(int i = 0; i < num_p; i++) {
        pl[i] = p_start + p_step * i;
    }
	#elif defined(WITH_SCORE_INF) && !defined(WITH_SCORE_HAMMING)
	int num_p = (p_end - p_start + 0.005) / p_step + 2;
	double pl[num_p];
    for(int i = 0; i < num_p; i++) {
        if(i == num_p - 1) {
            pl[i] = DBL_MAX;
            printf("pl[%d] = DBL_MAX\n", i);
        } else {
            pl[i] = p_start + p_step * i;
            printf("pl[%d] = %10.2lf\n", i, pl[i]);
        }
    }
	#elif !defined(WITH_SCORE_INF) && defined(WITH_SCORE_HAMMING)
	int num_p = (p_end - p_start + 0.005) / p_step + 2;
	double pl[num_p];
    for(int i = 0; i < num_p; i++) {
        if(i == 0) {
            pl[i] = 0;
            printf("pl[%d] = 0\n", i);
        } else {
            pl[i] = p_start + p_step * (i - 1);
            printf("pl[%d] = %10.2lf\n", i, pl[i]);
        }
    }
	#else
	int num_p = (p_end - p_start + 0.005) / p_step + 3;
	double pl[num_p];
    for(int i = 0; i < num_p; i++) {
        if(i == 0) {
            pl[i] = 0;
            printf("pl[%d] = 0\n", i);
        } else if(i == num_p - 1) {
            pl[i] = DBL_MAX;
            printf("pl[%d] = DBL_MAX\n", i);
        } else {
            pl[i] = p_start + p_step * (i - 1);
            printf("pl[%d] = %10.2lf\n", i, pl[i]);
        }
    }
	#endif

	make_bitcnt_tbl(8);

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

	fprintf(stderr, "PJT_DIM=%d, FTR_DIM = %d\n", PJT_DIM, FTR_DIM);
//	#ifndef NARROW_SKETCH
//	fprintf(stderr, "this program supports only narrow sketches: w <= 32\n");
//	return -1;
//	#endif

	char *query_ftr_filename = QUERY_FILE;
	struct_dataset *ds_query = read_dataset_n(1, &query_ftr_filename);
	int num_queries = ds_query->num_data;
	fprintf(stderr, "read query file OK. the number of queries = %d: ", num_queries);
	query_type *qr = MALLOC(sizeof(query_type) * num_queries);
	for(int i = 0; i < num_queries; i++) {
		qr[i] = (query_type) { i, ds_query->ftr_id[i].ftr };
	}

	char *answer_csv_filename = ANSWER_FILE;
	answer_type *correct_answer = read_correct_answer(answer_csv_filename, num_queries);
	fprintf(stderr, "read correct answer OK.\n");

	int num_ftr_files = argc - 1;
	char **dataset_ftr_filename = argv + 1;
	dataset_handle dh;

	#if defined(_OPENMP) && defined(NUM_THREADS)
	dh.num_threads = NUM_THREADS;
	#else
	dh.num_threads = 1;
	#endif

	fprintf(stderr, "FTR is NOT sorted. Arrangement is as is.\n");
	dh.sorted = 0;

	dh.ftr_on = SECONDARY_MEMORY;
	dh.mf = MALLOC(sizeof(struct_multi_ftr *) * dh.num_threads);
	for(int t = 0; t < dh.num_threads; t++) {
		dh.mf[t] = open_multi_ftr(num_ftr_files, dataset_ftr_filename, BLOCK_SIZE);
	}
	dh.ds = NULL;
	int num_data = dh.mf[0]->num_data;
	fprintf(stderr, "total number of data = %d\n", num_data);

	#ifdef _OPENMP
	#if defined(NUM_THREADS) && NUM_THREADS > 1
	int nt = NUM_THREADS;
	omp_set_num_threads(NUM_THREADS);
	#endif
	#else
	int nt = 1;
	#endif

	char *pivot_file = PIVOT_FILE;
	#if defined(PARTITION_TYPE_QBP)
	pivot_type *pivot = new_pivot(QBP);
	#elif defined(PARTITION_TYPE_PQBP)
	pivot_type *pivot = new_pivot(PQBP);
	#elif defined(PARTITION_TYPE_SQBP)
	pivot_type *pivot = new_pivot(SQBP);
	#elif defined(PARTITION_TYPE_CSQBP)
	pivot_type *pivot = new_pivot(SQBP); // 当面 CSQBP は SQBP で対応
	#endif

	#ifndef PRE_ROTATION
	read_pivot(pivot_file, pivot);
	fprintf(stderr, "read pivot OK: partition type = %d\n", pivot->type);
    #ifdef UMBALANCED_PARTITION
    for(int i = 0; i < PJT_DIM; i++) {
        printf("rad[%d] = %d -> ", i, pivot->r[i]);
        pivot->r[i] += (double)pivot->r[i] * UMBALANCED_PARTITION * ((double)(random() % 100) / 50 - 1);
        printf("%d\n", pivot->r[i]);
    }
    #endif
	#else
    int rotation[FTR_DIM];
	read_pivot_with_rotation(pivot_file, pivot, rotation);
	fprintf(stderr, "read pivot with rotation OK\n");
	#endif

	fprintf(stderr, "make sketch of data ... \n");
	sketch_type *sketch = MALLOC(sizeof(sketch_type) * num_data);

    // struct_mnulti_ftr を利用して複数の特徴ファイルからデータを読み込むためにデータ番号のリストを用意する．
	int *data_num = MALLOC(sizeof(int) * num_data);
	for(int i = 0; i < num_data; i++) {data_num[i] = i;}
	
	#if defined(_OPENMP) && NUM_THREADS > 1
	for(int t = 0; t < nt; t++) {
		if(dh.ftr_on == SECONDARY_MEMORY) dh.mf[t]->read_in = 0;
	}
	#pragma omp parallel for
	#else
	if(dh.ftr_on == SECONDARY_MEMORY) dh.mf[0]->read_in = 0;
	#endif
	for(int i = 0; i < num_data; i++) {
		struct_multi_ftr *mf = NULL;
		#if defined(_OPENMP) && NUM_THREADS > 1
		int t = omp_get_thread_num();
		if(dh.ftr_on == SECONDARY_MEMORY) mf = dh.mf[t];
		#else
        int t = 0;
		if(dh.ftr_on == SECONDARY_MEMORY) mf = dh.mf[0];
		#endif

		struct_ftr_id *ftr_id_p = get_next_ftr_id_from_multi_ftr(mf, data_num, i, num_data);
		#ifdef PRE_ROTATION
        pre_rotation_ftr(ftr_id_p->ftr, rotation);
		#endif

		#ifndef EXPANDED_SKETCH
		sketch[i] = data_to_sketch(ftr_id_p->ftr, pivot);
//		printf("sketch[%d] = ", i); print_bin(sketch[i]); printf("\n"); getchar();
		#else
		data_to_sketch(ftr_id_p->ftr, pivot, sketch[i]);
		#endif
        if(t == 0 && (i + 1) % (num_data / nt / 1000) == 0) fprintf(stderr, "%5.1lf%%\r", (i + 1) * 100.0 / (num_data / nt));
	}
	for(int t = 0; t < dh.num_threads; t++) {
		close_multi_ftr(dh.mf[t]);
	}
	fprintf(stderr, "\nmake sketch DONE.\n");

	struct_query_sketch *qs[num_p];
	answer_type *ans[num_p];
	for(int i = 0; i < num_p; i++) {
		qs[i] = MALLOC(sizeof(struct_query_sketch) * num_queries);
		ans[i] = MALLOC(sizeof(answer_type) * num_queries);
	}

	#ifdef PLUS_SD
    // 質問のsketchを求めて，質問データの各射影次元の平均と標準偏差を求める．
    double ave[PJT_DIM], stdev[PJT_DIM];
    for(int i = 0; i < num_p; i++) {
        compute_query_sketch_and_ave_stdev_bd_of_pjt_dim(ave, stdev, num_queries, qs[i], qr, pivot);
    }
	#endif

	for(int q = 0; q < num_queries; q++) {
		for(int i = 0; i < num_p; i++) {
			#ifndef PLUS_SD
			set_query_sketch_p(&qs[i][q], &qr[q], pivot, pl[i]);
			#else
            set_query_sketch_p_plus_sd(ave, stdev, &qs[i][q], pl[i]);
			#endif
			// ans[i][q].dist = 正解データの priority
			if(pl[i] == 0) {
				ans[i][q].dist = hamming(sketch[correct_answer[q].data_num], qs[i][q].sketch);
			} else if(pl[i] == DBL_MAX) {
				ans[i][q].dist = priority_inf(sketch[correct_answer[q].data_num], &qs[i][q]);
			} else {
				ans[i][q].dist = priority(sketch[correct_answer[q].data_num], &qs[i][q]);
			}
		}
	}

	fprintf(stderr, "scanning priorities ... ");
	clock_gettime(CLOCK_METHOD, &tp1);
	#pragma omp parallel for
	for(int q = 0; q < num_queries; q++) {
		// 質問のスケッチの順位 = 正解のpriorityより小さいpriorityを持つデータ数 + 1 を求める
		int t = omp_get_thread_num();
		if(t == 0) {
			fprintf(stderr, "t = %d, q = %4d\r", t, q);
		}
		int k, e;
		dist_type p;
		for(int i = 0; i < num_p; i++) {
			for(int j = k = e = 0; j < num_data; j++) {
				if(pl[i] == 0) {
					p = hamming(sketch[j], qs[i][q].sketch);
				} else if(pl[i] == DBL_MAX) {
					p = priority_inf(sketch[j], &qs[i][q]);
				} else {
					p = priority(sketch[j], &qs[i][q]);
				}
				if(p < ans[i][q].dist) k++;
				if(p == ans[i][q].dist) e++;
				if(t == 0 && j % (num_data / 100) == 0) {
					fprintf(stderr, "t = %d, q = %4d, i = %d, processed = %d%%\r", t, q, i, j / (num_data / 100));
				}
			}
			ans[i][q].dist = k + e / 2;
		}
	}
	clock_gettime(CLOCK_METHOD, &tp2);
	fprintf(stderr, "OK (%.2lf sec)\n", e_time(&tp1, &tp2));

	fprintf(stderr, "qsort answers starts ... ");
	clock_gettime(CLOCK_METHOD, &tp1);
	for(int i = 0; i < num_p; i++) {
		qsort(ans[i], num_queries, sizeof(answer_type), comp_answer);
	}
	clock_gettime(CLOCK_METHOD, &tp2);
	fprintf(stderr, "OK (%.2lf sec)\n", e_time(&tp1, &tp2));

	int multi_K[num_p][1000];
	for(int i = 0; i < 1000; i++) {
		for(int j = 0; j < num_p; j++) {
			multi_K[j][i] = (int)(ans[j][(int)(num_queries * i / 1000)].dist);
		}
	}

	printf("recall, %1.1lf", pl[0]);
	for(int j = 1; j < num_p; j++) {
		if(pl[j] != DBL_MAX) {
			printf(", %1.1lf", pl[j]);
		} else {
			printf(", DBL_MAX");
		}
	}
	printf(", w , pivot\n");
	for(int i = 500; i <= 990; i += 10) {
		printf("%6d,", i / 10);
		for(int j = 0; j < num_p; j++) {
			int K = multi_K[j][i];
//			printf("%1.8lf,", (double)K / num_data * 100);
			printf("%10d,", K);
		}
		printf("%d, %s\n", PJT_DIM, pivot_file);
	}

	return 0;
}