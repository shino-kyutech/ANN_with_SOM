// コマンドラインの引数で与えられた複数の特徴データのスケッチを作成してバケットを作成する．
// バケットをファイルに保存しないで，精度（recall）を求める．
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

// バケットファイル（.bkt）を用いないで，バケットを作り，それを用いて，recallのために必要な候補数k'のデータ数に対する割合（k'/n）を求める
int main(int argc, char *argv[])
{
	double p_start = P_START, p_end = P_END, p_step = P_STEP;
	#ifndef WITH_SCORE_INF
	int num_p = (p_end - p_start + 0.005) / p_step + 1;
	double pl[num_p];
    for(int i = 0; i < num_p; i++) {
        pl[i] = p_start + p_step * i;
    }
	#else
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
	#endif

	make_bitcnt_tbl(8);

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

	fprintf(stderr, "PJT_DIM=%d, FTR_DIM = %d\n", PJT_DIM, FTR_DIM);
	#ifndef NARROW_SKETCH
	fprintf(stderr, "this program supports only narrow sketches: w <= 32\n");
	return -1;
	#endif

	char *query_ftr_filename = QUERY_FILE;
	struct_dataset *ds_query = read_dataset_n(1, &query_ftr_filename);
	int num_queries = ds_query->num_data;
	fprintf(stderr, "read query file OK. the number of queries = %d\n", num_queries);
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
	fprintf(stderr, "read pivot OK\n");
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
	for(int i = 0; i < num_data; i++) data_num[i] = i;
	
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
		#else
		data_to_sketch(ftr_id_p->ftr, pivot, sketch[i]);
		#endif
        if(t == 0 && (i + 1) % (num_data / nt / 1000) == 0) fprintf(stderr, "%5.1lf%%\r", (i + 1) * 100.0 / (num_data / nt));
	}
	for(int t = 0; t < dh.num_threads; t++) {
		close_multi_ftr(dh.mf[t]);
	}
	fprintf(stderr, "\nmake sketch DONE.\n");

	fprintf(stderr, "make bucket ... ");
	struct_bucket *bucket = new_bucket(num_data, sketch);
    bucket->sk = sketch;
	fprintf(stderr, "OK\n");

	struct_query_sketch *qs[num_p];
	answer_type *ans[num_p];
	for(int i = 0; i < num_p; i++) {
		qs[i] = MALLOC(sizeof(struct_query_sketch) * num_queries);
		ans[i] = MALLOC(sizeof(answer_type) * num_queries);
	}

	int *bkt = bucket->bkt, *idx = bucket->idx;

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
			if(pl[i] != DBL_MAX) {
				ans[i][q].dist = priority(bucket->sk[correct_answer[q].data_num], &qs[i][q]); // 正解データの priority
			} else {
				ans[i][q].dist = priority_inf(bucket->sk[correct_answer[q].data_num], &qs[i][q]); // 正解データの priority
			}
		}
	}

	struct_que_c2_n *que_pool = NULL;
	fprintf(stderr, "Malloc for que requests (%ld * %d = %ld is required).\n", sizeof(struct_que_c2_n), nt, sizeof(struct_que_c2_n) * nt);
	que_pool = MALLOC(sizeof(struct_que_c2_n) * nt);
	if(que_pool == NULL) {
		fprintf(stderr, "Malloc for que failed\n");
		exit(0);
	}
	use_system("VmSize");

    #ifdef _OPENMP
	#pragma omp parallel for
    #endif
	for(int q = 0; q < num_queries; q++) {
		sketch_type s;
		QUE_c2 qu, qu2;
		#if defined(_OPENMP) && NUM_THREADS > 1
		int t = omp_get_thread_num();
        #else
        int t = 0;
        #endif
		struct_que_c2_n *que = &que_pool[t];

		for(int i = 0; i < num_p; i++) {
			#ifdef ENUM_CHECK // 列挙が優先順位順に行われているかをチェックするときは，define
			dist_type prev_p, curr_p;
			#endif
			int *bd = qs[i][q].bd, *bd_idx = qs[i][q].idx;
			// 列挙の先頭は，質問のスケッチ
			s = qs[i][q].sketch;
			#ifdef ENUM_CHECK
			if(pl[i] != DBL_MAX) {
				prev_p = priority(s, &qs[i][q]);
			} else {
				prev_p = priority_inf(s, &qs[i][q]);
			}
			#endif
			int k = 0;
			for(int j = bkt[s]; j < bkt[s + 1]; j++, k++) {
				if(idx[j] == correct_answer[q].data_num) {
					ans[i][q].data_num = q + 1;
					ans[i][q].dist = k + 1;
					goto END_SEARCH; // 検索終了
				}
			}

			// つぎつぎにスケッチを優先順位順に列挙し，正解のデータ番号が見つかるまで調べる．
			if(pl[i] != DBL_MAX) { // score_1, score_2, score_p
				s = s ^ (1 <<  bd_idx[0]);
				#ifdef ENUM_CHECK
				curr_p = priority(s, &qs[i][q]);
				if(curr_p > ans[i][q].dist) {
					fprintf(stderr, "curr_p (%d) > answer_p (%d)\n", curr_p, ans[i][q].dist);
				}
				if(curr_p < prev_p) {
					fprintf(stderr, "prev_p = %d > curr_p = %d\n", prev_p, curr_p);
				}
				prev_p = curr_p;
				#endif
				for(int j = bkt[s]; j < bkt[s + 1]; j++, k++) {
					if(idx[j] == correct_answer[q].data_num) {
						ans[i][q].data_num = q + 1;
						ans[i][q].dist = k + 1;
						goto END_SEARCH; // 検索終了
					}
				}

				make_empty_que_c2_n(que);

				// enq pattern of 0...10
				qu.cursor = new_que_e2_n(que);
				qu.key = bd[bd_idx[1]];
				que->details[qu.cursor].sk = qs[i][q].sketch ^ (1 << bd_idx[1]);
				que->details[qu.cursor].pt = 1 << 1; // pt = "0...00000010"
				enq_c2_n(&qu, que);		

				while(deq_c2_n(&qu, que)) {
					s = que->details[qu.cursor].sk;
					#ifdef ENUM_CHECK
					curr_p = priority(s, &qs[i][q]);
					if(curr_p > ans[i][q].dist) {
						fprintf(stderr, "curr_p (%d) > answer_p (%d)\n", curr_p, ans[i][q].dist);
					}
					if(curr_p < prev_p) {
						fprintf(stderr, "prev_p = %d > curr_p = %d\n", prev_p, curr_p);
					}
					prev_p = curr_p;
					#endif
					for(int j = bkt[s]; j < bkt[s + 1]; j++, k++) {
						if(idx[j] == correct_answer[q].data_num) {
							ans[i][q].data_num = q + 1;
							ans[i][q].dist = k + 1;
							goto END_SEARCH; // 検索終了
						}
					}

					switch(que->details[qu.cursor].pt & 15) {
						int m;
					case 0: // X0000 -> enq(X0001) and enq(Y10^{m+1}) if X0000 = Y010^m
					case 8: // X1000 -> enq(X1001) and enq(Y10^{m+1}) if X0000 = Y010^m
						m = lsb_pos(que->details[qu.cursor].pt);
						if(m > 0 && m < PJT_DIM - 1 && !(que->details[qu.cursor].pt & (1 << (m + 1)))) {
							// Y010^m -> Y10^{m+1}
							qu2.cursor = new_que_e2_n(que);
							qu2.key = qu.key + bd[bd_idx[m + 1]] - bd[bd_idx[m]];
							que->details[qu2.cursor].sk = (que->details[qu.cursor].sk ^ (1 << bd_idx[m + 1])) ^ (1 << bd_idx[m]);
							que->details[qu2.cursor].pt = que->details[qu.cursor].pt + (1 << m);
							// Y010^m -> Y010^{m-1}1
							qu.key = qu.key + bd[bd_idx[0]];
							que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << bd_idx[0]);
							que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
							enq_c2_n(&qu, que);
							enq_c2_n(&qu2, que);
						} else {
							qu.key = qu.key + bd[bd_idx[0]];
							que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << bd_idx[0]);
							que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
							enq_c2_n(&qu, que);
						}
						break;
					case 4:  // X0100 -> enq(X0101) and enq(X1000)
						// X1000
						qu2.cursor = new_que_e2_n(que);
						qu2.key = qu.key + bd[bd_idx[3]] - bd[bd_idx[2]];
						que->details[qu2.cursor].sk = (que->details[qu.cursor].sk ^ (1 << bd_idx[3])) ^ (1 << bd_idx[2]);
						que->details[qu2.cursor].pt = que->details[qu.cursor].pt + 4;
						// X0101
						qu.key = qu.key + bd[bd_idx[0]];
						que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << bd_idx[0]);
						que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
						enq_c2_n(&qu, que);
						enq_c2_n(&qu2, que);
						break;
					case 1:  // X0001 -> enq(X0010)
					case 5:  // X0101 -> enq(X0110)
					case 9:  // X1001 -> enq(X1010)
					case 13: // X1101 -> enq(X1110) (note that X <> 0, because 0...00 and 0...01 is already processed before while loop)
						qu.key = qu.key + bd[bd_idx[1]] - bd[bd_idx[0]];
						que->details[qu.cursor].sk = (que->details[qu.cursor].sk ^ (1 << bd_idx[1])) ^ (1 << bd_idx[0]);
						que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
						enq_c2_n(&qu, que);
						break;
					case 2:  // X0010 -> enq(X0011) and enq(X0100)
					case 10: // X1010 -> enq(X1011) and enq(X1100)
						// X0100 and X1100
						qu2.cursor = new_que_e2_n(que);
						qu2.key = qu.key +  bd[bd_idx[2]] -  bd[bd_idx[1]];
						que->details[qu2.cursor].sk = (que->details[qu.cursor].sk ^ (1 << bd_idx[2])) ^ (1 << bd_idx[1]);
						que->details[qu2.cursor].pt = que->details[qu.cursor].pt + 2;
						// X0011 and X1011
						qu.key = qu.key + bd[bd_idx[0]];
						que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 <<  bd_idx[0]);
						que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
						enq_c2_n(&qu, que);
						enq_c2_n(&qu2, que);
						break;
					case 6:  // X0110 -> enq(X0111)
					case 12: // X1100 -> enq(X1101)
					case 14: // X1110 -> enq(10111)
						qu.key = qu.key + bd[bd_idx[0]];
						que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 <<  bd_idx[0]);
						que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
						enq_c2_n(&qu, que);
						break;
					case 3:  // X0011
					case 7:  // X0111
					case 11: // X1011
					case 15: // X1111 -> nothing to do
						break;
					}
				}
			} else { // score_inf
				for(int e = 0; e < (1 << PJT_DIM); e++) {
					s ^= 1 << bd_idx[bit_count(e ^ (e + 1)) - 1];
					#ifdef ENUM_CHECK
					curr_p = priority_inf(s, &qs[i][q]);
					if(curr_p > ans[i][q].dist) {
						fprintf(stderr, "curr_p (%d) > answer_p (%d)\n", curr_p, ans[i][q].dist);
					}
					if(curr_p < prev_p) {
						fprintf(stderr, "prev_p = %d > curr_p = %d\n", prev_p, curr_p);
					}
					prev_p = curr_p;
					#endif
					for(int j = bkt[s]; j < bkt[s + 1]; j++, k++) {
						if(idx[j] == correct_answer[q].data_num) {
							ans[i][q].data_num = q + 1;
							ans[i][q].dist = k + 1;
							goto END_SEARCH; // 検索終了
						}
					}
				}

			}
			END_SEARCH:	
//			if(q < 10) {
//				printf("q = %d, key = %d, k = %d\n", q, qu.key, ans[i][q].dist);
//			}
			;
		}
	}

	for(int i = 0; i < num_p; i++) {
		qsort(ans[i], num_queries, sizeof(answer_type), comp_answer);
	}

	int multi_K[num_p][1000];
	for(int i = 0; i < 1000; i++) {
		for(int j = 0; j < num_p; j++) {
			multi_K[j][i] = (int)(ans[j][(int)(num_queries * i / 1000)].dist);
		}
	}

	clock_gettime(CLOCK_METHOD, &tp2);
	printf("%.2lf sec\n", e_time(&tp1, &tp2));

	printf("recall, %1.1lf", pl[0]);
	#ifdef WITH_SCORE_INF
	for(int j = 1; j < num_p - 1; j++) {
		printf(", %1.1lf", pl[j]);
	}
	printf(", DBL_MAX");
	#else
	for(int j = 1; j < num_p; j++) {
		printf(", %1.1lf", pl[j]);
	}
	#endif
	printf(", w , pivot\n");
	for(int i = 500; i <= 990; i += 10) {
		printf("%6d,", i / 10);
		for(int j = 0; j < num_p; j++) {
			int K = multi_K[j][i];
			printf("%1.8lf,", (double)K / num_data * 100);
		}
		printf("%d, %s\n", PJT_DIM, pivot_file);
	}

	return 0;
}