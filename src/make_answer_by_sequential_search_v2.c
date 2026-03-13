// v2: 複数のFTRファイルを扱うmethodでまとめ読みで高速化を狙ったバージョン
// 全探索（sequential search)によるk近傍検索をするプログラム
// 外側ループ＝データ
// 内側ループ＝質問
// データごとに複数の質問の検索処理をすることによって，質問あたりのデータ読込コストを低減する．
// ただし，この方法では，個々の質問に対する応答性を改善するわけではない．
// あくまでも，比較のための実験で，実用性は低い．
// 
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <time.h>
#include "config.h"
#include "parm.h" // 実際には実行時に定義して用いるパラメータ
#include "ftr.h"
#include "sketch.h"
#include "e_time.h"
#include <omp.h>

int main(int argc, char *argv[])
{
	int num_ftr_files = argc - 1;
	int num_data;
	#ifndef BLOCK_SIZE
	#define BLOCK_SIZE 200;
	#endif
	int block_size = BLOCK_SIZE;
	char **ds_ftr_filename = argv + 1;

	int num_queries;
	char *query_ftr_filename = QUERY;
	ftr_header_type q_hd;
	file_handle q_fh;
	struct_ftr_id *query_ftr_id;
	answer_type *ans;
	kNN_buffer **buff;
	
	time_t timer1, timer2;

	struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, ds_ftr_filename, block_size);
	num_data = mf->num_data;
	fprintf(stderr, "open multi ftr files OK (total number of data = %d, block_size = %d)\n", num_data, block_size);
	int *data_num = malloc(sizeof(int) * num_data);
    for(int i = 0; i < num_data; i++) { data_num[i] = i; } // 特徴データを元の順序で読み込むためのデータ番号の配列

	if((q_fh = open_ftr_file(query_ftr_filename, &q_hd)) == OPEN_ERROR) {
		fprintf(stderr, "cannot open query ftr file = %s\n", query_ftr_filename);
		return -2;
	}
	num_queries = q_hd.num_data;
	fprintf(stderr, "open query ftr file = %s OK (number of queries = %d)\n", query_ftr_filename, num_queries);
	query_ftr_id = (struct_ftr_id *)malloc(sizeof(struct_ftr_id) * num_queries);
	ans = (answer_type *)malloc(sizeof(answer_type) * num_queries);
	buff = (kNN_buffer **)malloc(sizeof(kNN_buffer *) * num_queries);
	for(int q = 0; q < num_queries; q++) {
		get_ftr_id(q_fh, &q_hd, q, &query_ftr_id[q]); // 初めに全質問をの ftr （特徴ベクトル）と id を読み込む
		buff[q] = new_kNN_buffer(NUM_K);
	}
	CLOSE(q_fh);
	fprintf(stderr, "read all queries OK\n");

	#ifdef _OPENMP
	omp_set_num_threads(NUM_THREADS);
	fprintf(stderr, "Sequential k-NN search starts by query parallel: k = %d, #query = %d, #data = %d, #thread = %d\n", NUM_K, num_queries, num_data, NUM_THREADS); 
	#else
	fprintf(stderr, "Sequential k-NN search starts without parallel: k = %d, #query = %d, #data = %d\n", NUM_K, num_queries, num_data); 
	#endif

	timer1 = time(NULL);

	for(int i = 0; i < num_data; i++) {
		struct_ftr_id *ftr_id_p = get_next_ftr_id_from_multi_ftr(mf, data_num, i, num_data);
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int q = 0; q < num_queries; q++) {
			ans[q].dist = DISTANCE(query_ftr_id[q].ftr, ftr_id_p->ftr, q_hd.data_dim);
			if(ans[q].dist <= buff[q]->k_nearest) {
				#ifdef ANSWER_WITH_DATA_ID
				ans[q].data_id = ftr_id_p->data_id;
				#endif
				ans[q].data_num = i;
				push_kNN_buffer(&ans[q], buff[q]);
			}
		}
        if(((i + 1) % 1000) == 0) fprintf(stderr, "%10d (%5.1lf%%)\r", i + 1, (i + 1) * 100.0 / num_data);
	}
	close_multi_ftr(mf);
	fprintf(stderr, "\n");
	#ifdef _OPENMP
	#pragma omp parallel for
	#endif
	for(int q = 0; q < num_queries; q++) {
		final_flush_kNN_buffer(buff[q]);
	}
	timer2 = time(NULL);
	fprintf(stderr, "\n%.1lf, (sec)\n", difftime(timer2, timer1));
	
	#ifdef PRINTOUT
	printf("\nq_number, q_id, NN[1]_idx, NN[1]_dist, NN[1]_id, ...\n");
	for(int q = 0; q < num_queries; q++) {
		#if defined(DEEP1B) || defined(LAION2B) || defined(PUBMED23)
		printf("%d,%d", q, query_ftr_id[q].data_id);
		for(int j = 0; j < NUM_K; j++) {
			printf(",%d,%d,%d", buff[q]->buff[j].data_num, buff[q]->buff[j].dist, buff[q]->buff[j].data_id);
		}
		#elif defined(DECAF)
		printf("%d,%ld", q, query_ftr_id[q].data_id);
		for(int j = 0; j < NUM_K; j++) {
			printf(",%d,%d,%ld", buff[q]->buff[j].data_num, buff[q]->buff[j].dist, buff[q]->buff[j].data_id);
		}
		#elif defined(MNIST)
		printf("%d,%u", q, query_ftr_id[q].data_id.data_num);
		for(int j = 0; j < NUM_K; j++) {
			printf(",%d,%d,%u", buff[q]->buff[j].data_num, buff[q]->buff[j].dist, buff[q]->buff[j].data_id.data_num);
		}
		#endif
		printf("\n");
	}
	#endif

	return 0;
}
