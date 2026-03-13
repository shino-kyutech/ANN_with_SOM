// v10: smap_only/num_k_of_qpsmap_for_recall_by_SF_v2_on_memory.c からの派生
// smap_only ではなく，sketch と共存できるように．
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "parm.h"
#include "config.h"
#include "ftr.h"
#include "bit_op.h"
#include "e_time.h"
#include "sketch.h"
#include "quick.h"
#include "pivot_selection.h"
#include "smap.h"

// v11: v10から派生：D~pに対応させる．（ただし，複数のpには未対応）
// pの指定：10倍したものをマクロ SCORE_P で指定する．SCORE_P 
// 
// PSmapを量子化して用いるときの精度を求める．
// v1との違い(1)：射影距離計算を表計算で高速化．
// v1との違い(2)：D~2に固定．P_START, P_END, P_STEPの指定による複数のD~pに対応していない．
// 射影データは，特徴データから射影して量子化したものは圧縮形式 (tiny_int) ではなくunsigned charで表して全部を主記憶に置く．
// （注意）Deep1Bの各データの射影データはSMAP_DIM=96のときは96バイトとなるので，10億件全体では，96GBとなるので注意が必要（Gamma（64GB）では実行困難）
//        DeCAFに対しては（動作未確認だが），SMAP_DIM=512とすると，全データの1億件の射影データの大きさが512*100M=51.2GBになる．
// 引数1: ftrファイル1
// 引数2: ftrファイル2
// ...
// 以下のものはマクロで定義して与える
// ピボットファイル（csv形式），射影次元（SMAP_DIM），部分空間数（SMAP_NUM_PART）
// PIVOT_FILE = PSMAPのピボットファイル（csv）
// DATASET_FILE = 検索対象のデータ（ftr）
// QUERY_FILE = 質問データ（ftr）
// ANSWER_FILE = 正解情報（csv）
// FTR_DIM（特徴データの次元），SMAP_DIM（SMAP射影の次元），SMAP_NUM_PART（PSMAPの部分空間数）
// QUANTIZE_BIT（量子化ビット数），QUANTIZE_RANGE（量子化の範囲（平均の前後どの範囲を量子化するかを標準偏差を1.0として指定する）
// PLUS_HALF（量子化誤差を減らすための復元時のパラメータ．0.5が適当）
int main(int argc, char *argv[])
{
	int num_ftr_files = argc - 1;
	char **dataset_ftr_filename = argv + 1;
	struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, BLOCK_SIZE);
	int num_data = mf->num_data;
	printf("total number of data = %d\n", num_data);

	char *pivot_file = PIVOT_FILE;
	char *query_ftr_filename = QUERY_FILE;
	char *answer_csv_filename = ANSWER_FILE;
	
	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

	printf("SMAP_DIM = %d, SMAP_NUM_PART = %d: ", SMAP_DIM, SMAP_NUM_PART);
	use_system("VmSize");

	struct_dataset *ds_query = read_dataset_n(1, &query_ftr_filename);
	int num_queries = ds_query->num_data;
	printf("read query file OK. the number of queries = %d: ", num_queries);
	use_system("VmSize");

	smap_pivot_type *pivot = new_smap_pivot(PQBP);
    read_smap_pivot(pivot_file, pivot);
	printf("read pivot OK. ");

	answer_type *correct_answer = read_correct_answer(answer_csv_filename, num_queries);
	printf("read correct answer OK. ");
	use_system("VmSize");
    // correct_answer[q].data_num; // 質問[q]の最近傍のデータ番号
    // correct_answer[q].dist;     // 質問[q]の最近傍の距離

	dist_type *ans = MALLOC(sizeof(dist_type) * num_queries);
    // ans[q] = 質問[q]の正解の射影距離

    // 質問[q]のSMAP射影を求める．
    size_t smap_size = sizeof(smap_element_type) * SMAP_DIM;
    smap_type *q_smap = MALLOC(sizeof(smap_type) * num_queries);
    for(int q = 0; q < num_queries; q++) {
        // 質問[q]のsmap射影像を求める
        q_smap[q] = MALLOC(smap_size);
        psmap(q_smap[q], ds_query->ftr_id[q].ftr, pivot);
    }

    #ifndef QUANTIZE_BIT
    #define QUANTIZE_BIT 2
    #endif
    #ifndef QUANTIZE_RANGE
    #define QUANTIZE_RANGE 1.5
    #endif

    // 量子化のための部分距離の事前調査（各射影次元の平均，標準偏差，量子化の刻み幅）を行う．
    int range = 1 << QUANTIZE_BIT; 
    double ave, stdev, slice[SMAP_DIM], offset[SMAP_DIM];
    for(int j = 0; j < SMAP_DIM; j++) {
        double sum = 0, sum2 = 0;
        for(int q = 0; q < num_queries; q++) {
            smap_element_type x = q_smap[q][j];
            sum += x;
            sum2 += x * x;
        }
        ave = sum / num_queries;
        stdev = sqrt(sum2 / num_queries - ave * ave);
        #ifndef QUANTIZE_MIXED
        slice[j] = stdev * 2 * QUANTIZE_RANGE / range;
        #else
        slice[j] = stdev * 2 * QUANTIZE_RANGE / (j % 2 == 0 ? 4 : range);
        #endif
        offset[j] = ave - QUANTIZE_RANGE * stdev;
        #ifdef QUANTIZE_MEAN
        #ifndef QUANTIZE_MIXED
        offset[j] += slice[j] / 2;
        #else
        if(j % 2 != 0) offset[j] += slice[j] / 2;
        #endif
        #endif
        if(j <= 1) {
            fprintf(stderr, "dim = %d, ave = %.2lf, stdev = %.2lf, slice = %.2lf, offset = %.2lf\n", j, ave, stdev, slice[j], offset[j]);
        }
    }

    #ifndef SCORE_P
    #define SCORE_P 20
    #endif

    // 質問とデータの量子化射影像間の射影距離計算のための表関数を用意する．
    unsigned int (* table)[SMAP_DIM][range] = MALLOC(sizeof(int) * SMAP_DIM * num_queries * range);
//    fprintf(stderr, "set table starts\n");
    for(int q = 0; q < num_queries; q++) {
//        fprintf(stderr, "q = %d\n", q);
        for(int j = 0; j < SMAP_DIM; j++) {
            #ifndef QUANTIZE_MIXED
            for(int k = 0; k < range; k++) 
            #else
            for(int k = 0; k < (j % 2 == 0 ? 4 : range); k++) 
            #endif
            {
                #ifdef PLUS_HALF
                table[q][j][k] = pow(fabs(q_smap[q][j] - ((k + PLUS_HALF) * slice[j] + offset[j])), SCORE_P / 10.0); 
                #else
                table[q][j][k] = pow(fabs(q_smap[q][j] - (k * slice[j] + offset[j])), SCORE_P / 10.0); 
                #endif
            }
        }
    }

    // 検索対象データの量子化射影像のunsigned char表現をすべて求める．
    #define UCHAR_QPSMAP_SIZE (SMAP_DIM * sizeof(unsigned char))
    unsigned char (* uchar_smap)[UCHAR_QPSMAP_SIZE] = MALLOC(UCHAR_QPSMAP_SIZE * num_data);
    printf("allocating all uchar quantized psmaps OK: ");
	use_system("VmSize");
    
	int *data_num = MALLOC(sizeof(int) * num_data);
	for(int i = 0; i < num_data; i++) data_num[i] = i;
    smap_type sm = MALLOC(sizeof(smap_element_type) * SMAP_DIM);

	for(int i = 0; i < num_data; i++) {
		struct_ftr_id *ftr_id_p = get_next_ftr_id_from_multi_ftr(mf, data_num, i, num_data);
		psmap(sm, ftr_id_p->ftr, pivot); // smap 射影像を求める
        psmap2uchar_qpsmap(sm, uchar_smap[i], offset, slice, range);
        if((i + 1) % (num_data / 100) == 0) {
            printf("read %4d%%\r", (i + 1) / (num_data / 100)); fflush(stdout);
        }
	}
    printf("computing all quantized psmaps in uchar OK: ");
	use_system("VmSize");

    // 質問[q]の最近傍との射影距離（score_2）を求める．
    for(int q = 0; q < num_queries; q++) {
        ans[q] = projected_dist_table(table[q], uchar_smap[correct_answer[q].data_num]);
    }
    printf("smap of queries, priorities of correct answers OK: ");
	use_system("VmSize");

    // 各質問の最近傍の射影距離ans[i][q]の順位を求める
    unsigned int *rank;
    int *idx, *less, *equal;
    rank = MALLOC(sizeof(int) * num_queries);
    idx = MALLOC(sizeof(int) * num_queries);
    less = MALLOC(sizeof(int) * num_queries);
    equal = MALLOC(sizeof(int) * num_queries);
    for(int q = 0; q < num_queries; q++) {
        less[q] = equal[q] = 0;
    }

    for(int q = 0; q < num_queries; q++) {
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int j = 0; j < num_data; j++) {
            dist_type nn_dist = ans[q]; // 質問[q]の正解との射影距離（score_p）
            dist_type dist = projected_dist_table(table[q], uchar_smap[j]);
            if(dist < nn_dist) less[q]++;
            if(dist == nn_dist) equal[q]++;
        }
        if(q % (num_queries / 100) == 0) fprintf(stderr, "q = %5d, processed = %6.2lf%%\r", q, (double)q / num_queries * 100);
    }
    fprintf(stderr, "\n");
    for(int q = 0; q < num_queries; q++) {
        rank[q] = less[q] + equal[q] / 2;
        idx[q] = q;
    }
    quick_sort(idx, rank, 0, num_queries - 1);
	int multi_K[1000];
	for(int i = 0; i < 1000; i++) {
        multi_K[i] = (int)(rank[idx[(int)(num_queries * i / 1000)]]);
    }

	printf("recall, %1.1lf", SCORE_P / 10.0);
	printf(", SMAP_DIM, SMAP_NUM_PART, Q_BIT, Q_RANGE, PLUS_HALF, pivot\n");
	for(int i = 500; i <= 990; i += 10) {
		printf("%6d,", i / 10);
        int K = multi_K[i];
        #ifdef PRINT_REAL_NUM_DATA
        printf("%8d,", K);
        #else
        printf("%1.8lf,", (double)K / num_data * 100);
        #endif
		printf("%d, %d, %d, %.2lf, %.2lf, %s\n", SMAP_DIM, SMAP_NUM_PART, QUANTIZE_BIT, QUANTIZE_RANGE, PLUS_HALF, pivot_file);
	}
    clock_gettime(CLOCK_METHOD, &tp2);
    printf("time = %.2lf\n", e_time(&tp1, &tp2));

	return 0;
}
