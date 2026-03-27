// v5: このプログラムの初代バージョン（v1, ... , v4 はない）
// SOMをANN索引の一部として用いるときのベクトル量子化器の性能を評価するプログラム
// 
// １．想定しているSOMを利用した索引
//      索引構築時：データをそのBMUの位置に対応するバケットに格納する．
//      検索時：質問のBMUを求めて，その位置に対応するバケットに格納されたデータからNNを求める．
//      精度向上のためには，質問のBMUの周辺のユニットに対応するバケットに格納されたデータも検索対象とする．
// ２．評価方法
//      検索の質問 q とその真の最近傍 NN(q) に対して，それぞれの BMU を求める．
//      それらのBMUの位置が等しい割合を recall_0 とし，その位置の距離がr以内である割合を recall_r とする．
// ３．必要なもの
// (1) SOM ファイル（.som） 
// (2) データセット（.ftr）複数のftrファイルをmain関数の引数で与える．
// (2) 質問例（.ftr）
// (3) 正解情報（.csv）

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <errno.h>
#include <unistd.h>
#include <sys/resource.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "parm.h"
#include "config.h"
#include "ftr.h"
#include "sketch.h"
#include "quick.h"
#include "bit_op.h"
#include "e_time.h"
#include "som_v5.h"

static inline int torus_dist_1d(int a, int b, int size)
{
    int d = abs(a - b);
    return (d < size - d) ? d : (size - d);
}

static inline int grid_dist_L1(grid_t a, grid_t b, int grid_x, int grid_y) {
    int dx = torus_dist_1d(a.x, b.x, grid_x);
    int dy = torus_dist_1d(a.y, b.y, grid_y);
    return dx + dy;
}

static inline int grid_dist_L2(grid_t a, grid_t b, int grid_x, int grid_y) {
    int dx = torus_dist_1d(a.x, b.x, grid_x);
    int dy = torus_dist_1d(a.y, b.y, grid_y);
    return sqrt(dx * dx + dy *dy);
}

static inline int grid_dist_Linf(grid_t a, grid_t b, int grid_x, int grid_y) {
    int dx = torus_dist_1d(a.x, b.x, grid_x);
    int dy = torus_dist_1d(a.y, b.y, grid_y);
    return (dx > dy ? dx : dy);
}

// ユニットの重みベクトルの大きさ（の2乗）
static inline long long ftr_norm(ftr_element_type v[]) {
    long long s = 0;
    for(int i = 0; i < FTR_DIM; i++) { s += (long long)v[i] * (long long)v[i]; }
    return s;
}

// v の大きさを before（元の大きさの2乗） に合わせる
static inline void normalize_ftr(ftr_element_type v[], long long before) {
    long long after = ftr_norm(v);
    double ratio = sqrt((double)before / after);
    for(int i = 0; i < FTR_DIM; i++) { v[i] = lrint(ratio * v[i]); }
}

int main(int argc, char *argv[])
{
	int num_ftr_files = argc - 1;
	char **dataset_ftr_filename = argv + 1;
    char *som_file = SOM_FILE;
	char *qr_file = QUERY_FILE;
	char *an_file = ANSWER_FILE;

    make_bitcnt_tbl(8);

    // 作成済み SOM を読み込む．
    fprintf(stderr, "load som ... ");
//    clock_gettime(CLOCK_METHOD, &tp1);
    som_t *som = new_som(0, 0); // weight と info は割り当てない．
    load_som_weight(som_file, som); // ファイルから読み込むときに，weight は割り当てる．
    new_som_info(som);
    int grid_x, W, grid_y, H;
    grid_x = W = som->grid_x; grid_y = H = som->grid_y;
//    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "grid_x = %d, grid_y = %d\n", grid_x, grid_y);
//    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

/*
    // SOMの重みベクトルを正規化（データセットと同じ大きさ）
    #define TARGET_NORM 100
    fprintf(stderr, "normalize weight vectors of SOM ... ");
    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for
    #endif
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            normalize_ftr(WEIGHT_OF(som, y, x), TARGET_NORM);
        }
    }
    fprintf(stderr, "OK\n");
*/

	fprintf(stderr, "FTR_DIM = %d, PJT_DIM = %d\n", FTR_DIM, PJT_DIM);

    // 質問とその正解情報を準備する．
    int num_qr;
	struct_dataset *ds_query = read_dataset_n(1, &qr_file);
	num_qr = ds_query->num_data;
    printf("read query file (%s) OK. the number of queries = %d: ", qr_file, num_qr);
    answer_type_NN *correct_answer = read_correct_answer_NN(an_file, num_qr);
    printf("read correct answer (%s) OK. ", an_file);
//    use_system("VmSize");

    #ifdef PIVOT_FILE
	char *pivot_file = PIVOT_FILE;
    // スケッチのためのピボットを準備する．
	#if defined(PARTITION_TYPE_QBP)
	pivot_type *pivot = new_pivot(QBP);
	#elif defined(PARTITION_TYPE_PQBP)
	pivot_type *pivot = new_pivot(PQBP);
	#endif
	read_pivot(pivot_file, pivot);
	fprintf(stderr, "read pivot OK\n");

    // SOMユニットの重みのスケッチを求める．
    fprintf(stderr, "compute sketches for SOM weights ... ");
    som->sketch = MALLOC(sizeof(sketch_type) * grid_y * grid_x);
    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for
    #endif
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            #if SOM_DATA_TYPE == DATA_DOUBLE
            SKETCH_OF(som, y, x) = data_to_sketch_double(WEIGHT_OF(som, y, x), pivot);
            #elif SOM_DATA_TYPE == DATA_FLOAT
            SKETCH_OF(som, y, x) = data_to_sketch_float(WEIGHT_OF(som, y, x), pivot);
            #elif SOM_DATA_TYPE == DATA_UINT8
            SKETCH_OF(som, y, x) = data_to_sketch(WEIGHT_OF(som, y, x), pivot);
            #endif
        }
    }
    fprintf(stderr, "OK\n");
    #endif

    // 複数に分かれた特徴データファイル対応の読込の準備（質問の正解のデータに対するBMUを求めるために使用する）
    // あらかじめ全部読み込む（FTR_ON_MAIN_MEMORY）か2次記憶に置いたまま（FTR_ON_SECONDARY_MEMORY）
    #ifdef FTR_ON_MAIN_MEMORY
    struct_dataset *ds_dataset = read_dataset_n(num_ftr_files, dataset_ftr_filename);
    // idx 番目のデータは ds_dataset->ftr_id[idx].ftr 
    #else
    fprintf(stderr, "open ftr files (filename = %s, num_files = %d)\n", dataset_ftr_filename[0], num_ftr_files);
    int block_size = 1; // 連続読込みはしない
    struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, block_size);
    // idx 番目のデータは，get_next_ftr_id_from_multi_ftr(mf, &idx, 0, num_candidates)->ftr
    // ただし，読み込んだもののバッファは，open_multi_ftr で確保した mf->ftr_id なので，このメモリを使いまわししないこと
    #endif

    #define MAX_BMU_DIST 100
    int bmu_dist_count_L1[MAX_BMU_DIST + 1] = {0}; // bmu_dist_count[d] = qr_bmu
    int bmu_dist_count_L2[MAX_BMU_DIST + 1] = {0}; // bmu_dist_count[d] = qr_bmu
    int bmu_dist_count_Linf[MAX_BMU_DIST + 1] = {0}; // bmu_dist_count[d] = qr_bmu

//  printf("#, q, NN, bmu_L1, bmu_L2, bmu_Linf\n");
    for(int q = 0; q < num_qr; q++) {
        // qr_bmu = 質問のBMU
        ftr_element_type *qr_ftr = ds_query->ftr_id[q].ftr; // 質問データ
        #ifdef PIVOT_FILE
        bmu_result_t qr_bmu = select_bmu_by_sketch(som, qr_ftr, pivot);
        #else
        bmu_result_t qr_bmu = select_bmu(som, qr_ftr);
        #endif
        // nn_bmu = 質問のNNのBMU
        int *NN_idx = correct_answer[q].data_num;
        #ifdef FTR_ON_MAIN_MEMORY
        ftr_element_type *nn_ftr = ds_dataset->ftr_id[NN_idx[0]].ftr;
        #else
        ftr_element_type *nn_ftr = get_next_ftr_id_from_multi_ftr(mf, NN_idx, 0, NUM_NN)->ftr;
        #endif
        #ifdef PIVOT_FILE
        bmu_result_t nn_bmu = select_bmu_by_sketch(som, nn_ftr, pivot);
        #else
        bmu_result_t nn_bmu = select_bmu(som, nn_ftr);
        #endif
        int gd1 = grid_dist_L1(qr_bmu.grid, nn_bmu.grid, grid_x, grid_y);
        bmu_dist_count_L1[gd1 > MAX_BMU_DIST ? MAX_BMU_DIST : gd1]++; 
        int gd2 = grid_dist_L2(qr_bmu.grid, nn_bmu.grid, grid_x, grid_y);
        bmu_dist_count_L2[gd2 > MAX_BMU_DIST ? MAX_BMU_DIST : gd2]++; 
        int gdinf = grid_dist_Linf(qr_bmu.grid, nn_bmu.grid, grid_x, grid_y);
        bmu_dist_count_Linf[gdinf > MAX_BMU_DIST ? MAX_BMU_DIST : gdinf]++; 
//      printf("#, q, NN, bmu_L1, bmu_L2, bmu_Linf\n")
//      printf("#, %d, %4d, %4d, %4d, %4d\n", q, (int)sqrt(correct_answer[q].dist[0]), gd1, gd2, gdinf);
//      printf("dist = %d, %d\n", (int)(distance(qr_ftr, nn_ftr, FTR_DIM)), correct_answer[q].dist[0]); getchar();
    }

    int th[5] = { 70, 80, 90, 95, 100 };
    int checked = 0;
    int dsum_L1 = 0;
    int dsum_L2 = 0;
    int dsum_Linf = 0;
    for(int d = 0; d <= MAX_BMU_DIST; d++) {
        dsum_L1 += bmu_dist_count_L1[d];
        dsum_L2 += bmu_dist_count_L2[d];
        dsum_Linf += bmu_dist_count_Linf[d];
        if(d < 5 || dsum_L1 >= num_qr * th[checked] / 100) {
            printf("bmu_dist_count: L1[%2d] = %6d (%6.2lf%%) (%6.2lf%%), L2[%2d] = %6d (%6.2lf%%) (%6.2lf%%), Linf[%2d] = %6d (%6.2lf%%) (%6.2lf%%)\n", 
                d, bmu_dist_count_L1[d], 100.0 * bmu_dist_count_L1[d] / num_qr, 100.0 * dsum_L1 / num_qr,
                d, bmu_dist_count_L2[d], 100.0 * bmu_dist_count_L2[d] / num_qr, 100.0 * dsum_L2 / num_qr,
                d, bmu_dist_count_Linf[d], 100.0 * bmu_dist_count_Linf[d] / num_qr, 100.0 * dsum_Linf / num_qr
            );
            if(d >= 5) checked++;
        }
    }

    #ifdef PIVOT_FILE
    free_pivot(pivot);
    #endif

    return 0;
}
