// v6: 最終のNN選択の前にスケッチフィルタリングを挿入
//      スケッチフィルタリングによって，質問のBMU候補をGRID-STRIDE法で間引かれたユニットから選ぶ．
//      質問とユニットととの距離により候補を絞り込んでBMUのSEED候補を選ぶ．
//      SEED 候補とその周辺のユニットに格納されているデータとスケッチを用いて，NN候補を選ぶ（とりあえず，NUM_K_FOR_BMU個）
//      NN候補からNNをベクトル距離によって選択する．
// v5: このプログラムの初代バージョン（v1, ... , v4 はない）
// データをSOMを索引の一部として用いたNN検索プログラム
// 
// １．SOMを利用した索引
//     索引構築：データをそのBMUの位置に対応するバケットに格納する．
//     検索：質問のBMUを求めて，その位置に対応するバケットに格納されたデータからNNを求める．
//      精度向上のためには，質問のBMUの周辺のユニットに対応するバケットに格納されたデータも検索対象とする．
// ２．必要なもの
// (1) SOM ファイル（.som） 
// (2) データセット（.ftr）複数のftrファイルをmain関数の引数で与える．
// (3) 質問例（.ftr）
// (4) 正解情報（.csv）
// (5) BMU_BKT ファイル（.bmubkt）SOM のBMUを用いたバケットファイル（オプション）．指定しなければ，このプログラム中で作成する．
/*
somを読込む．
ピボットを読込む．
SOMユニットの重みベクトルのスケッチを求める．
データセットを読込む（ここでは，RAMに全部読み込む）．
BMU_BKT が与えられていれば，読込む（load_bmu_bkt）．
なければ，バッチ型ANN-BMU選択を用いて，全データのBMUを求め（map_dataset），bmu_bktを作る（build_bmu_bkt）．
（あまり時間がかかるようであれば，バケットは事前に作成してファイルに保存したものを使う）
質問と正解を読込む．

検索
	質問のスケッチのBMUを求める．
	ただし，最終の選択の前のSLIDE-REFINEMENTのSEEDを求めるところまで．
	BMU選択のときのSLIDE-REFINEMENTのやり方で，SEEDユニットから初めて，その周辺を訪問．
	（SEEDは複数あるので，マルチスレッドで並列処理する）
*/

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
    som_t *som = new_som(0, 0); // weight と info は割り当てない．
    load_som_weight(som_file, som); // ファイルから読み込むときに，weight は割り当てる．
    new_som_info(som);
    int grid_x, W, grid_y, H;
    grid_x = W = som->grid_x; grid_y = H = som->grid_y;
    fprintf(stderr, "grid_x = %d, grid_y = %d\n", grid_x, grid_y);

	fprintf(stderr, "FTR_DIM = %d, PJT_DIM = %d\n", FTR_DIM, PJT_DIM);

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
    int num_data = ds_dataset->num_data;
    printf("read dataset file (%s ... ) OK. the number of data = %d\n", dataset_ftr_filename[0], ds_dataset->num_data);
    // idx 番目のデータは ds_dataset->ftr_id[idx].ftr 
    #else
    fprintf(stderr, "open ftr files (filename = %s, num_files = %d)\n", dataset_ftr_filename[0], num_ftr_files);
    int block_size = 1; // 連続読込みはしない
    struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, block_size);
    int num_data = mf->num_data;
    // idx 番目のデータは，get_next_ftr_id_from_multi_ftr(mf, &idx, 0, num_candidates)->ftr
    // ただし，読み込んだもののバッファは，open_multi_ftr で確保した mf->ftr_id なので，このメモリを使いまわししないこと
    #endif

    char *sketch_file = SKETCH_FILE;
    sketch_type *sketch = MALLOC(sizeof(sketch_type) * num_data);
    load_sketch(sketch_file, sketch, num_data);

    int *bmu_idx_sorted = MALLOC(sizeof(int) * num_data);
    int *bkt = MALLOC(sizeof(int) * (H * W + 2));

    #ifdef BMU_BKT_FILE
    load_bmu_bkt(BMU_BKT_FILE, num_data, H * W, bmu_idx_sorted, bkt);
    #else
    // データのbmuを求める．
    int *bmu_idx = MALLOC(sizeof(int) * ds_dataset->num_data);
    map_dataset(som, ds_dataset, pivot, bmu_idx);
    // bmuによるバケット表を作成する
    build_bmu_bkt(bmu_idx, ds_dataset->num_data, H * W, bmu_idx_sorted, bkt);
    fprintf(stderr, "build_bmu_bkt OK\n");
    #endif

    // 質問とその正解情報を準備する．
    int num_queries;
	struct_dataset *ds_query = read_dataset_n(1, &qr_file);
	num_queries = ds_query->num_data;
    printf("read query file (%s) OK. the number of queries = %d\n", qr_file, num_queries);
    answer_type_NN *correct_answer = read_correct_answer_NN(an_file, num_queries);
    printf("read correct answer (%s) OK. \n", an_file);

    // フィルタリングやSEED選択で用いる候補を格納する配列を準備する．
    static answer_type *candidates = NULL;
    if(candidates == NULL) candidates = MALLOC(sizeof(answer_type) * NUM_K_FOR_BMU);

    #ifdef SKETCH_FILTERING_BEFORE_FINAL_SELECTION
    static kNN_buffer *knn = NULL;
    if(knn == NULL) knn = new_kNN_buffer(NUM_K_FOR_BMU);
    #endif

    // 各質問のNNを求める
    #ifdef ENABLE_STATS
    SOMStage dummy_schedule = { .epochs = 1, .num_inputs = num_queries, .eta0 = 0, .sigma0 = 0 };
    reset_stats(dummy_schedule, som->grid_x, som->grid_y);
    STATS_RECORD.enable_distance_computation_count = 1;
    #endif

    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    int recall = 0;
    for(int q = 0; q < num_queries; q++) {
        ftr_element_type *qr_ftr = ds_query->ftr_id[q].ftr; // 質問データ
        bmu_result_t dummy = { (grid_t){.x = -1, .y = -1}, .qe = UINT_MAX }; // ここでは，正答率は調べない．（ただし，map_dataset で調べている場合は，注意が必要かも）
        #ifdef SKETCH_FILTERING_BEFORE_FINAL_SELECTION
        struct_query_sketch qs;
        static query_type query = {.query_num = 0, .ftr = NULL};
        query.query_num++;
        query.ftr = qr_ftr;
        set_query_sketch(&qs, &query, pivot);
        #endif

        // スケッチフィルタリングで NUM_K_FOR_BMU 個の候補ユニットを求める．
        select_candidates_by_sketch_filtering(som, qr_ftr, pivot, candidates, dummy);
        // 実距離によって，上位 NUM_SEED_CANDIDATES 個を選ぶ．
        select_seed_candidates(som, qr_ftr, candidates, NUM_K_FOR_BMU, NUM_SEED_CANDIDATES);

        // 各SEED候補とその周辺のユニットのバケットに格納されているデータから priority によって上位 NUM_K_FOR_BMU 個を求める．

        // 重複訪問を避けるために，訪問済みのユニットを記録する準備．
        static visited_t *vtbl = NULL;
        static int tbl_size = 0;
        if(vtbl == NULL) {
            vtbl = new_visited_table(H * W);
            tbl_size = H * W;
        } else if(H * W > tbl_size) {
            free_visited_table(vtbl);
            vtbl = new_visited_table(H * W);
            tbl_size = H * W;
        }
        CLEAR_VISITED(vtbl);

        #ifdef SKETCH_FILTERING_BEFORE_FINAL_SELECTION
            make_empty_kNN_buffer(knn);
            for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
                int idx = candidates[c].data_num;
                if(idx < 0) continue;
                for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                    int j = bmu_idx_sorted[i];
                    dist_type d = priority(sketch[j], &qs);
                    answer_type ans = {.data_num = j, .dist = d};
                    push_kNN_buffer(&ans , knn);
                }
                SET_VISITED(vtbl, idx);
                int cx = IDX_TO_X(som->grid_x, candidates[c].data_num);
                int cy = IDX_TO_Y(som->grid_x, candidates[c].data_num);
                // (cy, cx) の周辺のユニットに対応するバケットに格納されているデータを調べる．
                int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy = -steps; dy <= steps; dy++) {
                    int y = (cy + dy + H) % H; // トーラス対応
                    for(int dx = -steps; dx <= steps; dx++) {
                        if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                        int x = (cx + dx + W) % W; // トーラス対応
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                            int j = bmu_idx_sorted[i];
                            dist_type d = priority(sketch[j], &qs);
                            answer_type ans = {.data_num = j, .dist = d};
                            push_kNN_buffer(&ans , knn);
                        }
                    }
                }
            }
            final_flush_kNN_buffer(knn);

            dist_type min_dist = UINT_MAX;
            int nn = -1;

            for(int c = 0; c < NUM_K_FOR_BMU; c++) {
                int j = knn->buff[c].data_num;
                if(j < 0) continue;
                #ifdef FTR_ON_MAIN_MEMORY
                dist_type d = distance(qr_ftr, ds_dataset->ftr_id[j].ftr, FTR_DIM);
                #else
                ftr_element_type *ftr = get_next_ftr_id_from_multi_ftr(mf, &j, 0, 1)->ftr; 
                dist_type d = distance(qr_ftr, ftr, FTR_DIM);
                #endif
                if(d < min_dist) {
                    min_dist = d;
                    nn = j;
                }
            }
        #else
            dist_type min_dist = UINT_MAX;
            int nn = -1;
            for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
                int idx = candidates[c].data_num;
                if(idx < 0) continue;
                for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                    int j = bmu_idx_sorted[i];
                    #ifdef FTR_ON_MAIN_MEMORY
                    dist_type d = distance(qr_ftr, ds_dataset->ftr_id[j].ftr, FTR_DIM);
                    #else
                    ftr_element_type *ftr = get_next_ftr_id_from_multi_ftr(mf, &j, 0, 1)->ftr; 
                    dist_type d = distance(qr_ftr, ftr, FTR_DIM);
                    #endif
                    if(d < min_dist) {
                        min_dist = d;
                        nn = j;
                    }
                }
                SET_VISITED(vtbl, idx);
                int cx = IDX_TO_X(som->grid_x, candidates[c].data_num);
                int cy = IDX_TO_Y(som->grid_x, candidates[c].data_num);
                // (cy, cx) の周辺のユニットに対応するバケットに格納されているデータからNNを求める．
                int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy = -steps; dy <= steps; dy++) {
                    int y = (cy + dy + H) % H; // トーラス対応
                    for(int dx = -steps; dx <= steps; dx++) {
                        if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                        int x = (cx + dx + W) % W; // トーラス対応
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                            int j = bmu_idx_sorted[i];
                            #ifdef FTR_ON_MAIN_MEMORY
                            dist_type d = distance(qr_ftr, ds_dataset->ftr_id[j].ftr, FTR_DIM);
                            #else
                            ftr_element_type *ftr = get_next_ftr_id_from_multi_ftr(mf, &j, 0, 1)->ftr; 
                            dist_type d = distance(qr_ftr, ftr, FTR_DIM);
                            #endif
                            if(d < min_dist) {
                                min_dist = d;
                                nn = j;
                            }
                        }
                    }
                }
            }
        #endif

        // 求めたNNが正解かどうかを調べる
        if(nn == correct_answer[q].data_num[0] || min_dist == correct_answer[q].dist[0]) {
            recall++;
        }
    }
    clock_gettime(CLOCK_METHOD, &tp2);
    double search_cost = e_time(&tp1, &tp2);
    printf("Recall = %d (%.2lf%%), Cost = %.2lf (%.2lf (ms/q))\n", recall, 100.0 * recall / num_queries, search_cost, 1000.0 * search_cost / num_queries);
    print_stats();

    #ifdef PIVOT_FILE
    free_pivot(pivot);
    #endif
    #ifndef BMU_BKT_FILE
    FREE(bmu_idx, sizeof(int) * num_data);
    #endif
    FREE(bmu_idx_sorted, sizeof(int) * num_data);
    FREE(bkt, sizeof(int) * (H * W + 2));

    #ifdef FTR_ON_MAIN_MEMORY
    free_dataset(ds_dataset);
    #else
    close_multi_ftr(mf);
    #endif

    free_dataset(ds_query);
    free_correct_answer_NN(correct_answer, num_queries);
    free_som(som);

    return 0;
}
