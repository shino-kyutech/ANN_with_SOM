// som 関係のマクロ，データ型，関数プロトタイプ

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "sketch.h"
#include "e_time.h"
#include "som.h"

// 実行時統計用
#ifdef ENABLE_STATS
int num_modified_units, num_modified_sketches;  // 学習時に更新されたユニット数，スケッチ数
double sum_qe, sum2_qe;                         // input と bmu の距離と2乗の総和（平均と標準偏差を求めるため）
double sum_qe_compact, sum2_qe_compact;         // compact_som 用
double sum_qe_sketch, sum2_qe_sketch;           // sketch による ANN_BMU 用
int count_dead_units;                           // dead ユニット数
int distance_computation_count = 0;                  // 距離計算回数
int enable_distance_count = 0;                       // 距離計算回数をカウントするかどうかのフラグ
#endif
#ifdef REPORT_ANN_BMU
int bmu_correctly_selected_by_sketch;       // sketch filteringで正しいbmuが選ばれた回数（8近傍補正前）
int bmu_correctly_selected;                 // 正しいbmuが選ばれた回数（補正後も含む）
int true_bmu_correctly_selected_by_sketch;  // sketch filteringで真のbmuが選ばれた回数（8近傍補正前）
int true_bmu_correctly_selected;            // 真のbmuが選ばれた回数（補正後も含む）
int bmu_refined;                            // 8近傍補正で改良された回数（補正しても，正解でない場合も含む）
int bmu_exp, bmu_exp2;                      // 8近傍補正で展開・訪問したユニット数とその2乗の合計（平均と標準偏差を求めるため）
#endif
/*
typedef struct {
    int grid_x;     // SOM の大きさ（幅）
    int grid_y;     // （高さ）
    som_data_t *weight; // 重みベクトル．grid_y * grid_x の大きさで，2次元配列（風）に使用する．
} som_t;
*/
// SOM を初期化する．
som_t *new_som(int grid_x, int grid_y) {
    som_t *som = MALLOC(sizeof(som_t));
    som->grid_x = grid_x; som->grid_y = grid_y;
    som->weight = MALLOC(sizeof(vec_t) * grid_y * grid_x);
    return som;
}

void free_som(som_t *som) {
    FREE(som->weight, sizeof(sizeof(vec_t) * som->grid_y * som->grid_x));
    FREE(som, sizeof(som_t));
}

compact_som_t *new_compact_som(int grid_x, int grid_y) {
    compact_som_t *compact_som = MALLOC(sizeof(compact_som_t));
    compact_som->grid_x = grid_x; compact_som->grid_y = grid_y;
    compact_som->weight = MALLOC(sizeof(compact_vec_t) * grid_y * grid_x);
    return compact_som;
}

void free_compact_som(compact_som_t *compact_som) {
    FREE(compact_som->weight, sizeof(compact_vec_t) * compact_som->grid_y * compact_som->grid_x);
    FREE(compact_som, sizeof(compact_som_t));
}
/*
typedef struct {
    grid_t grid;            // ノードの格子座標（現状では不要だが，将来のため）
    int selected;           // BMU として選択された回数
    int label_count[10];    // BMU として選択した入力のラベルカウンター
    int unknown_count;      // 未知ラベルカウンター 
    double sum_qe;          // QE の合計
    double sum2_qe;         // QE の2乗和
} som_info_t;
*/
// som_info を初期化する．
som_info_t *new_som_info(int grid_x, int grid_y) {
    const int H = grid_y;
    const int W = grid_x;
    som_info_t *som_info = MALLOC(sizeof(som_info_t) * H * W);
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            som_info->selected = 0;
            for(int label = 0; label < 10; label++) {
                som_info->label_count[label] = 0;
            }
            som_info->unknown_count = 0;
            som_info->sum_qe = 0;
            som_info->sum2_qe = 0;
        }
    }
    return som_info;
}

void reset_som_info(som_info_t *som_info, int grid_x, int grid_y) {
    const int H = grid_y;
    const int W = grid_x;
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            som_info->selected = 0;
            for(int label = 0; label < 10; label++) {
                som_info->label_count[label] = 0;
            }
            som_info->unknown_count = 0;
            som_info->sum_qe = 0;
            som_info->sum2_qe = 0;
        }
    }
}

void free_som_info(som_info_t *som_info, int grid_x, int grid_y) {
    FREE(som_info, sizeof(sizeof(som_info_t) * grid_y * grid_x));
}

// 通常の som の重みを compact_som の重み（uint8）にコピーする．
void copy_som_to_compact_som(som_t *som, compact_som_t *compact_som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    if(W != compact_som->grid_x || H != compact_som->grid_y) {
        fprintf(stderr, "Cannot copy som to compact_som, grid_x and/or grid_y incompatible!\n");
        fprintf(stderr, "som->grid_x = %d, ->grid_y = %d, compact_som->grid_x = %d, ->grid_y = %d\n", som->grid_x, som->grid_y, compact_som->grid_x, compact_som->grid_y);
        exit(1);
    }
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                double w = WEIGHT_OF(som, y, x)[i] + 0.5;
                WEIGHT_OF(compact_som, y, x)[i] = w < 0 ? 0 : (w > 255 ? 255 : (int)w); 
            }
        }
    }
}

double distance(const vec_t v1, const compact_vec_t v2, int dim) {
    double dist = 0.0;
#if SOM_DIST_METHOD == DIST_L2
    for (int i = 0; i < dim; i++) {
        double diff = (double)v1[i] - (double)v2[i];
        dist += diff * diff; // BMU探索では sqrt は不要
    }
#elif SOM_DIST_METHOD == DIST_L1
    for (int i = 0; i < dim; i++) {
        double diff = (double)v1[i] - (double)v2[i];
        dist += (diff > 0 ? diff : -diff);
    }
#endif
#ifdef ENABLE_STATS
if(enable_distance_count) distance_computation_count++;
#endif
    return dist;
}

double ea_distance(const vec_t v1, const compact_vec_t v2, double limit, int dim) {
    double dist = 0.0;
    #if SOM_DIST_METHOD == DIST_L2
    int i;
    for (i = 0; i < dim / 3; i++) {
        double diff = (double)v1[i] - (double)v2[i];
        dist += diff * diff; // BMU探索では sqrt は不要
    }
    if(dist >= limit) return dist;
    for( ; i < 2 * dim / 3; i++) {
        double diff = (double)v1[i] - (double)v2[i];
        dist += diff * diff; // BMU探索では sqrt は不要
    }
    if(dist >= limit) return dist;
    for( ; i < dim; i++) {
        double diff = (double)v1[i] - (double)v2[i];
        dist += diff * diff; // BMU探索では sqrt は不要
    }
    #elif SOM_DIST_METHOD == DIST_L1
    for (int i = 0; i < dim; i++) {
        double diff = (double)v1[i] - (double)v2[i];
        dist += (diff > 0 ? diff : -diff);
    }
    #endif
#ifdef ENABLE_STATS
if(enable_distance_count) distance_computation_count++;
#endif
    return dist;
}

double distance_uint8(const compact_vec_t v1, const compact_vec_t v2, int dim) {
    double dist = 0.0;
    #if SOM_DIST_METHOD == DIST_L2
        for (int i = 0; i < dim; i++) {
            double diff = (double)v1[i] - (double)v2[i];
            dist += diff * diff; // BMU探索では sqrt は不要
        }
    #elif SOM_DIST_METHOD == DIST_L1
        for (int i = 0; i < dim; i++) {
            double diff = (double)v1[i] - (double)v2[i];
            dist += (diff > 0 ? diff : -diff);
        }
    #endif
#ifdef ENABLE_STATS
if(enable_distance_count) distance_computation_count++;
#endif
    return dist;
}

double ea_distance_uint8(const compact_vec_t v1, const compact_vec_t v2, double limit, int dim) {
    double dist = 0.0;
    #if SOM_DIST_METHOD == DIST_L2
        int i;
        for (i = 0; i < dim / 3; i++) {
            double diff = (double)v1[i] - (double)v2[i];
            dist += diff * diff; // BMU探索では sqrt は不要
        }
        if(dist >= limit) return dist;
        for( ; i < 2 * dim / 3; i++) {
            double diff = (double)v1[i] - (double)v2[i];
            dist += diff * diff; // BMU探索では sqrt は不要
        }
        if(dist >= limit) return dist;
        for( ; i < dim; i++) {
            double diff = (double)v1[i] - (double)v2[i];
            dist += diff * diff; // BMU探索では sqrt は不要
        }
    #elif SOM_DIST_METHOD == DIST_L1
        for (int i = 0; i < dim; i++) {
            double diff = (double)v1[i] - (double)v2[i];
            dist += (diff > 0 ? diff : -diff);
        }
    #endif
#ifdef ENABLE_STATS
if(enable_distance_count) distance_computation_count++;
#endif
    return dist;
}

//  SOM初期化（if ds != NULL then randomly selected data from dataset, else randomly generated data）
void init_som(struct_dataset *ds, som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;

    if(ds == NULL) {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                for (int i = 0; i < FTR_DIM; i++) {
                    WEIGHT_OF(som, y, x)[i] = (som_data_t)(random() % 256);
                }
            }
        }
    } else {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int idx = random() % ds->num_data;
                for (int i = 0; i < FTR_DIM; i++) {
                    WEIGHT_OF(som, y, x)[i] = (som_data_t)ds->ftr_id[idx].ftr[i];
                }
            }
        }
    }
}

// 全ユニットの重みベクトル（double）から input（uint8）との距離が最小ももの BMU を求めて，その座標を返す． 
bmu_result_t select_bmu(som_t *som, ftr_element_type *input) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    double min_dist = DBL_MAX;
    int bmu_x = -1, bmu_y = -1;

    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel
    {
        double local_min_dist = DBL_MAX;
        int local_min_x = -1;
        int local_min_y = -1;

        #pragma omp for nowait
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
                if (d < local_min_dist) {
                    local_min_dist = d;
                    local_min_x = x;
                    local_min_y = y;
                }
            }
        }

        /* グローバル最小値へ統合 */
        #pragma omp critical
        {
            if (local_min_dist < min_dist) {
                min_dist = local_min_dist;
                bmu_x = local_min_x;
                bmu_y = local_min_y;
            }
        }
    }
    #else
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
            if (d < min_dist) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
    #endif

    #ifdef ENABLE_STATS
    sum_qe += sqrt(min_dist);
    sum2_qe += sqrt(min_dist) * sqrt(min_dist);
    #endif

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y }, .qe = min_dist };
}

char visited[MAX_GRID_X * MAX_GRID_Y];

typedef struct {
    int idx;
    double dist;
} bmu_candidate_t;

#if GRID_STRIDE_EFFECTIVE == 1 || REPORT_ANN_BMU
// REPORT_ANN_BMU のときは，ANN_BMU の正答率を調べるためには，間引きしない方を使う．
// Without using SKETCH FILTERING && without GRID-STRIDE (間引き事前審査なし)
bmu_result_t select_bmu_compact(compact_som_t *compact_som, ftr_element_type *input) {
    static int first = 1;
    if(first) {
        printf("select_bmu_compact without using STRIDE\n"); first = 0;
    }

    const int H = compact_som->grid_y;
    const int W = compact_som->grid_x;

    double min_dist = DBL_MAX;
    int bmu_x = -1, bmu_y = -1;

    #if defined(_OPENMP) && NUM_THREADS > 1
    /* スレッドローカル用 */
    #pragma omp parallel
    {
        double local_min_dist = DBL_MAX;
        int local_min_x = -1;
        int local_min_y = -1;

        #pragma omp for nowait
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
                if (d < local_min_dist || (d == local_min_dist && IDX_OF_Y_X(W,y,x) < IDX_OF_Y_X(W,local_min_y,local_min_x))) {
                    local_min_dist = d;
                    local_min_x = x;
                    local_min_y = y;
                }
            }
        }

        /* グローバル最小値へ統合 */
        #pragma omp critical
        {
            if (local_min_dist < min_dist || (local_min_dist == min_dist && IDX_OF_Y_X(W,local_min_y,local_min_x) < IDX_OF_Y_X(W,bmu_y,bmu_x))) {
                min_dist = local_min_dist;
                bmu_x = local_min_x;
                bmu_y = local_min_y;
            }
        }
    }
    #else
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
            if (d < min_dist || (d == min_dist && IDX_OF_Y_X(W,y,x) < IDX_OF_Y_X(W,bmu_y,bmu_x))) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
    #endif

    #if defined(ENABLE_STATS) && !defined(REPORT_ANN_BMU)
    sum_qe_compact += sqrt(min_dist);
    sum2_qe_compact += sqrt(min_dist) * sqrt(min_dist);
    #endif

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}
#else
// Without using SKETCH FILTERING && GRID_STRIDE（間引き事前審査後，近傍補正）
// GRID_STRIDE_EFFECTIVE = 間引く間隔，NUM_SEED_CANDIDATES = 事前審査を通過させる候補数（近傍補正対象）
// REFINE_STEPS = 近傍補正のステップ数
bmu_result_t select_bmu_compact(compact_som_t *compact_som, ftr_element_type *input) {
    static int first = 1;
    if(first) {
        printf("select_bmu_compact with STRIDE = %d, NUM_SEED_CANDIDATES = %d\n", GRID_STRIDE_EFFECTIVE, NUM_SEED_CANDIDATES); first = 0;
    }

    const int H = compact_som->grid_y;
    const int W = compact_som->grid_x;
    bmu_candidate_t candidates[NUM_SEED_CANDIDATES];
    for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
        candidates[i].dist = DBL_MAX;
        candidates[i].idx = -1;
    }

    /* ---------- 粗探索（GRID_STRIDE_EFFECTIVE 毎に間引く） ---------- */
    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel
    {
        bmu_candidate_t local_candidates[NUM_SEED_CANDIDATES];
        for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
            local_candidates[i].dist = DBL_MAX;
            local_candidates[i].idx = -1;
        }

        #pragma omp for nowait
        for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
            for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
                double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
                // top NUM_SEED_CANDIDATES 更新
                for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                    int idx = IDX_OF_Y_X(W,y,x);
                    if(d < local_candidates[k].dist || (d == local_candidates[k].dist && idx < local_candidates[k].idx)) {
                        for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                            local_candidates[shift] = local_candidates[shift - 1];
                        }
                        local_candidates[k].dist = d;
                        local_candidates[k].idx = idx;
                        break;
                    }
                }
            }
        }

        #pragma omp critical
        {
            for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                double d = local_candidates[k].dist;
                if(d >= DBL_MAX) continue;
                for(int m = 0; m < NUM_SEED_CANDIDATES; m++) {
                    if(d < candidates[m].dist || (d == candidates[m].dist && local_candidates[k].idx < candidates[m].idx)) {
                        for(int shift = NUM_SEED_CANDIDATES - 1; shift > m; shift--) {
                            candidates[shift] = candidates[shift - 1];
                        }
                        candidates[m] = local_candidates[k];
                        break;
                    }
                }
            }
        }
    }
    #else
    // シングルスレッド版
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
            double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
            for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                int idx = IDX_OF_Y_X(W,y,x);
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].idx) ) {
                    for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].idx = idx;
                    break;
                }
            }
        }
    }
    #endif

    /* ---------- 事前審査で求めた各候補の近傍（周囲ユニット）を精査 ---------- */
    double min_dist = candidates[0].dist;                   // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].idx), bmu_y = IDX_TO_Y(W,candidates[0].idx);   // その格子座標    

    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    int num_visited = 0;
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx != -1) { visited[num_visited++] = candidates[c].idx; }
    }

    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動かないはず．
        int v;
        for(v = 0; v < num_visited && candidates[c].idx != visited[v]; v++);
        if(v < num_visited) continue;   // すでに訪問済み
        int cx = IDX_TO_X(W, candidates[c].idx);
        int cy = IDX_TO_Y(W, candidates[c].idx);
        int steps = REFINEMENT_STEPS_EFFECTIVE;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
//                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
                int x = (cx + dx + W) % W; // トーラス対応
                for(v = 0; v < num_visited && IDX_OF_Y_X(W, y, x) != visited[v]; v++);
                if(v < num_visited) continue;   // すでに訪問済み
                visited[num_visited++] = IDX_OF_Y_X(W, y, x);
                double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
                if(d < min_dist) {
                    min_dist = d;
                    bmu_x = x;
                    bmu_y = y;
                } else if(d == min_dist && (IDX_OF_Y_X(W, y, x) < IDX_OF_Y_X(W, bmu_y, bmu_x))) {
                    bmu_x = x;
                    bmu_y = y;
                }
            }
        }
    }
/*
    // ここで，最後にもう一度，近傍補正行う．
    // 上で求めた bmu_x, bmu_y の8近傍を見てみる．
    for(int dy = -1; dy <= 1; dy++) {
        int y = (bmu_y + dy + H) % H; // トーラス対応
        for(int dx = -1; dx <= 1; dx++) {
            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
            int x = (bmu_x + dx + W) % W; // トーラス対応
            int v;
            for(v = 0; v < num_visited && IDX_OF_Y_X(W, y, x) != visited[v]; v++);
            if(v < num_visited) continue;   // すでに訪問済み
            visited[num_visited++] = IDX_OF_Y_X(W, y, x);
            double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
            if(d < min_dist) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
*/
    #ifdef ENABLE_STATS
    sum_qe_compact += sqrt(min_dist);
    sum2_qe_compact += sqrt(min_dist) * sqrt(min_dist);
    #endif
    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}

#endif

#ifdef PIVOT_FILE
sketch_of_som *new_sketch_of_som(int size_y, int size_x) {
    sketch_of_som *sos = MALLOC(sizeof(sketch_of_som));
    sos->sketch = MALLOC(sizeof(sketch_type) * size_y * size_x);
    sos->size_y = size_y;
    sos->size_x = size_x;
    return sos;
}

void free_sketch_of_som(sketch_of_som *sos) {
    FREE(sos->sketch, sizeof(sketch_type) * sos->size_y * sos->size_x);
    FREE(sos, sizeof(sketch_of_som));
}

// SOM のユニットに対して，スケッチを用いた非対称距離によって上位を BMU 候補に選ぶ．
// GRID_STRIDE_EFFECTIVE == 1      => すべてのユニット
// GRID_STRIDE_EFFECTIVE == n >= 2 => n個置きに間引いたユニット
void select_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, sketch_of_som *sos) {
    static int first = 1;
    const int H = sos->size_y;
    const int W = sos->size_x;
    
    make_empty_kNN_buffer(knn);

//    #define REFINE_AT_SKETCH_FILTERING
    // スケッチによる候補選択時に，GRID_STRIDE_EFFECTIVE が2以上のときは，
    // REFINE_AT_SKETCH_FILTERING が定義されていれば，間引かれたスケッチを近傍補正で候補に加える．
    #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
    if(first) { printf("REFINE_AT_SKETCH_FILTERING: "); }
    // visited を初期化
    for(int i = 0; i < H * W; i++) visited[i] = 0;
    #endif

    // 求めた priority を格納する配列
    static dist_type *pr_table = NULL;
    static size_t table_size = 0;
    if(pr_table == NULL) {
        pr_table = (dist_type *) MALLOC(sizeof(dist_type) * H * W);
        table_size = sizeof(dist_type) * H * W;
    } else if(table_size < sizeof(dist_type) * H * W) {
        FREE(pr_table, table_size);
        pr_table = (dist_type *) MALLOC(sizeof(dist_type) * H * W);
        table_size = sizeof(dist_type) * H * W;
    }

    #if defined(_OPENMP) && NUM_THREADS > 1
        if(first) { printf("select_bmu_candidates: GRID_STRIDE, Multi-Thread\n"); first = 0; }
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
            for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
                int idx = IDX_OF_Y_X(W, y, x);
                pr_table[idx] = priority(SKETCH_OF_SOM(sos, y, x), qs);
            }
        }
    #else
        if(first) { printf("select_bmu_candidates: GRID_STRIDE, Single-Thread\n"); first = 0; }
        for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
            for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
                int idx = IDX_OF_Y_X(sos->size_x, y, x);
                pr_table[idx] = priority(SKETCH_OF_SOM(sos, y, x), qs);
            }
        }
    #endif

    // kNN_buffer に push（直列）
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE){
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE){
            int idx = IDX_OF_Y_X(sos->size_x, y, x);
            answer_type ans = { .data_num = idx, .dist = pr_table[idx] };
            push_kNN_buffer(&ans, knn);
            #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
            visited[idx] = 1;
            #endif
        }
    }
    flush_kNN_buffer(knn);

    #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
        // 間引かれたユニットを近傍補正で候補に加える．
        // 上位 NUM_K_FOR_BMU を選んで、8近傍を調べてみる．
        // ここでも，8近傍だけでなく，STRIDEの半分以上のステップ数にしてみる方が良いかも．
        // knn_buff には，後で候補が push されていくので，いったん，この時点での候補を取り出しておく．
        int idx[NUM_K_FOR_BMU];
        for(int k = 0; k < NUM_K_FOR_BMU; k++) { idx[k] = knn->buff[k].data_num; }

        // 8近傍補正（直列）（1段階のみ）
        for(int k = 0; k < NUM_K_FOR_BMU; k++){
            int y = IDX_TO_Y(W, idx[k]);
            int x = IDX_TO_X(W, idx[k]);
            // const int steps = REFINEMENT_STEPS_EFFECTIVE;
            const int steps = 1;
            for(int dy = -steps; dy <= steps; dy++){
                for(int dx = -steps; dx <= steps; dx++){
                    if(dy == 0 && dx == 0) continue; // 自分自身は，すでに訪問済み
                    int ny = (y + dy + H) % H;
                    int nx = (x + dx + W) % W;
                    int nidx = IDX_OF_Y_X(W, ny, nx);
                    if(!visited[nidx]){
                        visited[nidx] = 1;
                        answer_type ans_n = { .data_num = nidx,
                                            .dist = priority(SKETCH_OF_SOM(sos, ny, nx), qs) };
                        push_kNN_buffer(&ans_n, knn);
                    }
                }
            }
        }
        flush_kNN_buffer(knn);
    #endif
}

#if defined(_OPENMP) && NUM_THREADS > 1
// まず，スケッチの非対称距離（priority）で上位（少ないほど上位）のもの NUM_K_FOR_BMU 個に候補を絞り込む．
// それぞれの8近傍を何段階か展開して，補正によって選び直す候補をリストを作成する（ここは直列）．
// 最後に，その最上位を選んで，BMU候補として返す．
// SOM 学習時（som_train_v2 の main から呼び出される）は，重みベクトルが double などで表現されているものを用いるので，
// precise_som のみ与えて，compact_som は NULL として呼び出す．
// テスト時（som_test_v2.c の main から呼び出される）は，precise_som は NULL として呼び出す．
// ただし，スケッチを用いる bmu 検索を用いているときは，precise_som も与える．
// 学習時は，TRAINING_PHASE を定義すること．
//      学習時は，som のみ使用する．compact_som は使用しないので，NULL を与えるように．
// Multi thread
bmu_result_t select_bmu_by_sketch(som_t *precise_som, compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pivot, ftr_element_type *input) {
    const int H = sos->size_y;
    const int W = sos->size_x;
    struct_query_sketch qs;
    static query_type query;
    query.query_num++;
    query.ftr = input;
    set_query_sketch(&qs, &query, pivot);

    // SOM の全ユニットに対して，スケッチを用いた非対称距離によって上位 NUM_K_FOR_BMU 個を選ぶ．
    static kNN_buffer *knn = NULL;
    if(knn == NULL) knn = new_kNN_buffer(NUM_K_FOR_BMU);
    select_bmu_candidates(knn, &qs, sos);

    // スケッチフィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
    #ifdef REPORT_ANN_BMU
    static int first = 1;
    bmu_result_t true_bmu = { .grid.x = 0, .grid.y = 0, .qe = 0 };
    bmu_result_t bmu = { .grid.x = 0, .grid.y = 0, .qe = 0 };
    if(precise_som != NULL) {
        if(first) fprintf(stderr, "REPORT_ANN_BMU: precise\n");
        true_bmu = select_bmu(precise_som, input);
        for(int k = 0; k < NUM_K_FOR_BMU; k++) {
            int x = IDX_TO_X(sos->size_x,knn->buff[k].data_num);
            int y = IDX_TO_Y(sos->size_x,knn->buff[k].data_num);
            if((x == true_bmu.grid.x) && (y == true_bmu.grid.y)) {
                true_bmu_correctly_selected_by_sketch++;
                break;
            }
        }
    } else if(compact_som != NULL) {
        if(first) fprintf(stderr, "REPORT_ANN_BMU: compact\n");
        bmu = select_bmu_compact(compact_som, input);
        for(int k = 0; k < NUM_K_FOR_BMU; k++) {
            int x = IDX_TO_X(W,knn->buff[k].data_num);
            int y = IDX_TO_Y(W,knn->buff[k].data_num);
            if((x == bmu.grid.x) && (y == bmu.grid.y)) {
                bmu_correctly_selected_by_sketch++;
                break;
            }
        }
    }
    #endif

    // まず，スケッチによって求めた候補ユニットからベクトル距離によって上位 NUM_SEED_CANDIDATES 個を選ぶ．
    bmu_candidate_t candidates[NUM_SEED_CANDIDATES];
    for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
        candidates[i].dist = DBL_MAX;
        candidates[i].idx = -1;
    }

    /* ---------- 粗探索（偶数座標）（とは限らない） ---------- */
    #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel
        {
            bmu_candidate_t local_candidates[NUM_SEED_CANDIDATES];
            for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
                local_candidates[i].dist = DBL_MAX;
                local_candidates[i].idx = -1;
            }

            #pragma omp for nowait
            for(int i = 0; i < NUM_K_FOR_BMU; i++) {
                int x = IDX_TO_X(W,knn->buff[i].data_num);
                int y = IDX_TO_Y(W,knn->buff[i].data_num);
                double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
                // top NUM_SEED_CANDIDATES 更新
                for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                    if(d < local_candidates[k].dist) {
                        for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                            local_candidates[shift] = local_candidates[shift - 1];
                        }
                        local_candidates[k].dist = d;
                        local_candidates[k].idx = IDX_OF_Y_X(W, y, x);
                        break;
                    }
                }
            }

            #pragma omp critical
            {
                for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                    double d = local_candidates[k].dist;
                    if(d >= DBL_MAX) continue;
                    for(int m = 0; m < NUM_SEED_CANDIDATES; m++) {
                        if(d < candidates[m].dist) {
                            for(int shift = NUM_SEED_CANDIDATES - 1; shift > m; shift--) {
                                candidates[shift] = candidates[shift - 1];
                            }
                            candidates[m] = local_candidates[k];
                            break;
                        }
                    }
                }
            }
        }
    #else
        // シングルスレッド版
        for(int i = 0; i < NUM_K_FOR_BMU; i++) {
            int x = IDX_TO_X(W,knn->buff[k].data_num);
            int y = IDX_TO_Y(W,knn->buff[k].data_num);
            double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
            for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                if(d < candidates[k].dist) {
                    for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].idx = IDX_OF_Y_X(W, y, x);
                    break;
                }
            }
        }
    #endif

    /* ---------- 各候補の周囲ユニットを精査 ---------- */
    double min_dist = candidates[0].dist;                   // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].idx), bmu_y = IDX_TO_Y(W,candidates[0].idx);   // その格子座標    

    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    int num_visited = 0;
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) { visited[num_visited++] = candidates[c].idx; }

    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動かないはず．
        int v = 0;
        while(v < num_visited && candidates[c].idx != visited[v]) v++;
        if(v < num_visited) continue;   // すでに訪問済み
        int cx = IDX_TO_X(W, candidates[c].idx);
        int cy = IDX_TO_Y(W, candidates[c].idx);
        const int steps = REFINEMENT_STEPS_EFFECTIVE;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
                int x = (cx + dx + W) % W; // トーラス対応
                visited[num_visited++] = IDX_OF_Y_X(W, y, x);
                double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
                if(d < min_dist) {
                    min_dist = d;
                    bmu_x = x;
                    bmu_y = y;
                }
            }
        }
    }

    // 最後にもう一度近傍補正をしてみる（多くの場合は，すでに8近傍は訪問済みだが，余分なコストはほとんどかからない）
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx < 0) continue;
        int cx = IDX_TO_X(W,candidates[c].idx);
        int cy = IDX_TO_Y(W,candidates[c].idx);
        for(int dy = -1; dy <= 1; dy++) {
            int y = (cy + dy + H) % H;
            for(int dx = -1; dx <= 1; dx++) {
                int x = (cx + dx + W) % W;
                int v, idx = IDX_OF_Y_X(W,y,x);
                for(v = 0; v < num_visited; v++) {
                    if(visited[v] == idx) break;
                }
                if(v < num_visited) continue;
                visited[num_visited++] = idx;
                double d = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
                if(d < min_dist) {
                    min_dist = d;
                    bmu_x = x;
                    bmu_y = y;
                }
            }
        }
    }
//  #endif

    #ifdef REPORT_ANN_BMU
    if(precise_som != NULL) {
        if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
            true_bmu_correctly_selected++;
        }
    }
    if((bmu_x == bmu.grid.x) && (bmu_y == bmu.grid.y)) {
        bmu_correctly_selected++;
    }
    first = 0;
    #endif

    #ifdef ENABLE_STATS
    sum_qe_sketch += sqrt(min_dist);
    sum2_qe_sketch += sqrt(min_dist) * sqrt(min_dist);
    #endif

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}

#else
// Single thread
// まず，スケッチの非対称距離（priority）で上位（少ないほど上位）のもの NUM_K_FOR_BMU 個に候補を絞り込む．
// それぞれで，8近傍補正によって，BMU 候補を選びなおす．
// 最後に，その最上位を選んで，BMU候補として返す．
bmu_result_t select_bmu_by_sketch(som_t *precise_som, compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pivot, ftr_element_type *input) {
    const int H = sos->size_y;
    const int W = sos->size_x;
    struct_query_sketch qs;
    query_type query;
    query.query_num = 0;
    query.ftr = input;
    set_query_sketch(&qs, &query, pivot);

    // bmu 選択を開始するので，訪問済みをリセット（すべｔ未訪問にする）
    for(int idx = 0; idx < H * W; idx++) visited[idx] = 0;

    // SOM の全ユニットに対して，スケッチを用いた非対称距離によって上位を選ぶ．
    static kNN_buffer *knn = NULL;
    if(knn == NULL) {
        knn = new_kNN_buffer(NUM_K_FOR_BMU);
    } else {
        make_empty_kNN_buffer(knn);
    }

    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            dist_type pr = priority(SKETCH_OF_SOM(sos, y, x), &qs);
            answer_type ans;
            ans.data_num = IDX_OF_Y_X(sos->size_x, y, x);
            ans.dist = pr;
            push_kNN_buffer(&ans, knn);
        }
    }
    flush_kNN_buffer(knn);

    #ifdef COMPARE_BMU_METHODS
    bmu_result_t true_bmu = select_bmu(precise_som, input);
    for(int k = 0; k < NUM_K_FOR_BMU; k++) {
        int x = IDX_TO_X(W,knn->buff[k].data_num);
        int y = IDX_TO_Y(W,knn->buff[k].data_num);
        if((x == true_bmu.grid.x) && (y == true_bmu.grid.y)) {
            true_bmu_correctly_selected_by_sketch++;
            break;
        }
    }
    bmu_result_t bmu = select_bmu_compact(compact_som, input);
    for(int k = 0; k < NUM_K_FOR_BMU; k++) {
        int x = IDX_TO_X(W,knn->buff[k].data_num);
        int y = IDX_TO_Y(W,knn->buff[k].data_num);
        if((x == bmu.grid.x) && (y == bmu.grid.y)) {
            bmu_correctly_selected_by_sketch++;
            break;
        }
    }
    #endif

    // 選んだ各候補に対して，8近傍補正によって，候補を選び直して，その最短のものを返す．
    double min_dist = DBL_MAX;
    int bmu_x = -1, bmu_y = -1;
    for(int k = 0; k < NUM_K_FOR_BMU; k++) {
        int x = IDX_TO_X(W,knn->buff[k].data_num);
        int y = IDX_TO_Y(W,knn->buff[k].data_num);
        double dist;
        if(precise_som == NULL) {
            dist = distance_uint8(WEIGHT_OF(compact_som, y, x), input, FTR_DIM);
        } else {
            dist = distance(WEIGHT_OF(precise_som, y, x), input, FTR_DIM);
        }
        visited[IDX_OF_Y_X(W,y,x)]++;
        bmu_result_t current = {.grid.x = x, .grid.y = x, .qe = dist};
        bmu_result_t refined_bmu = refine_bmu_compact(current, precise_som, compact_som, input);
        if (refined_bmu.qe < min_dist) {
            min_dist = refined_bmu.qe;
            bmu_x = refined_bmu.grid.x;
            bmu_y = refined_bmu.grid.y;
        }
    }

    #ifdef COMPARE_BMU_METHODS
    if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
        true_bmu_correctly_selected++;
    }
    if((bmu_x == bmu.grid.x) && (bmu_y == bmu.grid.y)) {
        bmu_correctly_selected++;
    }
    #endif

    #ifdef ENABLE_STATS
    sum_qe_sketch += sqrt(min_dist);
    sum2_qe_sketch += sqrt(min_dist) * sqrt(min_dist);
    #endif

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}
#endif

// （注意）dist には，現在のものの距離を格納しておくこと．
// ただし，見つけたBMU候補の距離を代入して返すので，元で必要なら退避しておくこと．
bmu_result_t refine_bmu_compact(bmu_result_t current, som_t *precise_som, compact_som_t *compact_som, ftr_element_type *input) {
    int bmu_x = current.grid.x, bmu_y = current.grid.y; 
    // 呼出し元でvisited[corrent.y][current.x] は１にしている．さらにほかのBMU候補および近傍補正で訪問済みのユニットも同様．
    // ここで与えられている候補の近傍展開では，すでに訪問済みのところは訪問しない．
    double min_dist = current.qe;       // 近傍補正するBMU候補（その位置はcurent）と input の距離（この関数の呼び出し元で計算済み）
    const int H = compact_som->grid_y;  // 高さ
    const int W = compact_som->grid_x;  // 幅
    int steps = 5;       // 補正の段階数

    fprintf(stderr, "refine_bmu_compact! (これが呼ばれたら，要チェック．今のところ，ANN-BMU-Single-Threadでのみ呼び出している）\n"); getchar();

    int s;
    if(precise_som == NULL) {
        for (s = 0; s < steps; ++s) {
            int improved = 0;
            for (int dy = -1; dy <= 1 && !improved; ++dy) {
                for (int dx = -1; dx <= 1 && !improved; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    int ny = (bmu_y + dy + H) % H;
                    int nx = (bmu_x + dx + W) % W;
                    if(visited[ny * W + nx]) continue;
                    double d = distance_uint8(WEIGHT_OF(compact_som, ny, nx), input, FTR_DIM);
                    visited[IDX_OF_Y_X(W,ny,nx)] = 1;
                    if (d < min_dist) {
                        bmu_y = ny;
                        bmu_x = nx;
                        improved = 1;
                        min_dist = d;
                    }
                }
            }
            if (!improved) break; // これ以上改善できなければ終了
        }
    } else {
        for (s = 0; s < steps; ++s) {
            int improved = 0;
            for (int dy = -1; dy <= 1 && !improved; ++dy) {
                for (int dx = -1; dx <= 1 && !improved; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    int ny = (bmu_y + dy + H) % H;
                    int nx = (bmu_x + dx + W) % W;
                    if(visited[ny * W + nx]) continue;
                    double d = distance(WEIGHT_OF(precise_som, ny, nx), input, FTR_DIM);
                    visited[IDX_OF_Y_X(W,ny,nx)] = 1;
                    if (d < min_dist) {
                        bmu_y = ny;
                        bmu_x = nx;
                        improved = 1;
                        min_dist = d;
                    }
                }
            }
            if (!improved) break; // これ以上改善できなければ終了
        }
    }
    #if ENABLE_STATS
    #ifndef PIVOT_FILE
    bmu_refined++;                      // 補正が適用された回数
    bmu_exp += (s + 1);                 // 展開回数の総和
    bmu_exp2 += (s + 1) * (s + 1);      // 展開回数の2乗の合計（平均と標準偏差を求めるため）
    #endif
    #endif

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}

#endif
// --- SOM のサイズ変更 grid_ = 2 * grid_ - 1 
som_t *expand_som(som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    som_t *expanded_som = new_som(2 * W - 1, 2 * H - 1);

    for(int y = H - 1; y >= 0; y--) {
        for(int x = W - 1; x >= 0; x--) {
            for(int i = 0; i < FTR_DIM; i++) {
                //som->node[2 * y][2 * x].weight[i] = som->node[y][x].weight[i]; // ノードのベクトルをコピー
                expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y,2*x)][i] = som->weight[IDX_OF_Y_X(W,y,x)][i];
            }
        }
    }

//            expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y,2*x)] = som->weight[IDX_OF_Y_X(W,y,x)];
    // 横補間 (2y, 2x+1)
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W - 1; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                // som->node[2 * y][2 * x + 1].weight[i] = (som->node[2 * y][2 * x].weight[i] + som->node[2 * y][2 * x + 2].weight[i]) * 0.5;
                expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y,2*x+1)][i] = 
                    (expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y,2*x)][i] + expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y,2*x+2)][i]) * 0.5;
            }
        }
    }
    // 縦補間 (2y+1, 2x)
    for(int y = 0; y < H - 1; y++) {
        for(int x = 0; x < W; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                // som->node[2 * y + 1][2 * x].weight[i] = (som->node[2 * y][2 * x].weight[i] + som->node[2 * y + 2][2 * x].weight[i]) * 0.5;
                expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y+1,2*x)][i] = 
                    (expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y,2*x)][i] + expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y+2,2*x)][i]) * 0.5;
            }
        }
    }
    // 中央 (2y+1, 2x+1)
    for(int y = 0; y < H - 1; y++) {
        for(int x = 0; x < W - 1; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                // som->node[2 * y + 1][2 * x + 1].weight[i] = (som->node[2 * y + 1][2 * x].weight[i] + som->node[2 * y + 1][2 * x + 2].weight[i]) * 0.5;
                expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y+1,2*x+1)][i] = 
                    (expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y+1,2*x)][i] + expanded_som->weight[IDX_OF_Y_X(2*W-1,2*y+1,2*x+2)][i]) * 0.5;
            }
        }
    }
    expanded_som->grid_y = 2 * H - 1;
    expanded_som->grid_x = 2 * W - 1;
    free_som(som);

    return expanded_som;
}

static inline int mod(int a, int n)
{
    int r = a % n;
    return (r < 0) ? r + n : r;
}

static inline int torus_dist_1d(int a, int b, int size)
{
    int d = abs(a - b);
    return (d < size - d) ? d : (size - d);
}

void modify_som(som_t *som, grid_t bmu, ftr_element_type *input, double eta, double sigma)
{
//  int radius = (int)(3.0 * sigma); // ガウスほぼ収束範囲
//  トーラスでは，半径が大きすぎるとダメなので，辺の半分で止める．

    int max_rx = som->grid_x / 2;
    int max_ry = som->grid_y / 2;

    int radius = (int)(3.0 * sigma);
    if (radius > max_rx) radius = max_rx;
    if (radius > max_ry) radius = max_ry;

    double inv_2sigma2 = 1.0 / (2.0 * sigma * sigma);


    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for
    #endif
    for (int dy = -radius; dy <= radius; dy++) {
        int y = mod(bmu.y + dy, som->grid_y);

        for (int dx = -radius; dx <= radius; dx++) {
            int x = mod(bmu.x + dx, som->grid_x);

            // --- トーラス距離 ---
            int tdx = torus_dist_1d(bmu.x, x, som->grid_x);
            int tdy = torus_dist_1d(bmu.y, y, som->grid_y);
            double gd2 = (double)(tdx * tdx + tdy * tdy);

            double h = exp(-gd2 * inv_2sigma2);
            double effect = eta * h;

            if (effect < 1e-6) continue;

            for (int i = 0; i < FTR_DIM; i++) {
                WEIGHT_OF(som, y, x)[i] += effect * (input[i] - WEIGHT_OF(som, y, x)[i]);
                //som->node[y][x].weight[i] += effect * (input[i] - som->node[y][x].weight[i]);
            }
            #ifdef ENABLE_STATS
            num_modified_units++;
            #endif
        }
    }
}

#ifdef PIVOT_FILE
void modify_som_and_compact_som(som_t *som, compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pivot, grid_t bmu, ftr_element_type *input, double eta, double sigma)
{
//  som を更新する．変更されるユニットについて，compact_som も更新して，sketch も更新する．
//  int radius = (int)(3.0 * sigma); // ガウスほぼ収束範囲
//  トーラスでは，半径が大きすぎるとダメなので，辺の半分で止める．

    int max_rx = som->grid_x / 2;
    int max_ry = som->grid_y / 2;

    int radius = (int)(3.0 * sigma);
    if (radius > max_rx) radius = max_rx;
    if (radius > max_ry) radius = max_ry;

    double inv_2sigma2 = 1.0 / (2.0 * sigma * sigma);


    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for
    #endif
    for (int dy = -radius; dy <= radius; dy++) {
        int y = mod(bmu.y + dy, som->grid_y);

        for (int dx = -radius; dx <= radius; dx++) {
            int x = mod(bmu.x + dx, som->grid_x);

            // --- トーラス距離 ---
            int tdx = torus_dist_1d(bmu.x, x, som->grid_x);
            int tdy = torus_dist_1d(bmu.y, y, som->grid_y);
            double gd2 = (double)(tdx * tdx + tdy * tdy);

            double h = exp(-gd2 * inv_2sigma2);
            double effect = eta * h;

            if (effect < 1e-6) continue;

            // SOM ユニットの重み w を更新する．入力 input に少しだけ（度合は effect）近付ける．
            // w := w + effect * (input - w);
            int modified_compact_som = 0;
            for (int i = 0; i < FTR_DIM; i++) {
                // double e = effect * (input[i] - som->node[y][x].weight[i]);
                // som->node[y][x].weight[i] += e;
                // weight を丸める
                // double w = som->node[y][x].weight[i] + 0.5;
                // int b = compact_som->node[y][x].weight[i];
                // compact_som->node[y][x].weight[i] = w < 0 ? 0 : (w > 255 ? 255 : (int)w); 
                // if(b != compact_som->node[y][x].weight[i]) modified_compact_som = 1;
                double e = effect * (input[i] - WEIGHT_OF(som, y, x)[i]);
                WEIGHT_OF(som, y, x)[i] += e;
                // weight を丸める
                double w = WEIGHT_OF(som, y, x)[i] + 0.5;
                int b = WEIGHT_OF(compact_som, y, x)[i];
                WEIGHT_OF(compact_som, y, x)[i] = w < 0 ? 0 : (w > 255 ? 255 : (int)w); 
                if(b != WEIGHT_OF(compact_som, y, x)[i]) modified_compact_som = 1;
            }
            #ifdef ENABLE_STATS
            num_modified_units++;
            #endif
            if(modified_compact_som) {
                SKETCH_OF_SOM(sos, y, x) = data_to_sketch(WEIGHT_OF(compact_som, y, x), pivot);
                #ifdef ENABLE_STATS
                num_modified_sketches++;
                #endif
            }
        }
    }
}
#endif

// ラベルマップをPPMにして保存する

typedef struct {
    unsigned char r, g, b;
} rgb_t;

/* 0–9 用カラー */
static const rgb_t label_color[11] = {
    {255,   0,   0},   // 0 red
    {  0, 255,   0},   // 1 green
    {  0,   0, 255},   // 2 blue
    {255, 255,   0},   // 3 yellow
    {255,   0, 255},   // 4 magenta
    {  0, 255, 255},   // 5 cyan
    {255, 128,   0},   // 6 orange
    {128,   0, 255},   // 7 purple
    {128,  64,   0},   // 8 brown
    {128, 255, 128},   // 9 light green
    {128, 126, 128}    // 10 gray (unknown)
};

void save_label_map_ppm(const char *filename, const int *label, int width, int height) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) {
        perror("fopen");
        return;
    }

    /* P6 binary PPM */
    int w = width, h = height;
    width *= 2; height *= 2;
    fprintf(fp, "P6\n%d %d\n255\n", width, height);

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int v = label[(y % h) * w + (x % w)];
            rgb_t c;

            if (v < 0) {
                /* dead unit */
                c.r = c.g = c.b = 0;
            } else if (v < 10) {
                c = label_color[v];
            } else {
                /* 念のため：未知ラベルはグレー */
                c.r = c.g = c.b = 128;
            }

            fwrite(&c, 1, 3, fp);
        }
    }

    fclose(fp);
}

void save_som(const char *filename, const som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    FILE *fp = fopen(filename, "wb");
    if (!fp) exit(1);

    // 幅・高さ・次元を先頭に保存
    fwrite(&som->grid_x, sizeof(int), 1, fp);
    fwrite(&som->grid_y, sizeof(int), 1, fp);
    int dim = FTR_DIM;
    fwrite(&dim, sizeof(int), 1, fp);

    // マップの重みを順番に保存
    for (int i = 0; i < H; i++) {
        for (int j = 0; j < W; j++) {
            fwrite(WEIGHT_OF(som, i, j), sizeof(som_data_t), dim, fp);
        }
    }

    fclose(fp);
}

som_t *load_som(const char *filename) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", filename);
        exit(1);
    }

    int W, H, dim;
    if(fread(&W, sizeof(int), 1, fp) != 1) exit(1);
    if(fread(&H, sizeof(int), 1, fp) != 1) exit(1);
    if(fread(&dim, sizeof(int), 1, fp) != 1) exit(1);
    if(dim != FTR_DIM) {
        fprintf(stderr, "invalid som file: grid_x = %d, grid_y = %d, dim = %d, FTR_DIM = %d\n", W, H, dim, FTR_DIM);
        exit(1);
    }
    som_t *som = new_som(W, H);
    if(fread(som->weight, sizeof(som_data_t) * dim, W * H, fp) != W * H) exit(1);

    fprintf(stderr, "load som OK: grid_x = %d, grid_y = %d\n", som->grid_x, som->grid_y);
    fclose(fp);
    return som;
}

void save_compact_som(const char *filename, const compact_som_t *compact_som) {
    const int H = compact_som->grid_y;
    const int W = compact_som->grid_x;
    FILE *fp = fopen(filename, "wb");
    if (!fp) exit(1);

    // 幅・高さ・次元を先頭に保存
    fwrite(&W, sizeof(int), 1, fp);
    fwrite(&H, sizeof(int), 1, fp);
    int dim = FTR_DIM;
    fwrite(&dim, sizeof(int), 1, fp);

    // マップの重みを順番に保存
    fwrite(compact_som->weight, sizeof(unsigned char) * dim, H * W, fp);

    fclose(fp);
}

compact_som_t *load_compact_som(const char *filename) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", filename);
        exit(1);
    }

    int W, H, dim;
    if(fread(&W, sizeof(int), 1, fp) != 1) exit(1);
    if(fread(&H, sizeof(int), 1, fp) != 1) exit(1);
    if(fread(&dim, sizeof(int), 1, fp) != 1) exit(1);
    if(dim != FTR_DIM) {
        fprintf(stderr, "invalid som file: grid_x = %d, grid_y = %d, dim = %d, FTR_DIM = %d\n", W, H, dim, FTR_DIM);
        exit(1);
    }
    compact_som_t *compact_som = new_compact_som(W, H);
    if(fread(compact_som->weight, sizeof(compact_vec_t), W * H, fp) != W * H) exit(1);
/*
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            if(fread(WEIGHT_OF(compact_som,y,x), sizeof(unsigned char) * dim, 1, fp) != 1) exit(1);
        }
    }
*/
    fprintf(stderr, "load compact som OK: grid_x = %d, grid_y = %d\n", compact_som->grid_x, compact_som->grid_y);

/*
unsigned char *w = compact_som->weight;
for(int i=0;i<256;i++){
    printf("%u ", w[i]);
}
printf("\n"); exit(1);
*/
    fclose(fp);
    return compact_som;
}

/*
typedef struct {
    unsigned char weight[FTR_DIM];
    grid_t grid;
    int selected;
    int label_count[10];
    int unknown_count;
    double sum_qe;
    double sum2_qe;
} compact_som_node;
*/
// compact_som のinfo（selected, label）を保存． 
void save_som_info(const char *filename, const som_info_t *som_info, int size_x, int size_y) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) exit(1);

    // 幅・高さを先頭に保存
    fwrite(&size_x, sizeof(int), 1, fp);
    fwrite(&size_y, sizeof(int), 1, fp);

    // マップの info を順番に保存
    fwrite(som_info, sizeof(som_info_t) * size_x * size_y, 1, fp);
    /*
    for (int i = 0; i < compact_som->grid_y; i++) {
        for (int j = 0; j < compact_som->grid_x; j++) {
            fwrite(&compact_som->node[i][j].grid, sizeof(grid_t), 1, fp);
            fwrite(&compact_som->node[i][j].selected, sizeof(int), 1, fp);
            fwrite(compact_som->node[i][j].label_count, sizeof(compact_som->node[i][j].label_count), 1, fp);
            fwrite(compact_som->node[i][j].unknown_count, sizeof(int), 1, fp);
            fwrite(compact_som->node[i][j].sum_qe, sizeof(double), 1, fp);
            fwrite(compact_som->node[i][j].sum2_qe, sizeof(double), 1, fp);
        }
    }
*/
    fclose(fp);
}

/*
typedef struct {
    unsigned char weight[FTR_DIM];
    grid_t grid;
    int selected;
    int label_count[10];
    int unknown_count;
    double sum_qe;
    double sum2_qe;
} compact_som_node;
*/
som_info_t *load_som_info(const char *filename, int grid_x, int grid_y) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", filename);
        exit(1);
    }

    int H, W;
    if(fread(&W, sizeof(int), 1, fp) != 1) exit(1);
    if(fread(&H, sizeof(int), 1, fp) != 1) exit(1);
    if(W != grid_x || H != grid_y) {
        fprintf(stderr, "load_som_info: size confliction, request (%d, %d), in file (%d, %d)\n", grid_x, grid_y, W, H);
        exit(1);
    }

    som_info_t *som_info = new_som_info(W, H);
    if(fread(som_info, sizeof(som_info_t) * W * H, 1, fp) != 1) exit(1);
/*
    for (int y = 0; y < compact_som->grid_y; y++) {
        for (int x = 0; x < compact_som->grid_x; x++) {
            if(fread(&compact_som->node[y][x].grid, sizeof(grid_t), 1, fp) != 1) exit(1);
            if(fread(&compact_som->node[y][x].selected, sizeof(int), 1, fp) != 1) exit(1);
            if(fread(compact_som->node[y][x].label_count, sizeof(compact_som->node[y][x].label_count), 1, fp) != 1) exit(1);
            if(fread(&compact_som->node[y][x].unknown_count, sizeof(int), 1, fp) != 1) exit(1);
            if(fread(&compact_som->node[y][x].sum_qe, sizeof(double), 1, fp) != 1) exit(1);
            if(fread(&compact_som->node[y][x].sum2_qe, sizeof(double), 1, fp) != 1) exit(1);
        }
    }
*/
    fprintf(stderr, "load som info OK: grid_x = %d, grid_y = %d\n", W, H);
    fclose(fp);
    return som_info;
}

// - BMUとして選ばれた回数をリセット（リセットしない方のSOMはNULL） 
void reset_som_info_selected(som_info_t *som_info, int size_x, int size_y) {
    const int H = size_y;
    const int W = size_x;
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            som_info[IDX_OF_Y_X(W,y,x)].selected = 0;
        }
    }
}

// - BMUとして選ばれた回数の表示
void print_som_info_selected(som_info_t *som_info, int size_x, int size_y) {
    const int H = size_y;
    const int W = size_x;
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            printf("%d,", som_info->selected);
        }
        printf("\n");
    }
}

