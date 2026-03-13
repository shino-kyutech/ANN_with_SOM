// som 関係のマクロ，データ型，関数プロトタイプ

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "sketch.h"
#include "e_time.h"
#include "som_v3.h"
#include <float.h>

// 実行時統計用
#ifdef ENABLE_STATS
learning_stats STATS_RECORD;

// エポック開始時に呼び出す．
void reset_stats(SOMStage schedule, int grid_x, int grid_y) {
    printf("reset_stats: grid_x = %d, grid_y = %d\n", grid_x, grid_y);
    STATS_RECORD.schedule = schedule;
    STATS_RECORD.num_units = grid_x * grid_y;
    STATS_RECORD.num_updated_units = 0;
    STATS_RECORD.num_updated_sketches = 0;
    STATS_RECORD.sum_qe = 0;
    STATS_RECORD.sum2_qe = 0;
    STATS_RECORD.num_live_units = 0;
    STATS_RECORD.enable_distance_computation_count = 0;
    STATS_RECORD.distance_computation_count = 0;
    STATS_RECORD.true_bmu_correctly_selected = 0;
    STATS_RECORD.true_bmu_correctly_selected_by_sketch = 0;
    STATS_RECORD.cost_bmu = 0;
    STATS_RECORD.cost_update = 0;
    STATS_RECORD.cost_filtering = 0;
    #ifdef MEASURE_TE
    STATS_RECORD.te_errors = 0;
    STATS_RECORD.te_total = 0;                 /* TE計測回数 */
    STATS_RECORD.te_dist_sum = 0;              /* 距離合計（平均用） */
    STATS_RECORD.te_dist_max = 0;              /* 最大距離 */
    for(int i = 0; i <= MAX_TE_DIST; i++) 
       STATS_RECORD.te_dist_hist[i] = 0;
    STATS_RECORD.te_dist_overflow = 0;         /* MAX_TE_DIST超え */
    #endif
}

void print_stats(void) {
    int epochs = STATS_RECORD.schedule.epochs;
    int num_inputs = STATS_RECORD.schedule.num_inputs;
    int bmu_count = epochs * num_inputs;
    int num_updated_units = STATS_RECORD.num_updated_units;
    int num_updated_sketches = STATS_RECORD.num_updated_sketches;
    printf("number of updates units = %d (%.2lf), number of updated sketches = %d (%.2lf)\n", 
            num_updated_units, (double)num_updated_units / bmu_count, num_updated_sketches, (double)num_updated_sketches / bmu_count);
    double ave_qe = STATS_RECORD.sum_qe / bmu_count;
    double std_qe = sqrt(fabs(STATS_RECORD.sum2_qe / bmu_count - ave_qe * ave_qe));
    int num_units = STATS_RECORD.num_units;
    int num_dead_units = num_units - STATS_RECORD.num_live_units;
    long long distance_computation_count = STATS_RECORD.distance_computation_count;
    printf("number of distance computation = %lld (%lld /bmu)\n", distance_computation_count, distance_computation_count / bmu_count);
    #ifdef REPORT_ANN_BMU
    int true_bmu_correctly_selected_by_sketch = STATS_RECORD.true_bmu_correctly_selected_by_sketch;
    int true_bmu_correctly_selected = STATS_RECORD.true_bmu_correctly_selected;
    int improved = true_bmu_correctly_selected - true_bmu_correctly_selected_by_sketch;
    printf("number of selected true BMU's = %d (%.2lf%%), improved by refinement = %d (%.2lf%%)\n",
        true_bmu_correctly_selected, 100.0 * true_bmu_correctly_selected / bmu_count, 
        improved, 100.0 * improved / bmu_count);
    #endif
    printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, num_dead_units, 100.0 * num_dead_units / num_units);
    printf("Cost = %.4lf (for bmu selection = %.4lf (%.4lf (ms/bmu)), (for filtering = %.4lf (%.4lf (ms/bmu)), for modifing som = %.4lf)\n", 
        STATS_RECORD.cost_bmu + STATS_RECORD.cost_update, STATS_RECORD.cost_bmu, 1000.0 * STATS_RECORD.cost_bmu / bmu_count, 
        STATS_RECORD.cost_filtering, STATS_RECORD.cost_filtering / bmu_count, STATS_RECORD.cost_update);
    #ifdef MEASURE_TE
    printf("TE = %d (%.2lf%%)", STATS_RECORD.te_errors, 100.0 * STATS_RECORD.te_errors / bmu_count);
    printf(", TE rate = %.6f", (double)STATS_RECORD.te_errors / STATS_RECORD.te_total);
    printf(", Mean grid dist = %.6f", (double)STATS_RECORD.te_dist_sum / STATS_RECORD.te_total);
    printf(", Max grid dist  = %lld", STATS_RECORD.te_dist_max);
    printf(", Overflow count = %lld\n", STATS_RECORD.te_dist_overflow);
 
    long d2=0, d3_5=0, d6_20=0, d21_100=0, d101p=0;
    for (int d=2; d<=MAX_TE_DIST; d++) {
        long c = STATS_RECORD.te_dist_hist[d];
        if (d == 2) d2 += c;
        else if (d <= 5) d3_5 += c;
        else if (d <= 20) d6_20 += c;
        else if (d <= 100) d21_100 += c;
        else d101p += c;
    }
    printf("\nTE distance summary:\n");
    printf("d=2       : %7ld (%.2f%%)\n", d2,      100.0*d2/STATS_RECORD.te_errors);
    printf("d=3-5     : %7ld (%.2f%%)\n", d3_5,    100.0*d3_5/STATS_RECORD.te_errors);
    printf("d=6-20    : %7ld (%.2f%%)\n", d6_20,   100.0*d6_20/STATS_RECORD.te_errors);
    printf("d=21-100  : %7ld (%.2f%%)\n", d21_100, 100.0*d21_100/STATS_RECORD.te_errors);
    printf("d>100     : %7ld (%.2f%%)\n", d101p,   100.0*d101p/STATS_RECORD.te_errors);
    #endif
}

#endif

/*
//    grid_t grid;            // ノードの格子座標（現状では不要だが，将来のため）
//    int selected;           // BMU として選択された回数
//    int num_updated;        // 学習時に更新された回数（実際には学習率が小さくて移動していなくても）
//    int label_count[10];    // BMU として選択した入力のラベルカウンター
//    int unknown_count;      // 未知ラベルカウンター 
//    double sum_qe;          // QE の合計
//    double sum2_qe;         // QE の2乗和
初期学習時：　最終ステージでの情報を記録して保存しておく．後で，学習の様子を確認するため．ファイル名は，拡張子以外は，SOMのファイル名と同じにしておく．
            追加学習のときは，この情報は使わない．
追加学習前：　ある程度の個数のテストデータをマップして，ユニットの選択回数 selected ，ラベルカウント label_count，を記録して，保存する．
追加学習時：　テストデータのマップ時の情報を起点として，保存していたものを読込んで，それに上書きして累積情報を記録する．
*/
void print_som_info(som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    int num_updated_units = 0;
    int total_selected = 0, num_live_units = 0, total_sqr_selected = 0;
    for(int y = 0; y < H; y++) 
        for(int x = 0; x < W; x++) {
            total_selected += INFO_OF(som, y, x).selected;
            total_sqr_selected += INFO_OF(som, y, x).selected * INFO_OF(som, y, x).selected;
            num_live_units += INFO_OF(som, y, x).selected > 0;
            num_updated_units += INFO_OF(som, y, x).num_updated > 0;
        }
    printf("Total number of inputs of training = %d, updated units %d (%.2lf%%), number of dead units = %d (%.2lf%%)\n", 
        total_selected, num_updated_units, 100.0 * num_updated_units / (H * W), 
        H * W - num_live_units, 100.0 * (H * W - num_live_units) / (H * W));
    double ave = (double)total_selected / (H * W);
    double std = sqrt(fabs(total_sqr_selected / (H * W) - ave * ave));
    printf("average number of selected = %.2lf (stdev = %.2lf)\n", ave, std);
    ave = (double)total_selected / num_live_units;
    std = sqrt(fabs(total_sqr_selected / num_live_units - ave * ave));
    printf("average number of selected for live units = %.2lf (stdev = %.2lf)\n", ave, std);

}

// SOM を初期化する．(grid_x = 0 のときは，weight と info は NULL)
som_t *new_som(int grid_x, int grid_y) {
    som_t *som = MALLOC(sizeof(som_t));
    som->grid_x = grid_x; som->grid_y = grid_y;
    if(grid_x > 0) {
        new_som_weight(som);
        new_som_info(som);
    } else {
        som->weight = NULL;
        som->info = NULL;
    }
    som->sketch = NULL;     // sketch を使うときだけ．
    return som;
}

// SOM の重みベクトル配列を初期化する．（som を介して用いること）（サイズは指定しておくように）
void new_som_weight(som_t *som) {
    const int W = som->grid_x; const int H = som->grid_y;
    som->weight = MALLOC(sizeof(vec_t) * H * W);
}

void free_som_weight(som_t *som) {
    const int W = som->grid_x; const int H = som->grid_y;
    if(som->weight != NULL) FREE(som->weight, sizeof(vec_t) * H * W);
    som->weight = NULL;
}

// som_info を割り当てて初期化する．
void new_som_info(som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    som->info = MALLOC(sizeof(som_info_t) * H * W);
    reset_som_info(som);
}

void free_som_info(som_t *som) {
    if(som->info != NULL) FREE(som->info, sizeof(sizeof(som_info_t) * som->grid_y * som->grid_x));
    som->info = NULL;
}

void free_som(som_t *som) {
    free_som_weight(som);
    free_som_info(som);
    if(som->sketch != NULL) FREE(som->sketch, sizeof(sketch_type) * som->grid_x * som->grid_y);
    FREE(som, sizeof(som_t));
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

// BMU 選択されたユニットの som 情報（選択回数，ラベルカウント，QE）を更新する．
// QE は，平方根を取る前のものを与えること（記録時に平方根を取る）．
void record_som_info_selected(som_info_t *info, int label, double qe) {
    info->selected++;
    if(label < 10) {
        info->label_count[label]++;
    } else {
        info->unknown_count++;
    }
    info->sum_qe += sqrt(qe);
    info->sum2_qe += qe;
}

void reset_som_info(som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            som_info_t *info = &som->info[IDX_OF_Y_X(W, y, x)];
            info->grid.x = x;
            info->grid.y = y;
            info->selected = 0;
            info->num_updated = 0;
            for(int label = 0; label < 10; label++) {
                info->label_count[label] = 0;
            }
            info->unknown_count = 0;
            info->sum_qe = 0;
            info->sum2_qe = 0;
        }
    }
}

// 通常の som の重みを compact_som の重み（uint8）にコピーする．
void copy_vec_to_uint8(ftr_element_type *u, vec_t v) {
    for(int i = 0; i < FTR_DIM; i++) {
        double w = v[i] + 0.5;
        u[i] = w < 0 ? 0 : (w > 255 ? 255 : (int)w); 
    }
}

double distance(const vec_t v1, const ftr_element_type *v2, int dim) {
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
if(STATS_RECORD.enable_distance_computation_count) STATS_RECORD.distance_computation_count++;
#endif
    return dist;
}

double ea_distance(const vec_t v1, const ftr_element_type *v2, double limit, int dim) {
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
if(STATS_RECORD.enable_distance_computation_count) STATS_RECORD.distance_computation_count++;
#endif
    return dist;
}

// 全ユニットの重みベクトル（double）から input（uint8）との距離が最小ももの BMU を求めて，その座標を返す． 
// Naive版：BMU正答率を調べるときに用いるためのもので，この下にある間引き無しのものを同一．

bmu_result_t select_bmu_naive(som_t *som, ftr_element_type *input) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    double min_dist = DBL_MAX;
    int bmu_x = -1, bmu_y = -1;
#ifdef MEASURE_TE
    double second_min = DBL_MAX;
    int second_x = -1, second_y = -1;
#endif

#ifdef ENABLE_STATS
    STATS_RECORD.enable_distance_computation_count = 0;
#endif

#if defined(_OPENMP) && NUM_THREADS > 1
#pragma omp parallel
{
    double local_min_dist = DBL_MAX;
    int local_min_x = -1, local_min_y = -1;
#ifdef MEASURE_TE
    double local_second_min = DBL_MAX;
    int local_second_x = -1, local_second_y = -1;
#endif

#pragma omp for nowait
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int idx = IDX_OF_Y_X(W, y, x);
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);

            if(d < local_min_dist) {
#ifdef MEASURE_TE
                local_second_min = local_min_dist;
                local_second_x   = local_min_x;
                local_second_y   = local_min_y;
#endif
                local_min_dist = d;
                local_min_x = x;
                local_min_y = y;
            }
            else if(d == local_min_dist && idx < IDX_OF_Y_X(W, local_min_y, local_min_x)) {
#ifdef MEASURE_TE
                local_second_min = local_min_dist;
                local_second_x   = local_min_x;
                local_second_y   = local_min_y;
#endif
                local_min_x = x;
                local_min_y = y;
            }
#ifdef MEASURE_TE
            else if(d < local_second_min || (d == local_second_min && idx < IDX_OF_Y_X(W, local_second_y, local_second_x))) {
                local_second_min = d;
                local_second_x = x;
                local_second_y = y;
            }
#endif
        }
    }

#pragma omp critical
    {
#ifndef MEASURE_TE
        if (local_min_dist < min_dist || (local_min_dist == min_dist &&
            IDX_OF_Y_X(W, local_min_y, local_min_x) < IDX_OF_Y_X(W, bmu_y, bmu_x))) {
            min_dist = local_min_dist;
            bmu_x = local_min_x;
            bmu_y = local_min_y;
        }
#else
        // 候補4つから上位2つを再選択
        double cand_dist[4] = { min_dist, second_min, local_min_dist, local_second_min };
        int cand_x[4] =      { bmu_x,    second_x,   local_min_x,    local_second_x };
        int cand_y[4] =      { bmu_y,    second_y,   local_min_y,    local_second_y };

        min_dist = DBL_MAX; second_min = DBL_MAX;
        bmu_x = bmu_y = -1; second_x = second_y = -1;

        for (int i = 0; i < 4; i++) {
            if (cand_x[i] < 0) continue;
            int idx = IDX_OF_Y_X(W, cand_y[i], cand_x[i]);

            if (cand_dist[i] < min_dist) {
                second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                min_dist = cand_dist[i]; bmu_x = cand_x[i]; bmu_y = cand_y[i];
            }
            else if (cand_dist[i] == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                bmu_x = cand_x[i]; bmu_y = cand_y[i];
            }
            else if(cand_dist[i] < second_min || (cand_dist[i] == second_min && idx < IDX_OF_Y_X(W, second_y, second_x))) {
                if (!(cand_x[i] == bmu_x && cand_y[i] == bmu_y)) {
                    second_min = cand_dist[i]; second_x = cand_x[i]; second_y = cand_y[i];
                }
            }
        }
#endif
    }
}
#else
// シングルスレッド版
for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
        double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
        int idx = IDX_OF_Y_X(W, y, x);

        if(d < min_dist) {
#ifdef MEASURE_TE
            second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
#endif
            min_dist = d; bmu_x = x; bmu_y = y;
        }
        else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
#ifdef MEASURE_TE
            second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
#endif
            bmu_x = x; bmu_y = y;
        }
#ifdef MEASURE_TE
        else if(d < second_min || (d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x))) {
            second_min = d; second_x = x; second_y = y;
        }
#endif
    }
}
#endif

#ifdef ENABLE_STATS
STATS_RECORD.enable_distance_computation_count = 1;

#ifdef MEASURE_TE
if (second_x >= 0) {
    int dx = abs(bmu_x - second_x); dx = dx < (W - dx) ? dx : (W - dx);
    int dy = abs(bmu_y - second_y); dy = dy < (H - dy) ? dy : (H - dy);
    int grid_dist = dx + dy;

    STATS_RECORD.te_total++;
    STATS_RECORD.te_dist_sum += grid_dist;
    if(grid_dist > STATS_RECORD.te_dist_max) STATS_RECORD.te_dist_max = grid_dist;
    if(grid_dist <= MAX_TE_DIST) STATS_RECORD.te_dist_hist[grid_dist]++;
    else STATS_RECORD.te_dist_overflow++;
    if(grid_dist != 1) STATS_RECORD.te_errors++;
}
#endif
#endif

return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y }, .qe = min_dist };
}

int visited[MAX_GRID_X * MAX_GRID_Y];

typedef struct {
    int idx;
    double dist;
} bmu_candidate_t;

#if GRID_STRIDE_EFFECTIVE == 1
// Without using SKETCH FILTERING && without GRID-STRIDE (間引き事前審査なし)
bmu_result_t select_bmu(som_t *som, ftr_element_type *input) {
    static int first = 1;
    if(first) {
        printf("select_bmu without using STRIDE\n"); first = 0;
    }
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
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
            int idx = IDX_OF_Y_X(W, y, x);
            if (d < min_dist || (d == min_dist && idx < IDX_OF_Y_X(W,bmu_y,bmu_x))) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
    #endif

    #if defined(ENABLE_STATS)
    STATS_RECORD.sum_qe += sqrt(min_dist);
    STATS_RECORD.sum2_qe += min_dist;
    #endif

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}
#else
// Without using SKETCH FILTERING && GRID_STRIDE（間引き事前審査後，近傍補正）
// GRID_STRIDE_EFFECTIVE = 間引く間隔，NUM_SEED_CANDIDATES = 事前審査を通過させる候補数（近傍補正対象）
// REFINE_STEPS = 近傍補正のステップ数
bmu_result_t select_bmu(som_t *som, ftr_element_type *input) {
    static int first = 1;
    if(first) {
        printf("select_bmu with STRIDE = %d, NUM_SEED_CANDIDATES = %d\n", GRID_STRIDE_EFFECTIVE, NUM_SEED_CANDIDATES); first = 0;
    }

    const int H = som->grid_y;
    const int W = som->grid_x;
    bmu_candidate_t candidates[NUM_SEED_CANDIDATES];
    for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
        candidates[i].dist = DBL_MAX;
        candidates[i].idx = -1;
    }

    // 粗探索（GRID_STRIDE_EFFECTIVE 毎のユニットのみ間引く）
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
                double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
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

    // 事前審査で求めた各候補の近傍（周囲ユニット）を精査
    double min_dist = candidates[0].dist;                                               // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].idx), bmu_y = IDX_TO_Y(W,candidates[0].idx);   // その格子座標    

    // GRID-STRIDE法で求めた事前審査で求めた候補が真のBMUかどうかを調べる．(実装の都合上，スケッチフィルタリングでの候補がBMUを見つけたことにする)
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first2 = 1;
        bmu_result_t true_bmu = { .grid.x = 0, .grid.y = 0, .qe = 0 };
        if(first2) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive\n");
        true_bmu = select_bmu_naive(som, input);
        if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
        }
    #endif

    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    int num_visited = 0;
//    printf("NUM_SEED_CANDIDAES selected:\n");
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx != -1) { visited[num_visited++] = candidates[c].idx; }
//        printf("c[%d]: idx = %d, y = %d, x = %d, dist = %.2lf\n", c, candidates[c].idx, IDX_TO_Y(W, candidates[c].idx), IDX_TO_X(W, candidates[c].idx), candidates[c].dist);
    }

//    #define PRINT_VISITED for(int v = 0; v < num_visited; v++) { printf("visited[%d]: idx = %d, y = %d, x = %d\n", v, visited[v], IDX_TO_Y(W, visited[v]), IDX_TO_X(W, visited[v])); }
//   PRINT_VISITED
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動かないはず．
        int cx = IDX_TO_X(W, candidates[c].idx);
        int cy = IDX_TO_Y(W, candidates[c].idx);
        int steps = REFINEMENT_STEPS_EFFECTIVE;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                int x = (cx + dx + W) % W; // トーラス対応
                int v, idx = IDX_OF_Y_X(W, y, x);
                for(v = 0; v < num_visited && idx != visited[v]; v++);
                if(v < num_visited) continue;   // すでに訪問済み
//                printf("DEBUG: y=%d x=%d -> idx=%d\n", y, x, idx);
                visited[num_visited++] = idx;
                double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
//        PRINT_VISITED
    }
//    getchar();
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
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
            if(d < min_dist) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
*/

    // GRID-STRIDE法で求めたBMUが真のBMUかどうかを調べる．
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected++;
        }
        first2 = 0;
    #endif


    #ifdef ENABLE_STATS
    STATS_RECORD.sum_qe += sqrt(min_dist);
    STATS_RECORD.sum2_qe += min_dist;
    #endif
    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}

#endif

#ifdef PIVOT_FILE
// SOM のユニットに対して，スケッチを用いた非対称距離によって上位を BMU 候補に選ぶ．
// GRID_STRIDE_EFFECTIVE == 1      => すべてのユニット
// GRID_STRIDE_EFFECTIVE == n >= 2 => n個置きに間引いたユニット
// まず，スケッチの非対称距離（priority）で上位（少ないほど上位）のもの NUM_K_FOR_BMU 個に候補を絞り込む．
// #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
//  =>  それぞれの8近傍を何段階か展開して，補正によって選び直す候補をリストを作成する（ここは直列）．
//      最後に，それから NUM_K_FOR_BMU 個を選んで，BMU候補として返す．
void select_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, som_t *som) {
    static int first = 1;
    const int H = som->grid_y;
    const int W = som->grid_x;
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    
    make_empty_kNN_buffer(knn);

    // スケッチによる候補選択時に，GRID_STRIDE_EFFECTIVE が2以上のときは，
    // REFINE_AT_SKETCH_FILTERING が定義されていれば，後で間引かれたスケッチを近傍補正で候補に加える．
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

    // ユニットのスケッチのpriorityを求める．
    #if defined(_OPENMP) && NUM_THREADS > 1
        if(first) { printf("select_bmu_candidates: GRID_STRIDE, Multi-Thread\n"); first = 0; }
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
            for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
                int idx = IDX_OF_Y_X(W, y, x);
                pr_table[idx] = priority(SKETCH_OF(som, y, x), qs);
            }
        }
    #else
        if(first) { printf("select_bmu_candidates: GRID_STRIDE, Single-Thread\n"); first = 0; }
        for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
            for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
                int idx = IDX_OF_Y_X(W, y, x);
                pr_table[idx] = priority(SKETCH_OF(som, y, x), qs);
            }
        }
    #endif

    // kNN_buffer に priority を idx とともに push（直列）して，上位を選択する．
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE){
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE){
            int idx = IDX_OF_Y_X(W, y, x);
            answer_type ans = { .data_num = idx, .dist = pr_table[idx] };
            push_kNN_buffer(&ans, knn);
            #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
            visited[idx] = 1;
            #endif
        }
    }
    flush_kNN_buffer(knn);

    #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
        // 間引かれたユニットによる候補に対して，近傍補正で候補に加える．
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
                                            .dist = priority(SKETCH_OF(som, ny, nx), qs) };
                        push_kNN_buffer(&ans_n, knn);
                    }
                }
            }
        }
        flush_kNN_buffer(knn);
    #endif
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);

}

// SOM 学習時（som_train_v2 の main から呼び出される）は，重みベクトルが double などで表現されているものを用いる．
// MAPIING 時には，重みベクトルは uint8 で表現されているものを用いる．
// いずれの場合も，重みベクトルは vec_t 型に統一されているので，問題ないはず．
// Multi thread と single-thread 共通
bmu_result_t select_bmu_by_sketch(som_t *som, ftr_element_type *input, pivot_type *pivot) {
    const int H = som->grid_y;
    const int W = som->grid_x;

    // input を質問とする priority 計算の準備
    struct_query_sketch qs;
    static query_type query;
    query.query_num++;
    query.ftr = input;
    set_query_sketch(&qs, &query, pivot);

    // SOM の全ユニットに対して，スケッチを用いた非対称距離によって上位 NUM_K_FOR_BMU 個を選ぶ．
    // ただし，GRID_STRIDE_EFFECTIVE > 1 のときは，間引いたユニットから選ぶ．
    // 検索対象のユニット数がNUM_K_FOR_BMUのときは，全部が候補になる（priority計算は無駄だけれど，そのままにする．
    static kNN_buffer *knn = NULL;
    if(knn == NULL) knn = new_kNN_buffer(NUM_K_FOR_BMU);
    select_bmu_candidates(knn, &qs, som);
    int num_k = NUM_K_FOR_BMU;
    if(knn->num < num_k) num_k = knn->num;

/*
    for(int k = 0; k < num_k - 1; k++) {
        int idx = knn->buff[k].data_num; 
        for(int j = k + 1; j < num_k; j++) {
            if(idx == knn->buff[j].data_num) {
                fprintf(stderr, "duplicated result in knn: knn->buff[%d].data_num = knn->buff[%d].data_num = %d\n", k, j, idx);
                fprintf(stderr, "knn->buff[%d].dist = %u, knn->buff[%d].dist = %u\n", k, knn->buff[k].dist, j, knn->buff[j].dist);
                getchar();
            }
        }
    }
*/
    // スケッチフィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first = 1;
        bmu_result_t true_bmu = { .grid.x = 0, .grid.y = 0, .qe = 0 };
        if(first) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive\n");
        true_bmu = select_bmu_naive(som, input);
        for(int k = 0; k < num_k; k++) {
            int x = IDX_TO_X(som->grid_x,knn->buff[k].data_num);
            int y = IDX_TO_Y(som->grid_x,knn->buff[k].data_num);
            if((x == true_bmu.grid.x) && (y == true_bmu.grid.y)) {
                STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
                break;
            }
        }
    #endif

    // まず，スケッチによって求めた候補ユニットからベクトル距離によって上位 NUM_SEED_CANDIDATES 個を選ぶ．
    // ここでは，NUM_SEED_CANDIDATES や NUM_SEED_CANDIDATES は小さいので，簡便軽量な方法で選択している．
    bmu_candidate_t candidates[NUM_SEED_CANDIDATES];
    for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
        candidates[i].dist = DBL_MAX;
        candidates[i].idx = -1;
    }

    // 粗探索：スケッチによって求めた候補（間引かれているかもしれない）から NUM_SEED_CANDIDATES 個に絞り込む．
    #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel
        {
            bmu_candidate_t local_candidates[NUM_SEED_CANDIDATES];
            for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
                local_candidates[i].dist = DBL_MAX;
                local_candidates[i].idx = -1;
            }

            #pragma omp for nowait
            for(int i = 0; i < num_k; i++) {
                int x = IDX_TO_X(W,knn->buff[i].data_num);
                int y = IDX_TO_Y(W,knn->buff[i].data_num);
                double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
                int idx = IDX_OF_Y_X(W,y,x);
                // top NUM_SEED_CANDIDATES 更新
                for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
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
        for(int k = 0; k < num_k; k++) {
            int x = IDX_TO_X(W,knn->buff[k].data_num);
            int y = IDX_TO_Y(W,knn->buff[k].data_num);
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
            int idx = IDX_OF_Y_X(W,y,x);
            for(int j = 0; j < NUM_SEED_CANDIDATES; j++) {
                if(d < candidates[j].dist || (d == candidates[j].dist && idx < candidates[j].idx) ) {
                    for(int shift = NUM_SEED_CANDIDATES - 1; shift > j; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[j].dist = d;
                    candidates[j].idx = IDX_OF_Y_X(W, y, x);
                    break;
                }
            }
        }
    #endif

    for(int c = 0; c < NUM_SEED_CANDIDATES - 1; c++) {
        int idx = candidates[c].idx;
        for(int d = c + 1; d < NUM_SEED_CANDIDATES; d++) {
            if(idx == candidates[d].idx) {
                fprintf(stderr, "duplicate seed! candidates[%d].idx = candidates[%d].idx = %d\n", c, d, idx);
            }
        }
    }
    

    // 各候補の周囲ユニットを精査
    double min_dist = candidates[0].dist;       // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].idx), bmu_y = IDX_TO_Y(W,candidates[0].idx);   // その格子座標
    #ifdef MEASURE_TE
        double second_min = candidates[1].dist; // 事前審査で見つけた2番目に小さい距離
        int second_x = IDX_TO_X(W,candidates[1].idx), second_y = IDX_TO_Y(W,candidates[1].idx);
    #endif

    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    int num_visited = 0;
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) { visited[num_visited++] = candidates[c].idx; }

    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動いていないはず．
        int cx = IDX_TO_X(W, candidates[c].idx);
        int cy = IDX_TO_Y(W, candidates[c].idx);
        const int steps = REFINEMENT_STEPS_EFFECTIVE;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
                int x = (cx + dx + W) % W; // トーラス対応
                int v, idx = IDX_OF_Y_X(W, y, x);
                for(v = 0; v < num_visited && idx != visited[v]; v++);
                if(v < num_visited) continue;   // すでに訪問済み
                visited[num_visited++] = idx;
                double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
				if(d < min_dist) {
				    #ifdef MEASURE_TE
				        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
				    #endif
				    min_dist = d;
				    bmu_x = x; bmu_y = y;
				} else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
				    // BMU tie-break は必ず行う
				    #ifdef MEASURE_TE
				        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
				    #endif
				    bmu_x = x; bmu_y = y;
				}
				#ifdef MEASURE_TE
                else if(idx != IDX_OF_Y_X(W, bmu_y, bmu_x) && (d < second_min ||(d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x)))) {
//				else if(d < second_min || (d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x))) {
				    second_min = d; second_x = x; second_y = y;
				}
				#endif

            }
        }
    }

    #if REFINEMENT_STEPS_EFFECTIVE > 0
    // REFINEMENT を行っているならば，最後にもう一度 bmu_x, bmu_y の近傍補正をしてみる（多くの場合は，すでに8近傍は訪問済みだが，余分なコストはほとんどかからない）
    int cx = bmu_x;
    int cy = bmu_y;
    for(int dy = -1; dy <= 1; dy++) {
        int y = (cy + dy + H) % H;
        for(int dx = -1; dx <= 1; dx++) {
            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
            int x = (cx + dx + W) % W;
            int v, idx = IDX_OF_Y_X(W,y,x);
            for(v = 0; v < num_visited && visited[v] != idx; v++);
            if(v < num_visited) continue;
            visited[num_visited++] = idx;
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
			if(d < min_dist) {
			    #ifdef MEASURE_TE
			        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
			    #endif
			    min_dist = d;
			    bmu_x = x; bmu_y = y;
			} else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
			    // BMU tie-break は必ず行う
			    #ifdef MEASURE_TE
			        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
			    #endif
			    bmu_x = x; bmu_y = y;
			}
			#ifdef MEASURE_TE
			else if(d < second_min || (d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x))) {
			    second_min = d; second_x = x; second_y = y;
			}
			#endif
        }
    }
    #endif

/*
    // 各候補の周囲ユニットを精査（ここで調べる候補数 NUM_SEED_CANDIDATES は大きくないので，直列処理）
    double min_dist = candidates[0].dist;                   // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].idx), bmu_y = IDX_TO_Y(W,candidates[0].idx);   // その格子座標    

    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    int num_visited = 0;
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) { visited[num_visited++] = candidates[c].idx; }

    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].idx < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動いていないはず．
        int cx = IDX_TO_X(W, candidates[c].idx);
        int cy = IDX_TO_Y(W, candidates[c].idx);
        const int steps = REFINEMENT_STEPS_EFFECTIVE;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
                int x = (cx + dx + W) % W; // トーラス対応
                int v, idx = IDX_OF_Y_X(W, y, x);
                for(v = 0; v < num_visited && idx != visited[v]; v++);
                if(v < num_visited) continue;   // すでに訪問済み
                visited[num_visited++] = idx;
                double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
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

    #if REFINEMENT_STEPS_EFFECTIVE > 0
    // REFINEMENT を行っているならば，最後にもう一度 bmu_x, bmu_y の近傍補正をしてみる（多くの場合は，すでに8近傍は訪問済みだが，余分なコストはほとんどかからない）
    int cx = bmu_x;
    int cy = bmu_y;
    for(int dy = -1; dy <= 1; dy++) {
        int y = (cy + dy + H) % H;
        for(int dx = -1; dx <= 1; dx++) {
            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
            int x = (cx + dx + W) % W;
            int v, idx = IDX_OF_Y_X(W,y,x);
            for(v = 0; v < num_visited && visited[v] != idx; v++);
            if(v < num_visited) continue;
            visited[num_visited++] = idx;
            double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
    #endif
*/

    #ifdef ENABLE_STATS
        #ifdef REPORT_ANN_BMU
            first = 0;
            if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
                STATS_RECORD.true_bmu_correctly_selected++;
            }
        #endif
        STATS_RECORD.sum_qe += sqrt(min_dist);
        STATS_RECORD.sum2_qe += sqrt(min_dist) * sqrt(min_dist);
        #ifdef MEASURE_TE
            // secondが有効なときのみ 
/*
            if (second_x >= 0) {
                int dx = abs(bmu_x - second_x);
                dx = dx < (W - dx) ? dx : (W - dx);
                int dy = abs(bmu_y - second_y);
                dy = dy < (H - dy) ? dy : (H - dy);
                int grid_dist = dx + dy;   // トーラスL1距離
                // ---- 統計更新 ---- 
                STATS_RECORD.te_total++;
                STATS_RECORD.te_dist_sum += grid_dist;
                if (grid_dist > STATS_RECORD.te_dist_max)
                    STATS_RECORD.te_dist_max = grid_dist;
                if (grid_dist <= MAX_TE_DIST)
                    STATS_RECORD.te_dist_hist[grid_dist]++;
                else
                    STATS_RECORD.te_dist_overflow++;
                // 従来のTE判定（4近傍）
                if (grid_dist != 1)
                    STATS_RECORD.te_errors++;
            }
*/
            if (second_x >= 0) {
                int dx = abs(bmu_x - second_x); dx = dx < (W - dx) ? dx : (W - dx);
                int dy = abs(bmu_y - second_y); dy = dy < (H - dy) ? dy : (H - dy);
                int grid_dist = dx + dy;

                STATS_RECORD.te_total++;
                STATS_RECORD.te_dist_sum += grid_dist;
                if(grid_dist > STATS_RECORD.te_dist_max) STATS_RECORD.te_dist_max = grid_dist;
                if(grid_dist <= MAX_TE_DIST) STATS_RECORD.te_dist_hist[grid_dist]++;
                else STATS_RECORD.te_dist_overflow++;
                if(grid_dist != 1) STATS_RECORD.te_errors++;
//                if(grid_dist == 0) {
//                    fprintf(stderr, "grid_dist = 0: (bmu_x, bmu_y) = (%d, %d), (second_x, second_y) = (%d, %d)\n", bmu_x, bmu_y, second_x, second_y);
//                    getchar();
//                }
            }
        #endif
    #endif

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}

/*
#else
// Single thread
// まず，スケッチの非対称距離（priority）で上位（少ないほど上位）のもの NUM_K_FOR_BMU 個に候補を絞り込む．
// それぞれで，8近傍補正によって，BMU 候補を選びなおす．
// 最後に，その最上位を選んで，BMU候補として返す．
bmu_result_t select_bmu_by_sketch(som_t *precise_som, compact_som_t *compact_som, pivot_type *pivot, ftr_element_type *input) {
    int H, W;
    if(precise_som != NULL) {
        H = precise_som->size_y;
        W = precise_som->size_x;
    } else {
        H = compact_som->size_y;
        W = compact_som->size_x;
    }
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
*/
#endif
// --- SOM のサイズ変更 grid_ = 2 * grid_ - 1 
void expand_som(som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    
    som_t *expanded_som = new_som(2 * W - 1, 2 * H - 1);

    for(int y = H - 1; y >= 0; y--) {
        for(int x = W - 1; x >= 0; x--) {
            for(int i = 0; i < FTR_DIM; i++) {
                //som->node[2 * y][2 * x].weight[i] = som->node[y][x].weight[i]; // ノードのベクトルをコピー
                WEIGHT_OF(expanded_som, 2 * y, 2 * x)[i] = WEIGHT_OF(som, y, x)[i];
            }
        }
    }

    // 横補間 (2y, 2x+1)
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W - 1; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                // som->node[2 * y][2 * x + 1].weight[i] = (som->node[2 * y][2 * x].weight[i] + som->node[2 * y][2 * x + 2].weight[i]) * 0.5;
                WEIGHT_OF(expanded_som, 2 * y, 2 * x + 1)[i] = 
                    (WEIGHT_OF(expanded_som, 2 * y, 2 * x)[i] + WEIGHT_OF(expanded_som, 2 * y, 2 * x + 2)[i]) * 0.5;
            }
        }
    }
    // 縦補間 (2y+1, 2x)
    for(int y = 0; y < H - 1; y++) {
        for(int x = 0; x < W; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                // som->node[2 * y + 1][2 * x].weight[i] = (som->node[2 * y][2 * x].weight[i] + som->node[2 * y + 2][2 * x].weight[i]) * 0.5;
                WEIGHT_OF(expanded_som, 2 * y + 1, 2 * x)[i] = 
                    (WEIGHT_OF(expanded_som, 2 * y, 2 * x)[i] + WEIGHT_OF(expanded_som, 2 * y + 2, 2 * x)[i]) * 0.5;
            }
        }
    }
    // 中央 (2y+1, 2x+1)
    for(int y = 0; y < H - 1; y++) {
        for(int x = 0; x < W - 1; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                // som->node[2 * y + 1][2 * x + 1].weight[i] = (som->node[2 * y + 1][2 * x].weight[i] + som->node[2 * y + 1][2 * x + 2].weight[i]) * 0.5;
                WEIGHT_OF(expanded_som, 2 * y + 1, 2 * x + 1)[i] = 
                    (WEIGHT_OF(expanded_som, 2 * y + 1, 2 * x)[i] + WEIGHT_OF(expanded_som, 2 * y + 1, 2 * x + 2)[i]) * 0.5;
            }
        }
    }

    free_som_weight(som);
    som->weight = expanded_som->weight;
    free_som_info(som);
    som->info = expanded_som->info;
    if(som->sketch != NULL) FREE(som->sketch, sizeof(sketch_type) * som->grid_x * som->grid_y);
    som->sketch = NULL;
    som->grid_x = expanded_som->grid_x;
    som->grid_y = expanded_som->grid_y;
    FREE(expanded_som, sizeof(som_t));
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

void update_neighbors(som_t *som, grid_t bmu, ftr_element_type *input, double eta, double sigma, pivot_type *pivot)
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

            // SOM ユニットの重み w を更新する．入力 input に少しだけ（度合は effect）近付ける．
            // w := w + effect * (input - w);
            for (int i = 0; i < FTR_DIM; i++) {
                WEIGHT_OF(som, y, x)[i] += effect * (input[i] - WEIGHT_OF(som, y, x)[i]);
            }
            if(pivot != NULL) {
                // スケッチを更新する．（weightの変化が微小で，uint8 の重みとして変化していないかもしれないが，さほどコストは大きくないので，更新?）
                #if SOM_DATA_TYPE == DATA_DOUBLE
                sketch_type sk = data_to_sketch_double(WEIGHT_OF(som, y, x), pivot);
                #elif SOM_DATA_TYPE == DATA_FLOAT
                sketch_type sk = data_to_sketch_float(WEIGHT_OF(som, y, x), pivot);
                #elif SOM_DATA_TYPE == DATA_UINT8
                sketch_type sk = data_to_sketch(WEIGHT_OF(som, y, x), pivot);
                #endif
                if(sk != SKETCH_OF(som, y, x)) {
                    SKETCH_OF(som, y, x) = sk;
                    #ifdef ENABLE_STATS
                    STATS_RECORD.num_updated_sketches++;
                    #endif
                }
            }
            #ifdef ENABLE_STATS
                INFO_OF(som, y, x).num_updated++;
                STATS_RECORD.num_updated_units++;
            #endif
        }
    }
}

/*
#ifdef PIVOT_FILE
void update_neighbors_som_and_compact_som(som_t *som, compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pivot, grid_t bmu, ftr_element_type *input, double eta, double sigma)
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
*/

void shuffle_weights(som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    vec_t *w = som->weight;
    int N = H * W;

    for (int i = N - 1; i > 0; --i) {
        int j = rand() % (i + 1);

        // swap w[i] and w[j]
        vec_t temp; 
        memcpy(temp, w[i], sizeof(w[i])); // temp = w[i];
        memcpy(w[i], w[j], sizeof(w[i])); // w[i] = w[j];
        memcpy(w[j], temp, sizeof(w[i])); // w[j] = temp;
    }
}

// 指数減衰関数
static double exp_decay(double start, int iter, int max_iter) {
    return start * exp(- (double)iter / (double)max_iter);
}

// 直線減衰関数
/*
double lin_decay(double start, int iter, int max_iter) {
    return start * (1.0 - (double)iter / (double)max_iter);
}
*/

void som_train(
    som_t *som,					// SOM構造体（ユニット重みを含む）
    work_for_mixing_data *work,	// 学習データ生成の作業域
    rng_t *rng_state,           // 乱数 state（合成データ用とは別の乱数用）     // 何が使う？
    pivot_type *pivot,			// スケッチのピボット
    SOMStage schedule		    // 学習スケジュール（エポック数，初期学習率，初期シグマ）
//    learning_stats *log_stats 	// ログ出力先（QE, BMU, 死んだユニットなど）
)
{
    const int W = som->grid_x;
    int epochs = schedule.epochs;
    int num_inputs = schedule.num_inputs;
    double eta0 = schedule.eta0;
    double sigma0 = schedule.sigma0;
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);

    rng_set_state(rng_state, rng_state);
    #ifdef ENABLE_STATS
    const int H = som->grid_y;
    reset_stats(schedule, W, H);
    STATS_RECORD.enable_distance_computation_count = 1;
    #endif

//    use_system("VmSize");

    double cost_bmu = 0, cost_update = 0;
    int epochs_effective = epochs;
    #ifdef SIGMA_DECAY_HALFWAY_STOP
    if(SIGMA_DECAY_HALFWAY_STOP > 1) epochs_effective *= SIGMA_DECAY_HALFWAY_STOP;
    fprintf(stderr, "SIGMA_DECAY_HALFWAY_STOP = %d: epochs = %d, epochs_effective for sigma decay = %d\n", SIGMA_DECAY_HALFWAY_STOP, epochs, epochs_effective);
    #endif
    for (int e = 0; e < epochs; e++) {
        double eta = exp_decay(eta0, e, epochs); // 学習率減衰
        double sigma = exp_decay(sigma0, e, epochs_effective); // 近傍幅減衰
        // ここで num_inputs 個の入力を学習させる．データはすべて合成データを使用．
        for (int sample_idx = 0; sample_idx < num_inputs; sample_idx++) {
            struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work);
            ftr_element_type *input = synthetic_ftr_id->ftr;
            // BMU 選択
            bmu_result_t bmu;
            clock_gettime(CLOCK_METHOD, &tp1);
            #ifdef PIVOT_FILE
                if(pivot !=NULL) {
                    bmu = select_bmu_by_sketch(som, input, pivot);
                } else {
                    bmu = select_bmu(som, input);
                }
            #else
                bmu = select_bmu(som, input);
            #endif
            clock_gettime(CLOCK_METHOD, &tp2);
            cost_bmu += e_time(&tp1, &tp2);

            // bmu の info（BMU に選ばれた回数やQE）を記録
            int bmu_idx = IDX_OF_Y_X(W, bmu.grid.y, bmu.grid.x);
            som->info[bmu_idx].selected++;
            #ifdef ENABLE_STATS
            if(som->info[bmu_idx].selected == 1) STATS_RECORD.num_live_units++;
            #endif
            som->info[bmu_idx].sum2_qe += bmu.qe;
            som->info[bmu_idx].sum_qe += sqrt(bmu.qe);

            // --- ノード更新 ---
            clock_gettime(CLOCK_METHOD, &tp1);
            update_neighbors(som, bmu.grid, input, eta, sigma, pivot);
            clock_gettime(CLOCK_METHOD, &tp2);
            cost_update += e_time(&tp1, &tp2);
        } // sample loop
    }
    int count_bmu = epochs * num_inputs;
    printf("epochs = %d, num_inputs = %d, count_bmu = %d\n", epochs, num_inputs, count_bmu);
    printf("cost for bmu = %.4lf (%.4lf (microsec/bmu)), cost for updating neighbors = %.4lf\n", cost_bmu,(double)1000000 * cost_bmu / count_bmu, cost_update);
    #ifdef ENABLE_STATS
    STATS_RECORD.cost_bmu = cost_bmu;
    STATS_RECORD.cost_update = cost_update;
    #endif
/*
    #ifdef REPORT_ANN_BMU
    if(stage >= switch_ANN_at) {
        fprintf(stderr, "stage = %d, switch_ANN_at = %d\n", stage, switch_ANN_at);
        int num_inputs = epochs * NUM_SAMPLES;
        int refined_by_neighbors = bmu_correctly_selected - bmu_correctly_selected_by_sketch;
        printf("number of inputs = %d, correctly selected bmu's = %d (%.2lf%%), bmu's by sketches = %d (%.2lf%%), refined bmu's = %d (%.2lf%%)\n", 
            num_inputs, bmu_correctly_selected, 100.0 * bmu_correctly_selected / num_inputs,
            bmu_correctly_selected_by_sketch, 100.0 * bmu_correctly_selected_by_sketch / num_inputs,
            refined_by_neighbors, 100.0 * refined_by_neighbors / num_inputs);
        refined_by_neighbors = true_bmu_correctly_selected - true_bmu_correctly_selected_by_sketch;
        printf("number of inputs = %d, correctly selected true bmu's = %d (%.2lf%%), true bmu's by sketches = %d (%.2lf%%), refined true bmu's = %d (%.2lf%%)\n", 
            num_inputs, true_bmu_correctly_selected, 100.0 * true_bmu_correctly_selected / num_inputs,
            true_bmu_correctly_selected_by_sketch, 100.0 * true_bmu_correctly_selected_by_sketch / num_inputs,
            refined_by_neighbors, 100.0 * refined_by_neighbors / num_inputs);
    }
    #endif
*/
/*
    #ifdef ENABLE_STATS
    int num_updated_units = STATS_RECORD.num_updated_units, num_updated_sketches = STATS_RECORD.num_updated_sketches;
    printf("number of modified units = %d (%.2lf), number of modified sketches = %d (%.2lf)\n", 
        num_updated_units, (double)num_updated_units / (epochs * num_inputs), num_updated_sketches, (double)num_updated_sketches / (epochs * num_inputs));
    double ave_qe;
    double std_qe;
    ave_qe = STATS_RECORD.sum_qe / count_bmu;
    std_qe = sqrt(fabs(STATS_RECORD.sum2_qe / count_bmu - ave_qe * ave_qe));
    int count_dead_units = STATS_RECORD.num_units - STATS_RECORD.num_live_units;
    printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / STATS_RECORD.num_units);
    #endif
*/
}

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

// BMU選択回数マップをPPMにして保存する

//typedef struct {
//    unsigned char r, g, b;
//} rgb_t;

/* ヒートマップ用カラー（低〜高） */
static const rgb_t heat_color[6] = {
    {  0,   0, 255},  // 青: 低
    {  0, 255, 255},  // シアン
    {  0, 255,   0},  // 緑
    {255, 255,   0},  // 黄
    {255, 128,   0},  // オレンジ
    {255,   0,   0}   // 赤: 高
};

void save_bmu_freq_map_ppm(const char *filename, const som_t *som) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) {
        perror("fopen");
        return;
    }

    /* P6 binary PPM */
    int W = som->grid_x, H = som->grid_y;
    int width = W * 2, height = H * 2; // 拡大表示
    fprintf(fp, "P6\n%d %d\n255\n", width, height);

    // 最大頻度を取得して正規化
    #define FREQ_OF(som,y,x) (som->info[IDX_OF_Y_X(W,y,x)].selected)
    int max_freq = 1;
    for (int y = 0; y < H; y++) 
        for(int x = 0; x < W; x++)
            if (FREQ_OF(som, y, x) > max_freq) max_freq = FREQ_OF(som, y, x);

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            rgb_t c = {0, 0, 0};
            int v = FREQ_OF(som, (y % H), (x % W));
            if(v > 0) {
                double ratio = (double)v / max_freq;
                int idx = (int)(ratio * (sizeof(heat_color)/sizeof(heat_color[0]) - 1));
                if (idx < 0) idx = 0;
                if (idx > 5) idx = 5;

                c = heat_color[idx];
            }
            fwrite(&c, 1, 3, fp);
        }
    }

    fclose(fp);
}

// som の weight を保存する．保存時は uint8 にする．
void save_som_weight(const char *filename, const som_t *som) {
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
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            #if SOM_DATA_TYPE == DATA_DOUBLE || SOM_DATA_TYPE == DATA_FLOAT
                unsigned char a[FTR_DIM];
                for(int i = 0; i < FTR_DIM; i++) {
                    int w = WEIGHT_OF(som, y, x)[i];
                    a[i] = w < 0 ? 0 : (w > 255 ? 255 : (int)w); 
                }
                fwrite(a, sizeof(unsigned char) * FTR_DIM, 1, fp);
            #else
                fwrite(WEIGHT_OF(som, y, x), sizeof(som_data_t) * FTR_DIM, 1, fp);
            #endif
        }
    }

    fclose(fp);
}

// ファイルから weight を読込む．
// Weight が割り当てられてなければ，割り当てる．
// weightが割り当てられていれば，大きさが合えば，そのまま使うが，サイズが異なれば，割り当て直す．
void load_som_weight(const char *filename, som_t *som) {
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

    if(som->weight == NULL) {
        som->grid_x = W; som->grid_y = H;
        fprintf(stderr, "new_som_weight: H = %d, W = %d\n", H, W);
        new_som_weight(som);
    } else if(som->grid_x != W || som->grid_y != H) {
        free_som_weight(som);
        som->grid_x = W; som->grid_y = H;
        new_som_weight(som);
    }

    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            #if SOM_DATA_TYPE == DATA_DOUBLE || SOM_DATA_TYPE == DATA_FLOAT
                unsigned char a[FTR_DIM];
                if(fread(a, sizeof(unsigned char) * dim, 1, fp) != 1) exit(1);
                for(int i = 0; i < FTR_DIM; i++) {
                    WEIGHT_OF(som, y, x)[i] = a[i];
                }
            #else
                if(fread(WEIGHT_OF(som,y,x), sizeof(unsigned char) * dim, 1, fp) != 1) exit(1);
            #endif
        }
    }
    fprintf(stderr, "load som OK: grid_x = %d, grid_y = %d\n", som->grid_x, som->grid_y);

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
// compact_som のinfo（selected, label）を保存． 
void save_som_info(const char *filename, const som_t *som) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) exit(1);

    // 幅・高さを先頭に保存
    fwrite(&som->grid_x, sizeof(int), 1, fp);
    fwrite(&som->grid_y, sizeof(int), 1, fp);

    // マップの info を順番に保存
    fwrite(som->info, sizeof(som_info_t) * som->grid_x * som->grid_y, 1, fp);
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
void load_som_info(const char *filename, som_t *som) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", filename);
        exit(1);
    }

    int H, W;
    if(fread(&W, sizeof(int), 1, fp) != 1) exit(1);
    if(fread(&H, sizeof(int), 1, fp) != 1) exit(1);
    if(som->grid_x == 0) {
        som->grid_x = W; som->grid_y = H;
        new_som_info(som);
    }
    if(W != som->grid_x || H != som->grid_y) {
        fprintf(stderr, "load_som_info: size confliction, request (%d, %d), in file (%d, %d)\n", som->grid_x, som->grid_y, W, H);
        exit(1);
    }
    if(som->info == NULL) new_som_info(som);
//    som_info_t *som_info = new_som_info(W, H);
    if(fread(som->info, sizeof(som_info_t) * W * H, 1, fp) != 1) exit(1);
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

/*
typedef struct {
    double mean;
    double stddev;
    double min;
    double max;
    double cv;
    size_t count_over_2sigma;
    size_t total;
} Stats;
*/
static inline size_t IDX(int y, int x, int W) {
    return ((size_t)y * W + x);
}

double L2_distance(
    const vec_t *w,
    int y1, int x1,
    int y2, int x2,
    int W
) {
    double s = 0.0;
    for (int d = 0; d < FTR_DIM; ++d) {
        double diff = (double)w[IDX(y1,x1,W)][d] -
                      (double)w[IDX(y2,x2,W)][d];
        s += diff * diff;
    }
    return sqrt(s);
}

Stats compute_neighbor_stats(
    const vec_t *w,
    int H, int W
) {
    size_t total = 0;
    double sum = 0.0;
    double minv = DBL_MAX;
    double maxv = 0.0;

    // ---- 1st pass: mean, min, max ----
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {

            int xr = (x + 1) % W;
            int yd = (y + 1) % H;

            double d1 = L2_distance(w, y, x, y, xr, W);
            double d2 = L2_distance(w, y, x, yd, x, W);

            double arr[2] = {d1, d2};

            for (int i = 0; i < 2; ++i) {
                double v = arr[i];
                sum += v;
                if (v < minv) minv = v;
                if (v > maxv) maxv = v;
                total++;
            }
        }
    }

    double mean = sum / total;

    // ---- 2nd pass: variance + 2σ ----
    double var = 0.0;
    size_t count2 = 0;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {

            int xr = (x + 1) % W;
            int yd = (y + 1) % H;

            double d1 = L2_distance(w, y, x, y, xr, W);
            double d2 = L2_distance(w, y, x, yd, x, W);

            double arr[2] = {d1, d2};

            for (int i = 0; i < 2; ++i) {
                double v = arr[i];
                double diff = v - mean;
                var += diff * diff;
            }
        }
    }

    var /= total;
    double stddev = sqrt(var);
    double upper = mean + 2.0 * stddev;
    double lower = mean - 2.0 * stddev;

    // ---- 3rd pass: ±2σ count ----
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {

            int xr = (x + 1) % W;
            int yd = (y + 1) % H;

            double d1 = L2_distance(w, y, x, y, xr, W);
            double d2 = L2_distance(w, y, x, yd, x, W);

            if (d1 < lower || d1 > upper) count2++;
            if (d2 < lower || d2 > upper) count2++;
        }
    }

    Stats s;
    s.mean = mean;
    s.stddev = stddev;
    s.min = minv;
    s.max = maxv;
    s.cv = stddev / mean;
    s.count_over_2sigma = count2;
    s.total = total;

    return s;
}

void print_neighbor_stats(Stats *s) {
    printf("Total edges: %zu", s->total);
    printf(", Mean: %.2f", s->mean);
    printf(", Stddev: %.2f", s->stddev);
    printf(", CV: %.2f", s->cv);
    printf(", Min: %.2f", s->min);
    printf(", Max: %.2f", s->max);
    printf(", Over ±2σ: %zu (%.2f%%)", s->count_over_2sigma, 100.0 * s->count_over_2sigma / s->total);
    printf(", Max/Mean: %.2f\n", s->max / s->mean);
}

/*
void print_bmu_histogram_bar(som_t *som, int bins)
{
    int U = som->grid_x * som->grid_y;
    if (U == 0) return;
    unsigned long max_hit = 0, total = 0, dead = 0;

    // 最大ヒット値を取得
    for (int i = 0; i < U; i++) {
        if (som->info[i].selected > max_hit)
            max_hit = som->info[i].selected;
        dead += som->info[i].selected == 0;
        total += som->info[i].selected;
    }
    if (max_hit == 0) {
        printf("All units have zero hits.\n");
        return;
    }

    unsigned long hist[bins];
    for (int i = 0; i < bins; i++) hist[i] = 0;

    // ヒストグラム作成
    for (int i = 0; i < U; i++) {
        unsigned long h = som->info[i].selected;
        int bin = (int)((double)h / max_hit * (bins - 1));
        hist[bin]++;
    }

    // ヒストグラム内で最大頻度を取得（棒のスケーリング用）
    unsigned long max_freq = 0;
    for (int i = 0; i < bins; i++) if (hist[i] > max_freq) max_freq = hist[i];

    const int max_bar_width = 60;
    printf("\n=== BMU Histogram (%d bins) ===\n", bins);
    printf("dead units = %d (%.2lf%%)\n", dead, 100.0 * dead / U);
    for (int i = 0; i < bins; i++) {
        int bar_len = 0;
        if (max_freq > 0)
            bar_len = (int)((double)hist[i] / max_freq * max_bar_width);
        printf("[%2d] %8lu (%5.1lf%%) | ", i, hist[i], 100.0 * hist[i] / U);
        for (int j = 0; j < bar_len; j++) printf("*");
        printf("\n");
    }
}
*/

void print_bmu_histogram_bar(som_t *som, int bins)
{
    int U = som->grid_x * som->grid_y;
    if (U == 0) return;

    // min/max取得
    unsigned long max_hit = 0;
    unsigned long min_hit = (unsigned long)-1;
    int dead = 0;
    for (int i = 0; i < U; i++) {
        unsigned long h = som->info[i].selected;
        if (h > max_hit) max_hit = h;
        if (h < min_hit) min_hit = h;
        if(h == 0) dead++;
    }
    if (max_hit == 0) {
        printf("All units have zero hits.\n");
        return;
    }

    unsigned long hist[bins];
    for (int i = 0; i < bins; i++) hist[i] = 0;

    // ヒストグラム作成
    for (int i = 0; i < U; i++) {
        unsigned long h = som->info[i].selected;
        int bin = (int)((double)(h - min_hit) /
                        (max_hit - min_hit + 1) * bins);
        if (bin >= bins) bin = bins - 1;
        hist[bin]++;
    }

    // 最大頻度
    unsigned long max_freq = 0;
    for (int i = 0; i < bins; i++)
        if (hist[i] > max_freq) max_freq = hist[i];

    const int max_bar_width = 60;

    printf("\n=== BMU Histogram with Ranges (%d bins) ===\n", bins);
    printf("dead units = %d (%.2lf%%)\n", dead, 100.0 * dead / U);
    printf("Hit range: %lu - %lu\n\n", min_hit, max_hit);

    for (int i = 0; i < bins; i++) {
        unsigned long range_start = min_hit + (max_hit - min_hit) * i / bins;
        unsigned long range_end   = min_hit + (max_hit - min_hit) * (i + 1) / bins;
        double percent = 100.0 * hist[i] / U;
        int bar_len = 0;
        if (max_freq > 0) bar_len = (int)((double)hist[i] / max_freq * max_bar_width);
        printf("[%2d] %5lu - %5lu : %6lu (%5.1f%%) | ",
               i, range_start, range_end,
               hist[i], percent);
        for (int j = 0; j < bar_len; j++) printf("*");
        printf("\n");
    }
}
