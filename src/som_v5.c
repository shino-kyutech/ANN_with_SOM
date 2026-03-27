// v5: MNIST以外（DEEP1BやPUBMED23）への対応

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "bit_op.h"
#include "ftr.h"
#include "sketch.h"
#include "e_time.h"
#include "som_v5.h"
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
    STATS_RECORD.priority_computation_count = 0;
    STATS_RECORD.true_bmu_correctly_selected = 0;
    STATS_RECORD.true_bmu_correctly_selected_by_sketch = 0;
    STATS_RECORD.true_bmu_selected_within_refinement_steps_by_sketch = 0;
    STATS_RECORD.cost_bmu = 0;
    STATS_RECORD.cost_update = 0;
    STATS_RECORD.cost_filtering = 0;
    STATS_RECORD.cost_priority = 0;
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
    long long priority_computation_count = STATS_RECORD.priority_computation_count;
    printf("number of distance computation = %lld (%lld /bmu)\n", distance_computation_count, distance_computation_count / bmu_count);
    printf("number of priority computation = %lld (%lld /bmu)\n", priority_computation_count, priority_computation_count / bmu_count);
    #ifdef REPORT_ANN_BMU
    int true_bmu_correctly_selected_by_sketch = STATS_RECORD.true_bmu_correctly_selected_by_sketch;
    int true_bmu_correctly_selected = STATS_RECORD.true_bmu_correctly_selected;
    int true_bmu_selected_within_refinement_steps_by_sketch = STATS_RECORD.true_bmu_selected_within_refinement_steps_by_sketch;
    int improved = true_bmu_correctly_selected - true_bmu_correctly_selected_by_sketch;
    printf("number of selected true BMU's = %d (%.2lf%%), improved by refinement = %d (%.2lf%%), selected within refinement steps = %d, (%.2lf%%)\n",
        true_bmu_correctly_selected, 100.0 * true_bmu_correctly_selected / bmu_count, 
        improved, 100.0 * improved / bmu_count, true_bmu_selected_within_refinement_steps_by_sketch, 100.0 * true_bmu_selected_within_refinement_steps_by_sketch / bmu_count);
    #endif
    printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, num_dead_units, 100.0 * num_dead_units / num_units);
    printf("Cost = %.4lf (for bmu selection = %.4lf (%.4lf (ms/bmu)), (for filtering = %.4lf (%.4lf (ms/bmu), for priority = %.4lf (%.4lf (ms/bmu))), for modifing som = %.4lf)\n", 
        STATS_RECORD.cost_bmu + STATS_RECORD.cost_update, STATS_RECORD.cost_bmu, 1000.0 * STATS_RECORD.cost_bmu / bmu_count, 
        STATS_RECORD.cost_filtering, 1000.0 * STATS_RECORD.cost_filtering / bmu_count, 
        STATS_RECORD.cost_priority,  1000.0 * STATS_RECORD.cost_priority / bmu_count, STATS_RECORD.cost_update);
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
    #ifdef MNIST
    int label_count[10] = {0};
    int unknown_count = 0;
    #endif
    for(int y = 0; y < H; y++) 
        for(int x = 0; x < W; x++) {
            total_selected += INFO_OF(som, y, x).selected;
            total_sqr_selected += INFO_OF(som, y, x).selected * INFO_OF(som, y, x).selected;
            num_live_units += INFO_OF(som, y, x).selected > 0;
            num_updated_units += INFO_OF(som, y, x).num_updated > 0;
            #ifdef MNIST
            for(int label = 0; label < 10; label++) {
                label_count[label] += INFO_OF(som, y, x).label_count[label];
            }
            unknown_count += INFO_OF(som, y, x).unknown_count;
            #endif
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
    #ifdef MNIST
    for(int label = 0; label < 10; label++) {
        printf("label_count[%2d] = %8d (%.1lf)\n", label, label_count[label], 100.0 * label_count[label] / total_selected);
    }
    printf("unknown_count = %d (%.1lf)\n", unknown_count, 100.0 *unknown_count / total_selected);
    #endif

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
    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
    som->bkt = NULL;
    #endif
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
    #ifdef PIVOT_FILE
    if(som->sketch != NULL) FREE(som->sketch, sizeof(sketch_type) * som->grid_x * som->grid_y);
    #endif
    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
    if(som->que != NULL) FREE(som->que, sizeof(struct_que_c2_n));
    free(som->bkt->bkt);
    free(som->bkt->idx);
    free(som->bkt);
    #endif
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
    #ifdef MNIST
    if(label < 10) {
        info->label_count[label]++;
    } else {
        info->unknown_count++;
    }
    #endif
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
            #ifdef MNIST
            for(int label = 0; label < 10; label++) {
                info->label_count[label] = 0;
            }
            info->unknown_count = 0;
            #endif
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

distance_t distance(const vec_t v1, const ftr_element_type * restrict v2, int dim) {
    distance_t dist = 0;
#if SOM_DIST_METHOD == DIST_L2
    for (int i = 0; i < dim; i++) {
        distance_t diff = (distance_t)v1[i] - (distance_t)v2[i];
        dist += diff * diff; // BMU探索では sqrt は不要
    }
#elif SOM_DIST_METHOD == DIST_L1
    for (int i = 0; i < dim; i++) {
        distance_t diff = (distance_t)v1[i] - (distance_t)v2[i];
        dist += (diff >= 0 ? diff : -diff);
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

bmu_result_t select_bmu_naive(const som_t *som, ftr_element_type *input) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    distance_t min_dist = DIST_MAX;
    int bmu_x = -1, bmu_y = -1;
    #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
    distance_t second_min = DIST_MAX;
    int second_x = -1, second_y = -1;
    #endif

    #ifdef ENABLE_STATS
    int before = STATS_RECORD.enable_distance_computation_count; // 元の状態を記憶
    STATS_RECORD.enable_distance_computation_count = 0; // この関数内での距離計算はカウントしないようにする．
    #endif
/*
#if defined(_OPENMP) && NUM_THREADS > 1
#pragma omp parallel
{
    distance_t local_min_dist = DIST_MAX;
    int local_min_x = -1, local_min_y = -1;
    #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
    distance_t local_second_min = DIST_MAX;
    int local_second_x = -1, local_second_y = -1;
    #endif

#pragma omp for
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int idx = IDX_OF_Y_X(W, y, x);
            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);

            if(d < local_min_dist) {
                #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
                local_second_min = local_min_dist;
                local_second_x   = local_min_x;
                local_second_y   = local_min_y;
                #endif
                local_min_dist = d;
                local_min_x = x;
                local_min_y = y;
            }
            else if(d == local_min_dist && idx < IDX_OF_Y_X(W, local_min_y, local_min_x)) {
                #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
                local_second_min = local_min_dist;
                local_second_x   = local_min_x;
                local_second_y   = local_min_y;
                #endif
                local_min_x = x;
                local_min_y = y;
            }
            #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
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
    #elif !defined(REPORT_ANN_BMU)
        // 候補4つから上位2つを再選択
        double cand_dist[4] = { min_dist, second_min, local_min_dist, local_second_min };
        int cand_x[4] =      { bmu_x,    second_x,   local_min_x,    local_second_x };
        int cand_y[4] =      { bmu_y,    second_y,   local_min_y,    local_second_y };

        min_dist = DIST_MAX; second_min = DIST_MAX;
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
*/
#if defined(_OPENMP) && NUM_THREADS > 1

#pragma omp parallel
{
    distance_t local_min_dist = DIST_MAX;
    int local_bmu_x = -1, local_bmu_y = -1;

    #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
    distance_t local_second_min = DIST_MAX;
    int local_second_x = -1, local_second_y = -1;
    #endif

    #pragma omp for
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {

            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
            int idx = IDX_OF_Y_X(W, y, x);

            // --- ここはシングル版そのまま ---
            if (local_bmu_x < 0 || d < local_min_dist) {
                #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
                local_second_min = local_min_dist;
                local_second_x = local_bmu_x;
                local_second_y = local_bmu_y;
                #endif

                local_min_dist = d;
                local_bmu_x = x;
                local_bmu_y = y;
            }
            else if (d == local_min_dist &&
                     idx < IDX_OF_Y_X(W, local_bmu_y, local_bmu_x)) {

                #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
                local_second_min = local_min_dist;
                local_second_x = local_bmu_x;
                local_second_y = local_bmu_y;
                #endif

                local_bmu_x = x;
                local_bmu_y = y;
            }
            #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
            else if (local_second_x < 0 ||
                     d < local_second_min ||
                     (d == local_second_min &&
                      idx < IDX_OF_Y_X(W, local_second_y, local_second_x))) {

                local_second_min = d;
                local_second_x = x;
                local_second_y = y;
            }
            #endif
        }
    }

    // --- ここで1回だけ安全にマージ ---
    #pragma omp critical
    {
        if (local_bmu_x >= 0) {

            int local_idx = IDX_OF_Y_X(W, local_bmu_y, local_bmu_x);

            if (bmu_x < 0 ||
                local_min_dist < min_dist ||
                (local_min_dist == min_dist &&
                 local_idx < IDX_OF_Y_X(W, bmu_y, bmu_x))) {

                #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
                // globalのsecondは一旦押し下げる
                second_min = min_dist;
                second_x = bmu_x;
                second_y = bmu_y;
                #endif

                min_dist = local_min_dist;
                bmu_x = local_bmu_x;
                bmu_y = local_bmu_y;
            }
            #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
            else if (local_second_x >= 0) {

                int local_second_idx = IDX_OF_Y_X(W, local_second_y, local_second_x);

                if (second_x < 0 ||
                    local_second_min < second_min ||
                    (local_second_min == second_min &&
                     local_second_idx < IDX_OF_Y_X(W, second_y, second_x))) {

                    // BMUと同じなら除外
                    if (!(local_second_x == bmu_x && local_second_y == bmu_y)) {
                        second_min = local_second_min;
                        second_x = local_second_x;
                        second_y = local_second_y;
                    }
                }
            }
            #endif
        }
    }
}

#else
// シングルスレッド版
for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
        int idx = IDX_OF_Y_X(W, y, x);

        if(d < min_dist) {
            #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
            second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
            #endif
            min_dist = d; bmu_x = x; bmu_y = y;
        }
        else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
            #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
            second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
            #endif
            bmu_x = x; bmu_y = y;
        }
        #if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
        else if(d < second_min || (d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x))) {
            second_min = d; second_x = x; second_y = y;
        }
        #endif
    }
}
#endif

#ifdef ENABLE_STATS
STATS_RECORD.enable_distance_computation_count = before; // 元の状態に戻す．

#if defined(MEASURE_TE) && !defined(REPORT_ANN_BMU)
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

// unsigned long long visited[(MAX_GRID_X * MAX_GRID_Y + WORD_SIZE -1) / WORD_SIZE ];

/*
typedef struct {
    int idx;
    distance_t dist;
} bmu_candidate_t;
*/

#if GRID_STRIDE_EFFECTIVE == 1
// Without using SKETCH FILTERING && without GRID-STRIDE (間引き事前審査なし)
bmu_result_t select_bmu(const som_t *som, ftr_element_type *input) {
    static int first = 1;
    if(first) {
        printf("select_bmu without using STRIDE\n"); first = 0;
    }
    const int H = som->grid_y;
    const int W = som->grid_x;
    distance_t min_dist = DIST_MAX;
    int bmu_x = -1, bmu_y = -1;

    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel
    {
        distance_t local_min_dist = DIST_MAX;
        int local_min_x = -1;
        int local_min_y = -1;

        #pragma omp for nowait
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
bmu_result_t select_bmu(const som_t *som, ftr_element_type *input) {
    static int first = 1;
    if(first) {
        printf("select_bmu with STRIDE = %d, NUM_SEED_CANDIDATES = %d\n", GRID_STRIDE_EFFECTIVE, NUM_SEED_CANDIDATES); first = 0;
    }

    const int H = som->grid_y;
    const int W = som->grid_x;
    answer_type candidates[NUM_SEED_CANDIDATES];
    for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
        candidates[i].dist = UINT_MAX;
        candidates[i].data_num = -1;
    }

    // 粗探索（GRID_STRIDE_EFFECTIVE 毎のユニットのみ間引く）
    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel
    {
        answer_type local_candidates[NUM_SEED_CANDIDATES];
        for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
            local_candidates[i].dist = UINT_MAX;
            local_candidates[i].data_num = -1;
        }

        #pragma omp for nowait
        for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
            for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                // top NUM_SEED_CANDIDATES 更新
                for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                    int idx = IDX_OF_Y_X(W,y,x);
                    if(d < local_candidates[k].dist || (d == local_candidates[k].dist && idx < local_candidates[k].data_num)) {
                        for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                            local_candidates[shift] = local_candidates[shift - 1];
                        }
                        local_candidates[k].dist = d;
                        local_candidates[k].data_num = idx;
                        break;
                    }
                }
            }
        }

        #pragma omp critical
        {
            for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                dist_type d = local_candidates[k].dist;
                if(d >= UINT_MAX) continue;
                for(int m = 0; m < NUM_SEED_CANDIDATES; m++) {
                    if(d < candidates[m].dist || (d == candidates[m].dist && local_candidates[k].data_num < candidates[m].data_num)) {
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
            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
            for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                int idx = IDX_OF_Y_X(W,y,x);
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num) ) {
                    for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }
    }
    #endif

    // GRID-STRIDE法で求めた事前審査で求めた候補が真のBMUかどうかを調べる．(実装の都合上，スケッチフィルタリングでの候補がBMUを見つけたことにする)
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first2 = 1;
        bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
        if(first2) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive\n");
        true_bmu = select_bmu_naive(som, input);
        if((IDX_TO_X(W,candidates[0].data_num) == true_bmu.grid.x) && (IDX_TO_Y(W,candidates[0].data_num) == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
        }
    #endif
/*
    // 事前審査で求めた各候補の近傍（周囲ユニット）を精査
    double min_dist = candidates[0].dist;                                               // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].data_num), bmu_y = IDX_TO_Y(W,candidates[0].data_num);   // その格子座標    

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
    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    CLEAR_VISITED(vtbl);
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].data_num != -1) { SET_VISITED(vtbl, candidates[c].data_num); }
    }

    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].data_num < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動かないはず．
        int cx = IDX_TO_X(W, candidates[c].data_num);
        int cy = IDX_TO_Y(W, candidates[c].data_num);
        int steps = REFINEMENT_STEPS_EFFECTIVE;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                int x = (cx + dx + W) % W; // トーラス対応
                int idx = IDX_OF_Y_X(W, y, x);
                if(IS_VISITED(vtbl, idx)) continue;
                SET_VISITED(vtbl, idx);
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
    // ここで，最後にもう一度，近傍補正行う．
    // 上で求めた bmu_x, bmu_y の8近傍を見てみる．
    for(int dy = -1; dy <= 1; dy++) {
        int y = (bmu_y + dy + H) % H; // トーラス対応
        for(int dx = -1; dx <= 1; dx++) {
            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
            int x = (bmu_x + dx + W) % W; // トーラス対応
            int idx = IDX_OF_Y_X(W, y, x);
            if(IS_VISITED(vtbl, idx)) continue;
            SET_VISITED(vtbl, idx);
            double d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
*/

    bmu_result_t dummy;
    bmu_result_t refined_bmu = refine_seeds(som, input, candidates, NUM_SEED_CANDIDATES, &dummy);
    // GRID-STRIDE法で求めたBMUが真のBMUかどうかを調べる．
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
//    printf("true_bmu = (%d, %d), refined_bmu = (%d, %d)\n", true_bmu.grid.x, true_bmu.grid.y, refined_bmu.grid.x, refined_bmu.grid.y); getchar();
//        if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
        if((refined_bmu.grid.x == true_bmu.grid.x) && (refined_bmu.grid.y == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected++;
        }
        first2 = 0;
    #endif


//    #ifdef ENABLE_STATS
//    STATS_RECORD.sum_qe += sqrt(min_dist);
//    STATS_RECORD.sum2_qe += min_dist;
//    #endif
//    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
    #ifdef ENABLE_STATS
    STATS_RECORD.sum_qe += sqrt(refined_bmu.qe);
    STATS_RECORD.sum2_qe += refined_bmu.qe;
    #endif
    return refined_bmu;
}

#endif

#ifndef NUM_K_FOR_BMU
#define NUM_K_FOR_BMU 100
#endif

// 事前審査（GRID-STRIDE法で間引いたユニットから選択）で求めた各SEED候補の近傍（周囲ユニット）を精査
bmu_result_t refine_seeds(const som_t *som, const ftr_element_type *input, const answer_type candidates[], const int num_seeds, bmu_result_t *second_bmu)
{
    const int H = som->grid_y, W = som->grid_x;
    double min_dist = candidates[0].dist;                                               // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].data_num), bmu_y = IDX_TO_Y(W,candidates[0].data_num);   // その格子座標    
    #ifdef MEASURE_TE
        distance_t second_min = candidates[1].dist; // 事前審査で見つけた2番目に小さい距離
        int second_x = IDX_TO_X(W,candidates[1].data_num), second_y = IDX_TO_Y(W,candidates[1].data_num);
    #endif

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
    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    CLEAR_VISITED(vtbl);
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].data_num != -1) { SET_VISITED(vtbl, candidates[c].data_num); }
    }

    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
        if(candidates[c].data_num < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動かないはず．
        int cx = IDX_TO_X(W, candidates[c].data_num);
        int cy = IDX_TO_Y(W, candidates[c].data_num);
        int steps = REFINEMENT_STEPS_EFFECTIVE;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                int x = (cx + dx + W) % W; // トーラス対応
                int idx = IDX_OF_Y_X(W, y, x);
                if(IS_VISITED(vtbl, idx)) continue;
                SET_VISITED(vtbl, idx);
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                if(d < min_dist) {
                    #ifdef MEASURE_TE
                        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                    #endif
                    min_dist = d;
                    bmu_x = x;
                    bmu_y = y;
                } else if(d == min_dist && (IDX_OF_Y_X(W, y, x) < IDX_OF_Y_X(W, bmu_y, bmu_x))) {
                    #ifdef MEASURE_TE
                        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                    #endif
                    bmu_x = x;
                    bmu_y = y;
                }
                #ifdef MEASURE_TE
                else if(idx != IDX_OF_Y_X(W, bmu_y, bmu_x) && (d < second_min ||(d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x)))) {
                    second_min = d; second_x = x; second_y = y;
                }
                #endif
            }
        }
    }
    // ここで，最後にもう一度，近傍補正行う．
    // 上で求めた bmu_x, bmu_y の8近傍を見てみる．
    for(int dy = -1; dy <= 1; dy++) {
        int y = (bmu_y + dy + H) % H; // トーラス対応
        for(int dx = -1; dx <= 1; dx++) {
            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
            int x = (bmu_x + dx + W) % W; // トーラス対応
            int idx = IDX_OF_Y_X(W, y, x);
            if(IS_VISITED(vtbl, idx)) continue;
            SET_VISITED(vtbl, idx);
            double d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
            if(d < min_dist) {
                #ifdef MEASURE_TE
                    second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                #endif
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            } else if(d == min_dist && (IDX_OF_Y_X(W, y, x) < IDX_OF_Y_X(W, bmu_y, bmu_x))) {
                #ifdef MEASURE_TE
                    second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                #endif
                bmu_x = x;
                bmu_y = y;
            }
            #ifdef MEASURE_TE
            else if(d < second_min || (d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x))) {
                second_min = d; second_x = x; second_y = y;
            }
            #endif
        }
    }
    #ifdef MEASURE_TE
    second_bmu->grid.x = second_x; second_bmu->grid.y = second_y; second_bmu->qe = second_min;
    #endif
    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}

#ifdef PIVOT_FILE

#ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
struct_bucket *new_bucket_for_som(som_t *som)
// version 2.0 (using arrays only idx and bucket)
{
	const int H = som->grid_y, W = som->grid_x;
	#ifdef GRID_STRIDE_EFFECTIVE
	const int stride = GRID_STRIDE_EFFECTIVE;
	#else
	const int stride = 1;
	#endif
	const int num_data = ((H + stride - 1) / stride) * ((W + stride -1 ) / stride);
	struct_bucket *b = (struct_bucket *)malloc(sizeof(struct_bucket));
    printf("new_bucket_for_som: num_data = %d\n", num_data);
	b->num_data = num_data;
	// つぎの二つのメンバは，ここでは未使用
	b->ftr_data = NULL;
	b->sk = NULL; 

	b->idx = (int *)malloc(sizeof(int) * num_data);
	b->bkt = (int *)calloc((1ULL << PJT_DIM) + 2, sizeof(int));

	int *bucket = b->bkt + 1;
	for(int y = 0; y < H; y += stride)
		for(int x = 0; x < W; x += stride)
			bucket[SKETCH_OF(som, y, x) + 1U]++;
	for(long i = 0; i < (1L << PJT_DIM); i++) bucket[i + 1] += bucket[i];
	for(int y = 0; y < H; y += stride)
		for(int x = 0; x < W; x += stride)
			b->idx[(long)bucket[SKETCH_OF(som, y, x)]++] = IDX_OF_Y_X(W, y, x);
	b->num_nonempty_buckets = 0;
	for(long s = 0; s < (1L << PJT_DIM); s++) {
		b->num_nonempty_buckets += (b->bkt[s + 1] - b->bkt[s] > 0);
	}
	// これ以降で設定している sk_num は，たぶん使っていないと思うので，NULLにしても良さそう．
    b->sk_num = NULL;
    return b;
}

#endif
// SOM のユニットに対して，スケッチを用いた非対称距離によって上位を BMU 候補に選ぶ．
// GRID_STRIDE_EFFECTIVE == 1      => すべてのユニット
// GRID_STRIDE_EFFECTIVE == n >= 2 => n個置きに間引いたユニット
// まず，スケッチの非対称距離（priority）で上位（少ないほど上位）のもの NUM_K_FOR_BMU 個に候補を絞り込む．
// #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
//  =>  それぞれの8近傍を何段階か展開して，補正によって選び直す候補をリストを作成する（ここは直列）．
//      最後に，それから NUM_K_FOR_BMU 個を選んで，BMU候補として返す．
void select_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, const som_t *som) {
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
    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    CLEAR_VISITED(vtbl);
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
    struct timespec tp3, tp4;
    clock_gettime(CLOCK_METHOD, &tp3);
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
    clock_gettime(CLOCK_METHOD, &tp4);
    #ifdef ENABLE_STATS
    STATS_RECORD.cost_priority += e_time(&tp3, &tp4);
    STATS_RECORD.priority_computation_count += (H / GRID_STRIDE_EFFECTIVE) * (W / GRID_STRIDE_EFFECTIVE);
    #endif

    // kNN_buffer に priority を idx とともに push（直列）して，上位を選択する．
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE){
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE){
            int idx = IDX_OF_Y_X(W, y, x);
            answer_type ans = { .data_num = idx, .dist = pr_table[idx] };
            push_kNN_buffer(&ans, knn);
            #if GRID_STRIDE_EFFECTIVE >= 2 && defined(REFINE_AT_SKETCH_FILTERING)
            SET_VISITED(vtbl, idx);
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
                    if(!IS_VISITED(vtbl, nidx)){
                        SET_VISITED(vtbl, nidx);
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
    #ifdef ENABLE_STATS
    STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
    #endif
}

static inline int torus_L1(int x, int y, int tx, int ty, int W, int H)
{
    int dx = abs(x - tx);
    if (dx > W - dx) dx = W - dx;

    int dy = abs(y - ty);
    if (dy > H - dy) dy = H - dy;

    return dx + dy;
}

// スケッチフィルタリングで候補を求める（列挙法と走査法）
// 求めた NUM_K_FOR_BMU 個の候補は，candidates に格納する．
// 列挙法は，ENUMERATION_BY_SINGLE_THREAD_ONLY のみ対応．並列化版は未完成．
void select_candidates_by_sketch_filtering(const som_t *som, ftr_element_type *input, const pivot_type *pivot, answer_type candidates[], bmu_result_t true_bmu) {
//    const int H = som->grid_y;
//    const int W = som->grid_x;
//    #ifdef NUM_THREADS
//    const int nt = NUM_THREADS;
//    #else
//    const int nt = 1;
//    #endif
    // input を質問とする priority 計算の準備
    struct_query_sketch qs;
    static query_type query = {.query_num = 0, .ftr = NULL};
    query.query_num++;
    query.ftr = input;
    set_query_sketch(&qs, &query, pivot);

    // スケッチを用いた非対称距離によって上位 NUM_K_FOR_BMU 個を選ぶ．
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
        // 列挙法を用いる．
        static interval_list *ivl = NULL;
        static int fst = 1;
        #ifdef ENUMERATION_BY_SINGLE_THREAD_ONLY
        int nt_for_enumeration = 1;
        #else
        int nt_for_enumeration = NUM_THREADS;
        #endif
        if(ivl == NULL) ivl = new_interval_list(nt_for_enumeration, NUM_K_FOR_BMU);
        if(fst) { fprintf(stderr, "filtering_by_sketch_enumeration_c2_n_interval (nt for enumeration = %d) ... ", nt_for_enumeration);}
        int nc = filtering_by_sketch_enumeration_c2_n_interval(&qs, som->bkt, som->que, ivl, NUM_K_FOR_BMU);
        if(fst) { fprintf(stderr, "OK: nc = %d\n", nc);}
        fst=0;

        // 求めた候補を candidates に格納．区間表現を用いる列挙法では，目標より多く候補が求められている（priorityが同じものが複数ある場合）が，ここでは，目標数だけを格納する．
        int num_candidates = 0;
        for(int t = 0; t < ivl->nt && num_candidates < NUM_K_FOR_BMU; t++) {
            interval *list = ivl->list + t * ivl->size; // 区間リスト（一本のlistをsize個ごとに区切ってそれぞれをスレッドで用いる）
            int lg = ivl->lg[t];                        // 区間数
            for(int a = 0; a < lg && num_candidates < NUM_K_FOR_BMU; a++) {
                for(int z = list[a].start; z < list[a].start + list[a].run && num_candidates < NUM_K_FOR_BMU; z++) {
                    int idx = som->bkt->idx[z];
                    candidates[num_candidates++].data_num = idx;
                    // candidates[num_candidates++].dist = unknown; // ここでは，未定のまま．
                }
            }
        }
        // フィルタリングで求めた個数が目標に達していないことは，まずないはず．でも，念のため，不足しているなら，無効の候補 idx として -1 を格納しておく．
        while(num_candidates < NUM_K_FOR_BMU) {
            candidates[num_candidates++].data_num = -1;
        }
    #else
        // 対象ユニットの全数走査で行う．
        // SOM の全ユニットに対して，スケッチを用いた非対称距離によって上位 NUM_K_FOR_BMU 個を選ぶ．
        // ただし，GRID_STRIDE_EFFECTIVE > 1 のときは，間引いたユニットから選ぶ．
        // 検索対象のユニット数がNUM_K_FOR_BMUのときは，全部が候補になる（priority計算は無駄だけれど，そのままにする．
        static kNN_buffer *knn = NULL;
        if(knn == NULL) knn = new_kNN_buffer(NUM_K_FOR_BMU);
        select_bmu_candidates(knn, &qs, som);
        int num_k = NUM_K_FOR_BMU;
        if(knn->num < num_k) num_k = knn->num;

        // 求めた候補を candidates に格納．
        int num_candidates = 0;
        for(num_candidates = 0; num_candidates < num_k; num_candidates++) {
            candidates[num_candidates] = knn->buff[num_candidates];
        }
        // フィルタリングで求めた個数が目標に達していないことは，まずないはず．でも，念のため，不足しているなら，無効の候補 idx として -1 を格納しておく．
        while(num_candidates < NUM_K_FOR_BMU) {
            candidates[num_candidates++].data_num = -1;
        }
    #endif
    clock_gettime(CLOCK_METHOD, &tp2);
    #ifdef ENABLE_STATS
    STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
    #endif

    // 念のため，候補に重複がないかをチェック
    for(int c = 0; c < NUM_SEED_CANDIDATES - 1; c++) {
        int idx = candidates[c].data_num;
        if(idx < 0) continue;
        for(int d = c + 1; d < NUM_SEED_CANDIDATES; d++) {
            if(idx == candidates[d].data_num) {
                fprintf(stderr, "duplicate seed! candidates[%d].data_num = candidates[%d].data_num = %d\n", c, d, idx); getchar();
            }
        }
    }

    // スケッチフィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        // true_bmu_grid.x = -1 --> dummy，正答率は調べない．
        if(true_bmu.grid.x  >= 0) {
            int within_steps = 0;
            for(int z = 0; z < NUM_K_FOR_BMU; z++) {
                int idx = candidates[z].data_num;
                if(idx < 0) continue;
                int x = IDX_TO_X(som->grid_x, idx);
                int y = IDX_TO_Y(som->grid_x, idx);
                if(torus_L1(x, y, true_bmu.grid.x, true_bmu.grid.y, som->grid_x, som->grid_y) <= REFINEMENT_STEPS_EFFECTIVE) {
                    within_steps = 1;
                }
                if((x == true_bmu.grid.x) && (y == true_bmu.grid.y)) {
                    STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
                    break;
                }
            }
            if(within_steps) STATS_RECORD.true_bmu_selected_within_refinement_steps_by_sketch++;
        } 
    #endif 
}

// candidates に格納されている候補から，実距離によって上位（距離が近いもの）を選ぶ．
void select_seed_candidates(const som_t *som, ftr_element_type *input, answer_type candidates[], int num_candiadtes, int num_seeds) {

    for(int i = 0; i < num_candiadtes; i++) {
        if(candidates[i].data_num < 0) {
            candidates[i].dist = UINT_MAX;
        } else {
            candidates[i].dist = distance(som->weight[candidates[i].data_num], input, FTR_DIM);
        }
    }
    quick_sort_answer(candidates, 0, num_candiadtes - 1);

}

// SOM 学習時（som_train_v2 の main から呼び出される）は，重みベクトルが double などで表現されているものを用いる．
// MAPIING 時には，重みベクトルは uint8 で表現されているものを用いる．
// いずれの場合も，重みベクトルは vec_t 型に統一されているので，問題ないはず．
// Multi thread と single-thread 共通
bmu_result_t select_bmu_by_sketch(const som_t *som, ftr_element_type *input, pivot_type *pivot) {
//    const int H = som->grid_y;
//    const int W = som->grid_x;
//    #ifdef NUM_THREADS
//    const int nt = NUM_THREADS;
//    #else
//    const int nt = 1;
//    #endif
/*
    // input を質問とする priority 計算の準備
    struct_query_sketch qs;
    static query_type query = {.query_num = 0, .ftr = NULL};
    query.query_num++;
    query.ftr = input;
    set_query_sketch(&qs, &query, pivot);

    // スケッチを用いた非対称距離によって上位 NUM_K_FOR_BMU 個を選ぶ．
    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
        // 列挙法を用いる．
        struct timespec tp1, tp2;
        clock_gettime(CLOCK_METHOD, &tp1);
        static interval_list *ivl = NULL;
        static int fst = 1;
        #ifdef ENUMERATION_BY_SINGLE_THREAD_ONLY
        int nt_for_enumeration = 1;
        #else
        int nt_for_enumeration = NUM_THREADS;
        #endif
        if(ivl == NULL) ivl = new_interval_list(nt_for_enumeration, NUM_K_FOR_BMU);
        if(fst) { fprintf(stderr, "filtering_by_sketch_enumeration_c2_n_interval (nt for enumeration = %d) ... ", nt_for_enumeration);}
        int nc = filtering_by_sketch_enumeration_c2_n_interval(&qs, som->bkt, som->que, ivl, NUM_K_FOR_BMU);
        if(fst) { fprintf(stderr, "OK: nc = %d\n", nc);}
        fst=0;

        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);

        // スケッチフィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
        #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
            static int first = 1;
            bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
            if(first) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive by select_bmu_by_sketch_enumeration\n");
            true_bmu = select_bmu_naive(som, input);
            int within_steps = 0;
            for(int t = 0; t < ivl->nt; t++) {
                interval *list = ivl->list + t * ivl->size; // 区間リスト（一本のlistをsize個ごとに区切ってそれぞれをスレッドで用いる）
                int lg = ivl->lg[t];                        // 区間数
                for(int a = 0; a < lg; a++) {
                    for(int z = list[a].start; z < list[a].start + list[a].run; z++) {
                        int idx = som->bkt->idx[z];
                        int x = IDX_TO_X(som->grid_x, idx);
                        int y = IDX_TO_Y(som->grid_x, idx);
                        if(torus_L1(x, y, true_bmu.grid.x, true_bmu.grid.y, W, H) <= REFINEMENT_STEPS_EFFECTIVE) {
                            within_steps = 1;
                        }
                        if((x == true_bmu.grid.x) && (y == true_bmu.grid.y)) {
                            STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
                            break;
                        }
                    }
                }
            }
            if(within_steps) STATS_RECORD.true_bmu_selected_within_refinement_steps_by_sketch++;
        #endif

        // まず，スケッチによって求めた候補ユニットからベクトル距離によって上位 NUM_SEED_CANDIDATES 個を選ぶ．
        // ここでは，NUM_SEED_CANDIDATES や NUM_SEED_CANDIDATES は小さいので，簡便軽量な方法で選択している．
        answer_type candidates[NUM_SEED_CANDIDATES];
        for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
            candidates[i].dist = UINT_MAX;
            candidates[i].data_num = -1;
        }

        // 粗探索：スケッチによって求めた候補（間引かれているかもしれない）から NUM_SEED_CANDIDATES 個に絞り込む．
        #if defined(_OPENMP) && NUM_THREADS > 1
            #pragma omp parallel
            {
                answer_type local_candidates[NUM_SEED_CANDIDATES];
                for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
                    local_candidates[i].dist = UINT_MAX;
                    local_candidates[i].data_num = -1;
                }

                interval *list = ivl->list; // 区間リスト（一本のlistをsize個ごとに区切ってそれぞれをスレッドで用いる）
                int lg = ivl->lg[0];                        // 区間数
                #pragma omp for nowait
                for(int a = 0; a < lg; a++) {
                    for(int z = list[a].start; z < list[a].start + list[a].run; z++) {
                        int idx = som->bkt->idx[z];
                        int x = IDX_TO_X(som->grid_x, idx);
                        int y = IDX_TO_Y(som->grid_x, idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                        // top NUM_SEED_CANDIDATES 更新
                        for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                            if(d < local_candidates[k].dist || (d == local_candidates[k].dist && idx < local_candidates[k].data_num)) {
                                for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                                    local_candidates[shift] = local_candidates[shift - 1];
                                }
                                local_candidates[k].dist = d;
                                local_candidates[k].data_num = idx;
                                break;
                            }
                        }
                    }
                }

                #pragma omp critical
                {
                    for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                        dist_type d = local_candidates[k].dist;
                        if(d >= UINT_MAX) continue;
                        for(int m = 0; m < NUM_SEED_CANDIDATES; m++) {
                            if(d < candidates[m].dist || (d == candidates[m].dist && local_candidates[k].data_num < candidates[m].data_num)) {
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
            for(int a = 0; a < ivl->lg[0]; a++) {
                for(int z = ivl->list[a].start; z < ivl->list[a].start + ivl->list[a].run; z++) {
                    int idx = som->bkt->idx[z];
                    int x = IDX_TO_X(som->grid_x, idx);
                    int y = IDX_TO_Y(som->grid_x, idx);
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                    for(int j = 0; j < NUM_SEED_CANDIDATES; j++) {
                        if(d < candidates[j].dist || (d == candidates[j].dist && idx < candidates[j].data_num) ) {
                            for(int shift = NUM_SEED_CANDIDATES - 1; shift > j; shift--) {
                                candidates[shift] = candidates[shift - 1];
                            }
                            candidates[j].dist = d;
                            candidates[j].data_num = idx;
                            break;
                        }
                    }
                }
            }
        #endif

    #else
        // 対象ユニットの全数走査で行う．
        // SOM の全ユニットに対して，スケッチを用いた非対称距離によって上位 NUM_K_FOR_BMU 個を選ぶ．
        // ただし，GRID_STRIDE_EFFECTIVE > 1 のときは，間引いたユニットから選ぶ．
        // 検索対象のユニット数がNUM_K_FOR_BMUのときは，全部が候補になる（priority計算は無駄だけれど，そのままにする．
        static kNN_buffer *knn = NULL;
        if(knn == NULL) knn = new_kNN_buffer(NUM_K_FOR_BMU);
        select_bmu_candidates(knn, &qs, som);
        int num_k = NUM_K_FOR_BMU;
        if(knn->num < num_k) num_k = knn->num;

        // スケッチフィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
        #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
            static int first = 1;
            bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
            if(first) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive by select_bmu_by_sketch\n");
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
        answer_type candidates[NUM_SEED_CANDIDATES];
        for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
            candidates[i].dist = UINT_MAX;
            candidates[i].data_num = -1;
        }

        // 粗探索：スケッチによって求めた候補（間引かれているかもしれない）から NUM_SEED_CANDIDATES 個に絞り込む．
        #if defined(_OPENMP) && NUM_THREADS > 1
            #pragma omp parallel
            {
                answer_type local_candidates[NUM_SEED_CANDIDATES];
                for(int i = 0; i < NUM_SEED_CANDIDATES; i++) {
                    local_candidates[i].dist = UINT_MAX;
                    local_candidates[i].data_num = -1;
                }

                #pragma omp for nowait
                for(int i = 0; i < num_k; i++) {
                    int x = IDX_TO_X(W,knn->buff[i].data_num);
                    int y = IDX_TO_Y(W,knn->buff[i].data_num);
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                    int idx = IDX_OF_Y_X(W,y,x);
                    // top NUM_SEED_CANDIDATES 更新
                    for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                        if(d < local_candidates[k].dist || (d == local_candidates[k].dist && idx < local_candidates[k].data_num)) {
                            for(int shift = NUM_SEED_CANDIDATES - 1; shift > k; shift--) {
                                local_candidates[shift] = local_candidates[shift - 1];
                            }
                            local_candidates[k].dist = d;
                            local_candidates[k].data_num = idx;
                            break;
                        }
                    }
                }

                #pragma omp critical
                {
                    for(int k = 0; k < NUM_SEED_CANDIDATES; k++) {
                        dist_type d = local_candidates[k].dist;
                        if(d >= UINT_MAX) continue;
                        for(int m = 0; m < NUM_SEED_CANDIDATES; m++) {
                            if(d < candidates[m].dist || (d == candidates[m].dist && local_candidates[k].data_num < candidates[m].data_num)) {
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
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                int idx = IDX_OF_Y_X(W,y,x);
                for(int j = 0; j < NUM_SEED_CANDIDATES; j++) {
                    if(d < candidates[j].dist || (d == candidates[j].dist && idx < candidates[j].data_num) ) {
                        for(int shift = NUM_SEED_CANDIDATES - 1; shift > j; shift--) {
                            candidates[shift] = candidates[shift - 1];
                        }
                        candidates[j].dist = d;
                        candidates[j].data_num = IDX_OF_Y_X(W, y, x);
                        break;
                    }
                }
            }
        #endif
    #endif
*/
/*
    for(int c = 0; c < NUM_SEED_CANDIDATES - 1; c++) {
        int idx = candidates[c].data_num;
        if(idx < 0) continue;
        for(int d = c + 1; d < NUM_SEED_CANDIDATES; d++) {
            if(idx == candidates[d].data_num) {
                fprintf(stderr, "duplicate seed! candidates[%d].data_num = candidates[%d].data_num = %d\n", c, d, idx); getchar();
            }
        }
    }
*/
/*
    // 各候補の周囲ユニットを精査
    distance_t min_dist = candidates[0].dist;       // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].data_num), bmu_y = IDX_TO_Y(W,candidates[0].data_num);   // その格子座標
    #ifdef MEASURE_TE
        distance_t second_min = candidates[1].dist; // 事前審査で見つけた2番目に小さい距離
        int second_x = IDX_TO_X(W,candidates[1].data_num), second_y = IDX_TO_Y(W,candidates[1].data_num);
    #endif

    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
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
    for(int c = 0; c < NUM_SEED_CANDIDATES; c++) { SET_VISITED(vtbl, candidates[c].data_num); }

    #ifdef REFINE_STEP_BY_STEP
        int refinement_finished[NUM_SEED_CANDIDATES] = {0}; // 8近傍（24近傍）を調べて，それより改善できなかったら refinement_finised[c] = 1 とする．
        int remain = NUM_SEED_CANDIDATES;
        while(remain) {
            for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
                if(candidates[c].data_num < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動いていないはず．
                if(refinement_finished[c]) continue;
                int cx = IDX_TO_X(W, candidates[c].data_num);
                int cy = IDX_TO_Y(W, candidates[c].data_num);
                const int steps = 2;
                int improved = 0;
                for(int dy = -steps; dy <= steps && !improved; dy++) {
                    int y = (cy + dy + H) % H; // トーラス対応
                    for(int dx = -steps; dx <= steps && !improved; dx++) {
                        if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
                        int x = (cx + dx + W) % W; // トーラス対応
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                        if(d < min_dist) {
                            improved = 1; 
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
                            second_min = d; second_x = x; second_y = y;
                        }
                        #endif
                    }
                }
                if(!improved) {
                    refinement_finished[c] = 1;
                    remain--;
                }
            }
        }
    #else
        for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
            if(candidates[c].data_num < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動いていないはず．
            int cx = IDX_TO_X(W, candidates[c].data_num);
            int cy = IDX_TO_Y(W, candidates[c].data_num);
            const int steps = REFINEMENT_STEPS_EFFECTIVE;
            for(int dy = -steps; dy <= steps; dy++) {
                int y = (cy + dy + H) % H; // トーラス対応
                for(int dx = -steps; dx <= steps; dx++) {
                    if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
                    int x = (cx + dx + W) % W; // トーラス対応
                    int idx = IDX_OF_Y_X(W, y, x);
                    if(IS_VISITED(vtbl, idx)) continue;
                    SET_VISITED(vtbl, idx);
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
                int idx = IDX_OF_Y_X(W,y,x);
                if(IS_VISITED(vtbl, idx)) continue;
                SET_VISITED(vtbl, idx);
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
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
    #endif
*/

    bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        true_bmu = select_bmu_naive(som, input);
    #endif
    // スケッチフィルタリングで NUM_K_FOR_BMU 個の候補を求める．
    static answer_type *candidates = NULL;
    if(candidates == NULL) candidates = MALLOC(sizeof(answer_type) * NUM_K_FOR_BMU);
    select_candidates_by_sketch_filtering(som, input, pivot, candidates, true_bmu);

    // 実距離によって，上位 NUM_SEED_CANDIDATES 個を選ぶ．
    select_seed_candidates(som, input, candidates, NUM_K_FOR_BMU, NUM_SEED_CANDIDATES);
    bmu_result_t bmu, second_bmu;
    bmu = refine_seeds(som, input, candidates, NUM_SEED_CANDIDATES, &second_bmu);
    int bmu_x = bmu.grid.x, bmu_y = bmu.grid.y;
    distance_t min_dist = bmu.qe;
    #ifdef MEASURE_TE
    int second_x = second_bmu.grid.x, second_y = second_bmu.grid.y;
    #endif

    #ifdef ENABLE_STATS
        #ifdef REPORT_ANN_BMU
//        printf("true = (%d, %d), found = (%d, %d) \n", true_bmu.grid.x, true_bmu.grid.y, bmu_x, bmu_y); getchar();
            if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
                STATS_RECORD.true_bmu_correctly_selected++;
            }
        #endif
        STATS_RECORD.sum_qe += sqrt(min_dist);
        STATS_RECORD.sum2_qe += sqrt(min_dist) * sqrt(min_dist);
        #ifdef MEASURE_TE
            if (second_x >= 0) {
                int dx = abs(bmu_x - second_x); dx = dx < (som->grid_x - dx) ? dx : (som->grid_x - dx);
                int dy = abs(bmu_y - second_y); dy = dy < (som->grid_y - dy) ? dy : (som->grid_y - dy);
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

    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}

#endif

// #define NORMALIZE_UNIT_WEIGHTS

#ifdef NORMALIZE_UNIT_WEIGHTS
// ユニットの重みベクトルの大きさ（の2乗）
static inline double unit_weight_norm(const vec_t v) {
    double s = 0;
    for(int i = 0; i < FTR_DIM; i++) { s += (double)v[i] * (double)v[i]; }
    return sqrt(s);
}

// v の大きさを before（元の大きさの2乗） に合わせる
static inline void normalize_unit_weight(vec_t v, double before) {
    double after = unit_weight_norm(v);
    double ratio = before / after;
    for(int i = 0; i < FTR_DIM; i++) { v[i] = ratio * v[i]; }
}
#endif

// --- SOM のサイズ変更 grid_ = 2 * grid_ - 1 
void expand_som(som_t *som) {
    const int H = som->grid_y;
    const int W = som->grid_x;
    
    som_t *expanded_som = new_som(2 * W - 1, 2 * H - 1);

    #ifdef NORMALIZE_UNIT_WEIGHTS
    double sum_norm = 0;
    int num_units = 0;
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            sum_norm += unit_weight_norm(WEIGHT_OF(som, y, x));
            num_units++;
        }
    }
    double before = sum_norm / num_units;
    fprintf(stderr, "At expand, before = %.1lf\n", before);
    #endif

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

    #ifdef NORMALIZE_UNIT_WEIGHTS
    for(int y = 0; y < som->grid_y; y++) {
        for(int x = 0; x < som->grid_x; x++) {
            normalize_unit_weight(WEIGHT_OF(som, y, x), 500);
        }
    }
    #endif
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
            #ifdef NORMALIZE_UNIT_WEIGHTS
            double before = unit_weight_norm(WEIGHT_OF(som, y, x));
            #endif
            for (int i = 0; i < FTR_DIM; i++) {
                WEIGHT_OF(som, y, x)[i] += effect * (input[i] - WEIGHT_OF(som, y, x)[i]);
            }
            #ifdef NORMALIZE_UNIT_WEIGHTS
            normalize_unit_weight(WEIGHT_OF(som, y, x), before);
            #endif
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
    int before = STATS_RECORD.enable_distance_computation_count;
    STATS_RECORD.enable_distance_computation_count = 1;
    #endif

//    use_system("VmSize");

    double cost_bmu = 0, cost_update = 0;
    int epochs_effective = epochs;
    #ifdef SIGMA_DECAY_HALFWAY_STOP
    if(SIGMA_DECAY_HALFWAY_STOP > 1) epochs_effective *= SIGMA_DECAY_HALFWAY_STOP;
    fprintf(stderr, "SIGMA_DECAY_HALFWAY_STOP = %d: epochs = %d, epochs_effective for sigma decay = %d\n", SIGMA_DECAY_HALFWAY_STOP, epochs, epochs_effective);
    #endif
    reset_som_info(som);
    for (int e = 0; e < epochs; e++) {
        double eta = exp_decay(eta0, e, epochs); // 学習率減衰
        double sigma = exp_decay(sigma0, e, epochs_effective); // 近傍幅減衰
        fprintf(stderr, "e = %8d of %8d epochs\r", e, epochs);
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
            #ifdef MNIST
            if(synthetic_ftr_id->data_id.label < 10) {
                som->info[bmu_idx].label_count[synthetic_ftr_id->data_id.label]++;
            } else {
                som->info[bmu_idx].unknown_count++;
            }
            #endif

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
    STATS_RECORD.enable_distance_computation_count = before;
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

#ifdef BATCH_SIZE
/*
void map_data_batch_using_graycode_sort(som_t *som, work_for_mixing_data *work, int num_input, pivot_type *pivot) {
    if(pivot == NULL) { fprintf(stderr, "map_data_batch_using_graycode_sort requires pivot."); exit(1); }
    if(som->sketch == NULL) { fprintf(stderr, "map_data_batch_using_graycode_sort requires sketches of SOM units."); exit(1); }
    const int H = som->grid_y, W = som->grid_x;

    // 入力バッチ用バッファ
    vec_t *input_vec = MALLOC(sizeof(vec_t) * BATCH_SIZE); 

    // kNN バッファ
    kNN_buffer **knn = MALLOC(sizeof(kNN_buffer*) * BATCH_SIZE);
    for(int b = 0; b < BATCH_SIZE; b++) knn[b] = new_kNN_buffer(NUM_SEED_CANDIDATES);

    // BMU 候補バッファ
    #define CANDIDATES_BUFFER_SIZE (2 * NUM_AROUND * NUM_SORTS)
    static answer_type *candidates[BATCH_SIZE] = {NULL};
    if(candidates[0] == NULL) {
        for(int i = 0; i < BATCH_SIZE; i++)
            candidates[i] = MALLOC(sizeof(answer_type) * CANDIDATES_BUFFER_SIZE);
    }

    // ユニット Graycode
    int num_units = ((H + GRID_STRIDE_EFFECTIVE - 1)/GRID_STRIDE_EFFECTIVE) * ((W + GRID_STRIDE_EFFECTIVE - 1)/GRID_STRIDE_EFFECTIVE);
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * num_units);
    int chk_num_units = 0;
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
            int id = IDX_OF_Y_X(W, y, x);
            graycode_of_units[chk_num_units++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }

    // 入力 Graycode 配列
    graycode_with_id_t *graycode_of_inputs = MALLOC(sizeof(graycode_with_id_t) * BATCH_SIZE);
    for(int i = 0; i < BATCH_SIZE; i++) graycode_of_inputs[i].is_unit = 0;

    int nt = (NUM_THREADS>1) ? NUM_THREADS : 1;

    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    int *label = MALLOC(sizeof(int) * BATCH_SIZE);

    static visited_t **vtbl_pool = NULL;
    if(vtbl_pool == NULL) {
        vtbl_pool = MALLOC(sizeof(visited_t*) * nt);
        for(int t=0; t<nt; t++) vtbl_pool[t] = new_visited_table(H*W);
    }

    struct timespec tp1, tp2, tp3, tp4;

    double cost_pre_selection = 0;
    double cost_semi_final = 0;
    double cost_final = 0;
    double local_cost_pre_selection[nt], local_cost_semi_final[nt], local_cost_final[nt];
    for(int t = 0; t < nt; t++) local_cost_pre_selection[t] = local_cost_semi_final[t] = local_cost_final[t] = 0;
    double cost_filtering = 0;
    double cost_preparation_input = 0;

    int done = 0;
    while(done < num_input) {
        // 入力準備
        clock_gettime(CLOCK_METHOD, &tp1);
        clock_gettime(CLOCK_METHOD, &tp3);
        int i = 0;
        for(i=0; i<BATCH_SIZE && done+i<num_input; i++){
            struct_ftr_id *ftr_id = get_next_mixed_data(work);
            memcpy(input_vec[i], ftr_id->ftr, sizeof(vec_t));
            label[i] = ftr_id->data_id.label;
            graycode_of_inputs[i].code = data_to_sketch(input_vec[i], pivot);
            graycode_of_inputs[i].id = i;
        }
        int batch_size_effective = i;
        clock_gettime(CLOCK_METHOD, &tp2);
        cost_preparation_input += e_time(&tp1, &tp2);

        // フィルタリング
        clock_gettime(CLOCK_METHOD, &tp1);
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, NUM_SORTS, candidates);
        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
        cost_filtering += e_time(&tp1, &tp2);

        // Pre-Selection + Semi-Final 並列化
        #if defined(_OPENMP) && NUM_THREADS>1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        #endif
        for(int i=0; i<batch_size_effective; i++){
            struct timespec local_tp1, local_tp2;
//            vec_t *input = input_vec[i];
            visited_t *vtbl = vtbl_pool[(NUM_THREADS>1)?omp_get_thread_num():0];
            CLEAR_VISITED(vtbl);

            #if defined(_OPENMP) && NUM_THREADS > 1
            int t = omp_get_thread_num();
            #else
            int t = 0;
            #endif
            // Pre-Selection: priority 計算
            clock_gettime(CLOCK_METHOD, &local_tp1);
            struct_query_sketch qs;
            query_type query = {.query_num=done+i, .ftr=input_vec[i]};
            set_query_sketch(&qs, &query, pivot);
            for(int c=0; c<CANDIDATES_BUFFER_SIZE; c++){
                int id = candidates[i][c].data_num;
                if(id<0 || IS_VISITED(vtbl,id)){ candidates[i][c].data_num = -1; candidates[i][c].dist=UINT_MAX; continue; }
                SET_VISITED(vtbl,id);
                candidates[i][c].dist = priority(som->sketch[id], &qs);
            }
            quick_select_k_answer(candidates[i],0,CANDIDATES_BUFFER_SIZE-1,NUM_K_FOR_BMU);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_pre_selection[t] += e_time(&local_tp1, &local_tp2);

            // Semi-Final: 実距離計算
            clock_gettime(CLOCK_METHOD, &local_tp1);
            CLEAR_VISITED(vtbl);
            make_empty_kNN_buffer(knn[i]);
            for(int c=0; c<NUM_K_FOR_BMU; c++){
                int id = candidates[i][c].data_num;
                SET_VISITED(vtbl,id);
                distance_t d = DISTANCE_FOR_SOM(som->weight[id], input_vec[i], FTR_DIM);
                candidates[i][c].dist = d;
            }
            for(int c=0; c<NUM_K_FOR_BMU; c++)
                push_kNN_buffer(&candidates[i][c], knn[i]);
            final_flush_kNN_buffer(knn[i]);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_semi_final[t] += e_time(&local_tp1, &local_tp2);

            // BMU 決定（決勝）
            clock_gettime(CLOCK_METHOD, &local_tp1);
            distance_t min_dist = knn[i]->buff[0].dist;
            int bmu_x = IDX_TO_X(W, knn[i]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[i]->buff[0].data_num);
            for(int v=0; v<knn[i]->num; v++) SET_VISITED(vtbl, knn[i]->buff[v].data_num);

            for(int c=0; c<knn[i]->num; c++){
                int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
                int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
                const int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy=-steps; dy<=steps; dy++){
                    int y = (cy+dy+H)%H;
                    for(int dx=-steps; dx<=steps; dx++){
                        if(dy==0 && dx==0) continue;
                        int x = (cx+dx+W)%W;
                        int idx = IDX_OF_Y_X(W,y,x);
                        if(IS_VISITED(vtbl,idx)) continue;
                        SET_VISITED(vtbl,idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som,y,x), input_vec[i], FTR_DIM);
                        if(d<min_dist) { min_dist=d; bmu_x=x; bmu_y=y; }
                        else if(d==min_dist && idx<IDX_OF_Y_X(W,bmu_y,bmu_x)) {bmu_x=x;bmu_y=y;}
                    }
                }
            }
            bmu[i] = (bmu_result_t){ .grid={.x=bmu_x,.y=bmu_y}, .qe=min_dist };
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_final[t] += e_time(&local_tp1, &local_tp2);
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        STATS_RECORD.cost_bmu += e_time(&tp3, &tp4);

        // BMU 結果を SOM に反映
        for(int i=0;i<batch_size_effective;i++){
            int bmu_idx = IDX_OF_Y_X(W,bmu[i].grid.y,bmu[i].grid.x);
            som->info[bmu_idx].selected++;
            som->info[bmu_idx].sum2_qe += bmu[i].qe;
            som->info[bmu_idx].sum_qe += sqrt(bmu[i].qe);
            if(label[i]<10) som->info[bmu_idx].label_count[label[i]]++;
            else som->info[bmu_idx].unknown_count++;
			// 統計処理を行う
		    #ifdef ENABLE_STATS
		        #ifdef REPORT_ANN_BMU
		            if((bmu[i].grid.x == true_bmu[i].grid.x) && (bmu[i].grid.y == true_bmu[i].grid.y)) {
		                STATS_RECORD.true_bmu_correctly_selected++;
		            }
		        #endif
		        STATS_RECORD.sum_qe += sqrt(bmu[i].qe);
		        STATS_RECORD.sum2_qe += bmu[i].qe;
		        #ifdef MEASURE_TE
		            // secondが有効なときのみ 
		            if (second_bmu[i].grid.x >= 0) {
		                int dx = abs(bmu[i].grid.x - second_bmu[i].grid.x); dx = dx < (W - dx) ? dx : (W - dx);
		                int dy = abs(bmu[i].grid.y - second_bmu[i].grid.y); dy = dy < (H - dy) ? dy : (H - dy);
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
        }

        done += batch_size_effective;
    }

    cost_pre_selection = local_cost_pre_selection[0];
    cost_semi_final = local_cost_semi_final[0];
    cost_final = local_cost_final[0];
    for(int t = 1; t < nt; t++) {
        if(cost_pre_selection < local_cost_pre_selection[t]) cost_pre_selection = local_cost_pre_selection[t];;
        if(cost_semi_final < local_cost_semi_final[t]) cost_semi_final = local_cost_semi_final[t];
        if(cost_final < local_cost_final[t]) cost_final = local_cost_final[t];
    }
    printf("cost_preparation_input = %.2lf, cost for filtering = %.2lf, cost for preselection = %.2lf, cost for semi-final = %.2lf, cost_final = %.2lf\n", 
        cost_preparation_input, cost_filtering, cost_pre_selection, cost_semi_final, cost_final);

    // 後始末
    FREE(input_vec,sizeof(vec_t)*BATCH_SIZE);
    for(int i=0;i<BATCH_SIZE;i++) free_kNN_buffer(knn[i]);
    FREE(knn,sizeof(kNN_buffer*)*BATCH_SIZE);
    FREE(bmu,sizeof(bmu_result_t)*BATCH_SIZE);
    FREE(graycode_of_units,sizeof(graycode_with_id_t)*num_units);
    FREE(graycode_of_inputs,sizeof(graycode_with_id_t)*BATCH_SIZE);
    FREE(label,sizeof(int)*BATCH_SIZE);
}
*/
/*
// som に入力データをバッチ形式でマップする．
// フィルタリングは，スケッチを Graycode 順にソートしたものを用いるヒルベルト森（風）の手法を用いる．
// som: SOM（ユニットの ケッチは前もって求めておくこと）
// work: 入力を受け取るための作業域（合成データを作る）
// num_input: 入力データ総数
// pivot: ここでは，入力のスケッチを求めてGraycodeソートを用いるので，必須
void map_data_batch_using_graycode_sort(som_t *som, work_for_mixing_data *work, int num_input, pivot_type *pivot) {
    if(pivot == NULL) { fprintf(stderr, "map_data_batch_using_graycode_sort requires pivot."); exit(1); }
    if(som->sketch == NULL) { fprintf(stderr, "map_data_batch_using_graycode_sort requires sketches of SOM units."); exit(1); }
    const int H = som->grid_y, W = som->grid_x;
    static int fc = 1;
    if(fc) { fprintf(stderr, "batch size = %d\n", BATCH_SIZE); fc = 0; }

    // 入力データのバッチ処理用バッファ
	vec_t *input_vec = MALLOC(sizeof(vec_t) * BATCH_SIZE); 

    // フィルタリングで求めた候補から SLIDE-REFINEMENT の種として選択するための kNN_buffer を BATCH_SIZE 個準備する．
	kNN_buffer **knn = MALLOC(sizeof(kNN_buffer *) * BATCH_SIZE);
	for(int b = 0; b < BATCH_SIZE; b++) knn[b] = new_kNN_buffer(NUM_SEED_CANDIDATES);

    // ヒルベルト森（風）のフィルタリングで候補を選択するために用いるバッファを BATCH_SIZE 個準備する．
    #ifndef NUM_SORTS
    #define NUM_SORTS 20
    #endif
    #ifndef NUM_AROUND
    #define NUM_AROUND 8
    #endif

    // バッチ内で各入力に対するBMU候補を格納する配列
    #define CANDIDATES_BUFFER_SIZE (2 * NUM_AROUND * NUM_SORTS)
    static answer_type *candidates[BATCH_SIZE] = {NULL};
    if(candidates[0] == NULL) {
        for(int i = 0; i < BATCH_SIZE; i++) {
            candidates[i] = MALLOC(sizeof(answer_type) * CANDIDATES_BUFFER_SIZE);
        }
    }
    // batch_bmu_candidates に渡すユニットのスケッチのGraycode用配列を準備
    int num_units = ((H + GRID_STRIDE_EFFECTIVE - 1) / GRID_STRIDE_EFFECTIVE) * ((W + GRID_STRIDE_EFFECTIVE - 1) / GRID_STRIDE_EFFECTIVE) ;
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * num_units);
    int chk_num_units = 0;
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
            int id = IDX_OF_Y_X(W, y, x);
            graycode_of_units[chk_num_units++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }
    if(chk_num_units != num_units) { fprintf(stderr, "chk_num_units (%d) != num_units (%d)\n", chk_num_units, num_units); exit(1); }
    // batch_bmu_candidates で用いる入力スケッチのGraycode用配列を準備（内容は，バッチ処理内で設定する）
    graycode_with_id_t *graycode_of_inputs = MALLOC(sizeof(graycode_with_id_t) * BATCH_SIZE);
    for(int i = 0; i < BATCH_SIZE; i++) {
        graycode_of_inputs[i].is_unit = 0;
    }

    #if defined(_OPENMP) && NUM_THREADS > 1
    int nt = NUM_THREADS;
    #else
    int nt = 1;
    #endif

    // バッチ処理内でそれぞれの入力に対する bmu（と true_bmu（正答率を調べる場合））を準備する．
    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    #ifdef MEASURE_TE
    bmu_result_t *second_bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    #endif
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
    bmu_result_t *true_bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    #endif

    // マップするときに入力のラベルを覚えておくための配列
    #ifdef MNIST
    int *label = MALLOC(sizeof(int) * BATCH_SIZE);
    #endif
    static visited_t **vtbl_pool = NULL;
    static int tbl_size = 0;
    if(vtbl_pool == NULL) {
        vtbl_pool = MALLOC(sizeof(visited_t *) * nt); 
        for(int t = 0; t < nt; t++) {
            vtbl_pool[t] = new_visited_table(H * W);
            CLEAR_VISITED(vtbl_pool[t]);
        }
        tbl_size = H * W;
    } else if(H * W > tbl_size) {
        for(int t = 0; t < nt; t++) {
            free_visited_table(vtbl_pool[t]);
            vtbl_pool[t] = new_visited_table(H * W);
            CLEAR_VISITED(vtbl_pool[t]);
        }
        tbl_size = H * W;
    } else {
        for(int t = 0; t < nt; t++) {
            CLEAR_VISITED(vtbl_pool[t]);
        }
    }

    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first = 1;
    #endif

    struct timespec tp1, tp2, tp3, tp4;

    double cost_pre_selection = 0;
    double cost_semi_final = 0;
    double cost_final = 0;
    double local_cost_pre_selection[nt], local_cost_semi_final[nt], local_cost_final[nt];
    for(int t = 0; t < nt; t++) local_cost_pre_selection[t] = local_cost_semi_final[t] = local_cost_final[t] = 0;
    double cost_filtering = 0;
    double cost_preparation_input = 0;
	// 入力をBATCH_SIZE毎にまとめてSOMにマップする（bmuを選択する）
	int done = 0; // Mapが完了した入力数
	while(done < num_input) {
		// バッチ用の入力データを準備する．
        clock_gettime(CLOCK_METHOD, &tp1);
        clock_gettime(CLOCK_METHOD, &tp3);
		int i = 0;
		for(i = 0; i < BATCH_SIZE && done + i < num_input; i++) {
			struct_ftr_id *ftr_id = get_next_mixed_data(work);
			memcpy(input_vec[i], ftr_id->ftr, sizeof(vec_t)); // ftr_idはwork内のバッファへのポインタなので，コピーする．
            #ifdef MNIST
            label[i] = ftr_id->data_id.label;
            #endif
            graycode_of_inputs[i].code = data_to_sketch(input_vec[i], pivot);
            graycode_of_inputs[i].id = i;
		}
		int batch_size_effective = i;
        clock_gettime(CLOCK_METHOD, &tp2);
        cost_preparation_input += e_time(&tp1, &tp2);
        // 入力準備完了

		// ヒルベルト森風のフィルタリングで候補を選ぶ．
        clock_gettime(CLOCK_METHOD, &tp1);
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, NUM_SORTS, candidates);
        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
        cost_filtering += e_time(&tp1, &tp2);
		// ヒルベルト森風のフィルタリング完了

        // 各入力について，選ばれた候補を元にBMU選択を行う
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        #endif
		for(int i = 0; i < batch_size_effective; i++) {
            struct timespec local_tp1, local_tp2;
            // フィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
            // 【要注意】マルチスレッドのときは，大丈夫？
            #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
                true_bmu[i] = (bmu_result_t){ .grid = {.x = 0, .y = 0}, .qe = 0 };
                if(first) { fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive by map_data_batch_using_graycode_sort\n"); first = 0; }
                true_bmu[i] = select_bmu_naive(som, input_vec[i]);
                int within_steps = 0;
                for(int c = 0; c < CANDIDATES_BUFFER_SIZE; c++) {
                    int id = candidates[i][c].data_num;
                    if(id < 0) continue;
                    int x = IDX_TO_X(W, id), y = IDX_TO_Y(W, id);
                    if(torus_L1(x, y, true_bmu[i].grid.x, true_bmu[i].grid.y, W, H) <= REFINEMENT_STEPS_EFFECTIVE) {
                        within_steps = 1;
                    }
                    if((x == true_bmu[i].grid.x) && (y == true_bmu[i].grid.y)) {
                        STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
                        break;
                    }
                }
            #endif

            // 【Priorityによる事前選択】Pre-Selection
            clock_gettime(CLOCK_METHOD, &local_tp1);
            #if defined(_OPENMP) && NUM_THREADS > 1
            int t = omp_get_thread_num();
            #else
            int t = 0;
            #endif
            visited_t *vtbl = vtbl_pool[t];
            CLEAR_VISITED(vtbl);
            // まず，入力に対する候補の重複をチェックしながら，候補のユニットに対する priority を計算する．
			struct_query_sketch qs;
			query_type query = { .query_num = done + i, .ftr = input_vec[i] };
			set_query_sketch(&qs, &query, pivot); // スケッチによる input の priority を計算する準備をする．
            // 候補の priority を求めて，dist に記入
            for(int c = 0; c < CANDIDATES_BUFFER_SIZE; c++) {
                int id = candidates[i][c].data_num;
                // 無効候補（id < 0）と重複を除去（この後の quick_select_k_answer で除外されるように .dist に最大値を記入）
                if(id < 0) { candidates[i][c].dist = UINT_MAX; continue; }
                if(IS_VISITED(vtbl, id)) { candidates[i][c].data_num = -1; candidates[i][c].dist = UINT_MAX; continue; }
                SET_VISITED(vtbl, id); // 訪問済み
                dist_type d = priority(som->sketch[id], &qs);
                candidates[i][c].dist = d;
            }
            // 上位 NUM_K_FOR_BMU 個を確定するために quick_select する．
            quick_select_k_answer(candidates[i], 0, CANDIDATES_BUFFER_SIZE - 1, NUM_K_FOR_BMU);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_pre_selection[t] += e_time(&local_tp1, &local_tp2);
            // 【Priorityによる事前選択】Pre-Selection 完了

            // 【準決勝】Semi-Final【Priorityによる事前選択】で候補になったユニットについて，入力との距離を求めて，
            // それぞれの入力に対して，距離が短いもの NUM_SEED_CANDIDATES 個の候補を選ぶ．（この候補に対して，SLIDE_REFINEMENT により精密化する） 
            // 【要確認】ここでは，NUM_K_FOR_BMU は，100～1000程度で，NUM_SEED_CANDIDATES は，5～20 程度であるので，kNN_buffer は使わない方が速くなるかもしれない．
            //          たとえば，候補の配列 candidates をそのまま使用して，dist に記録されている priority をベクトル距離で上書きして，ソートして選択する． 
            clock_gettime(CLOCK_METHOD, &local_tp1);
            // ここでは，実際の距離で選考するので，上の priority による選考時の訪問情報をクリアする．
            CLEAR_VISITED(vtbl);
            // kNN_buffer を空にして準備する．
            make_empty_kNN_buffer(knn[i]);
            // 候補になっている入力との距離を調べて，kNN_buffer に push して，上位を選択する．
            for(int c = 0; c < NUM_K_FOR_BMU; c++) {
                int id = candidates[i][c].data_num;
                if(id < 0) continue;
                SET_VISITED(vtbl, id); // 訪問済み
                distance_t d = DISTANCE_FOR_SOM(som->weight[id], input_vec[i], FTR_DIM);
                answer_type ans = { .data_num = id, .dist = d };
                push_kNN_buffer(&ans, knn[i]); // マルチスレッドのときは大丈夫？
            }
            final_flush_kNN_buffer(knn[i]); // バッファ内を距離順にソートして，余分なものを破棄する．
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_semi_final[t] += e_time(&local_tp1, &local_tp2);
            // 準決勝完了

            // 【決勝】各入力に対して Semi-Final で選んだ NUM_SEED_CANDIDATES 個の候補に対して，
            // その周辺 REFINEMENT_STEPS を調べて，最終候補を決定する．
            clock_gettime(CLOCK_METHOD, &local_tp1);
            CLEAR_VISITED(vtbl);
            distance_t min_dist = knn[i]->buff[0].dist; // 事前審査で見つけた最小距離
            int bmu_x = IDX_TO_X(W, knn[i]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[i]->buff[0].data_num); // その格子座標
            #ifdef MEASURE_TE
                distance_t second_min; // 事前審査で見つけた2番目に小さい距離
                int second_x, second_y;
                if(knn[i]->num > 1) {
                    second_min = knn[i]->buff[1].dist; // 事前審査で見つけた2番目に小さい距離
                    second_x = IDX_TO_X(W, knn[i]->buff[1].data_num); second_y = IDX_TO_Y(W, knn[i]->buff[1].data_num);
                } else {
                    second_min = UINT_MAX;
                    second_x = -1; second_y = -1;
                }
            #endif
            for(int v = 0; v < knn[i]->num; v++) {
                SET_VISITED(vtbl, knn[i]->buff[v].data_num);
            }
            for(int c = 0; c < knn[i]->num; c++) {
                int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
                int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
                const int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy = -steps; dy <= steps; dy++) {
                    int y = (cy + dy + H) % H; // トーラス対応
                    for(int dx = -steps; dx <= steps; dx++) {
                        if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                        int x = (cx + dx + W) % W; // トーラス対応
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input_vec[i], FTR_DIM);
                        if(d < min_dist) {
                        #ifdef MEASURE_TE
                        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                        #endif
                        min_dist = d; bmu_x = x; bmu_y = y;
                        } else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                            // BMU tie-break は必ず行う
                            #ifdef MEASURE_TE
                            second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                            #endif
                            bmu_x = x; bmu_y = y;
                        }
                        #ifdef MEASURE_TE
                        else if(idx != IDX_OF_Y_X(W, bmu_y, bmu_x) && (d < second_min ||(d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x)))) {
                            second_min = d; second_x = x; second_y = y;
                        }
                        #endif
                    }
                }
            }
            // 上で求めた最終の候補（bmu_x, bmu_y) の周辺をもう一度だけ精査する
            int cx = bmu_x;
            int cy = bmu_y;
            const int steps = 1;
            for(int dy = -steps; dy <= steps; dy++) {
                int y = (cy + dy + H) % H; // トーラス対応
                for(int dx = -steps; dx <= steps; dx++) {
                    if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                    int x = (cx + dx + W) % W; // トーラス対応
                    int idx = IDX_OF_Y_X(W, y, x);
                    if(IS_VISITED(vtbl, idx)) continue;
                    SET_VISITED(vtbl, idx);
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input_vec[i], FTR_DIM);
                    if(d < min_dist) {
                    #ifdef MEASURE_TE
                    second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                    #endif
                    min_dist = d; bmu_x = x; bmu_y = y;
                    } else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                        // BMU tie-break は必ず行う
                        #ifdef MEASURE_TE
                        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                        #endif
                        bmu_x = x; bmu_y = y;
                    }
                    #ifdef MEASURE_TE
                    else if(idx != IDX_OF_Y_X(W, bmu_y, bmu_x) && (d < second_min ||(d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x)))) {
                        second_min = d; second_x = x; second_y = y;
                    }
                    #endif
                }
            }
            bmu[i] = (bmu_result_t) { .grid = {.x = bmu_x, .y = bmu_y}, .qe = min_dist };
            #ifdef MEASURE_TE
            second_bmu[i] = (bmu_result_t) { .grid = {.x = second_x, .y = second_y}, .qe = second_min };
            #endif
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_final[t] += e_time(&local_tp1, &local_tp2);
            // 決勝完了
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        STATS_RECORD.cost_bmu += e_time(&tp3, &tp4);
        // 以上で，BMU 選択完了

        // マップする．選ばれたユニットの selected や label などを更新する．
        // bmu の info（BMU に選ばれた回数やQE）を記録
		for(int i = 0; i < batch_size_effective; i++) {
            int bmu_idx = IDX_OF_Y_X(W, bmu[i].grid.y, bmu[i].grid.x);
            som->info[bmu_idx].selected++;
            if(som->info[bmu_idx].selected == 1) STATS_RECORD.num_live_units++;
            som->info[bmu_idx].sum2_qe += bmu[i].qe;
            som->info[bmu_idx].sum_qe += sqrt(bmu[i].qe);
            #ifdef MNIST
            if(label[i] < 10) {
                som->info[bmu_idx].label_count[label[i]]++;
            } else {
                som->info[bmu_idx].unknown_count++;
            }
            #endif
			
			// 統計処理を行う
		    #ifdef ENABLE_STATS
		        #ifdef REPORT_ANN_BMU
		            if((bmu[i].grid.x == true_bmu[i].grid.x) && (bmu[i].grid.y == true_bmu[i].grid.y)) {
		                STATS_RECORD.true_bmu_correctly_selected++;
		            }
		        #endif
		        STATS_RECORD.sum_qe += sqrt(bmu[i].qe);
		        STATS_RECORD.sum2_qe += bmu[i].qe;
		        #ifdef MEASURE_TE
		            // secondが有効なときのみ 
		            if (second_bmu[i].grid.x >= 0) {
		                int dx = abs(bmu[i].grid.x - second_bmu[i].grid.x); dx = dx < (W - dx) ? dx : (W - dx);
		                int dy = abs(bmu[i].grid.y - second_bmu[i].grid.y); dy = dy < (H - dy) ? dy : (H - dy);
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
		} // END OF バッチ処理
        done += batch_size_effective;
    } // END OF 全入力処理

    cost_pre_selection = local_cost_pre_selection[0];
    cost_semi_final = local_cost_semi_final[0];
    cost_final = local_cost_final[0];
    for(int t = 1; t < nt; t++) {
        if(cost_pre_selection < local_cost_pre_selection[t]) cost_pre_selection = local_cost_pre_selection[t];;
        if(cost_semi_final < local_cost_semi_final[t]) cost_semi_final = local_cost_semi_final[t];
        if(cost_final < local_cost_final[t]) cost_final = local_cost_final[t];
    }
    printf("cost_preparation_input = %.2lf, cost for filtering = %.2lf, cost for preselection = %.2lf, cost for semi-final = %.2lf, cost_final = %.2lf\n", 
        cost_preparation_input, cost_filtering, cost_pre_selection, cost_semi_final, cost_final);
	// 後始末
    // 入力データのバッチ処理用バッファ
	FREE(input_vec, sizeof(vec_t) * BATCH_SIZE); 

//    for(int i = 0; i < BATCH_SIZE; i++) {
//        free_bmu_candidate_buffer(candidates[i]);
//    }

    // スケッチフィルタリングでtop-kを選択するために用いるバッファ
	for(int b = 0; b < BATCH_SIZE; b++) free_kNN_buffer(knn[b]);
    FREE(knn, sizeof(kNN_buffer *) * BATCH_SIZE);

    // バッチ処理内でそれぞれの入力に対する bmu（と true_bmu）．
    FREE(bmu, sizeof(bmu_result_t) * BATCH_SIZE);
    #ifdef MEASURE_TE
    FREE(second_bmu, sizeof(bmu_result_t) * BATCH_SIZE);
    #endif
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
    FREE(true_bmu, sizeof(bmu_result_t) * BATCH_SIZE);
    #endif

    // batch_bmu_candidates に渡すユニットおよび入力のスケッチのGraycode用配列を準備
    FREE(graycode_of_units, sizeof(graycode_with_id_t) * num_units);
    FREE(graycode_of_inputs, sizeof(graycode_with_id_t) * BATCH_SIZE);

    // マップするときに入力のラベルを覚えておくための配列
    #ifdef MNIST
    FREE(label, sizeof(int) * BATCH_SIZE);
    #endif

}
*/
// som にデータセットをバッチ形式でマップする．
// フィルタリングは，スケッチを Graycode 順にソートしたものを用いるヒルベルト森（風）の手法を用いる．
// som: SOM（ユニットの ケッチは前もって求めておくこと）
// ds: 入力データセット
// pivot: ここでは，入力のスケッチを求めてGraycodeソートを用いるので，必須
// bmu_idx (出力): データのbmuのidx（グリッド位置idx）の配列
void map_dataset(som_t *som, struct_dataset *ds, pivot_type *pivot, int bmu_idx[]) {
    int num_input = ds->num_data;
    if(pivot == NULL) { fprintf(stderr, "map_dataset requires pivot."); exit(1); }
    if(som->sketch == NULL) { fprintf(stderr, "map_dataset requires sketches of SOM units."); exit(1); }
    const int H = som->grid_y, W = som->grid_x;
    static int fc = 1;
    if(fc) { fprintf(stderr, "map_dataset: batch size = %d\n", BATCH_SIZE);  fc = 0; }

    struct timespec total_tp1, total_tp2;
    clock_gettime(CLOCK_METHOD, &total_tp1);

    // フィルタリングで求めた候補から SLIDE-REFINEMENT の種として選択するための kNN_buffer を BATCH_SIZE 個準備する．
	kNN_buffer **knn = MALLOC(sizeof(kNN_buffer *) * BATCH_SIZE);
	for(int b = 0; b < BATCH_SIZE; b++) knn[b] = new_kNN_buffer(NUM_SEED_CANDIDATES);

    // ヒルベルト森（風）のフィルタリングで候補を選択するために用いるバッファを BATCH_SIZE 個準備する．
    #ifndef NUM_SORTS
    #define NUM_SORTS 20
    #endif
    #ifndef NUM_AROUND
    #define NUM_AROUND 8
    #endif

    // バッチ内で各入力に対するBMU候補を格納する配列
    #define CANDIDATES_BUFFER_SIZE (2 * NUM_AROUND * NUM_SORTS)
    static answer_type *candidates[BATCH_SIZE] = {NULL};
    if(candidates[0] == NULL) {
        for(int i = 0; i < BATCH_SIZE; i++) {
            candidates[i] = MALLOC(sizeof(answer_type) * CANDIDATES_BUFFER_SIZE);
        }
    }
    // batch_bmu_candidates に渡すユニットのスケッチのGraycode用配列を準備
    int num_units = ((H + GRID_STRIDE_EFFECTIVE - 1) / GRID_STRIDE_EFFECTIVE) * ((W + GRID_STRIDE_EFFECTIVE - 1) / GRID_STRIDE_EFFECTIVE) ;
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * num_units);
    int chk_num_units = 0;
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
            int id = IDX_OF_Y_X(W, y, x);
            graycode_of_units[chk_num_units++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }
    if(chk_num_units != num_units) { fprintf(stderr, "chk_num_units (%d) != num_units (%d)\n", chk_num_units, num_units); exit(1); }
    // batch_bmu_candidates で用いる入力スケッチのGraycode用配列を準備（内容は，バッチ処理内で設定する）
    graycode_with_id_t *graycode_of_inputs = MALLOC(sizeof(graycode_with_id_t) * BATCH_SIZE);
    for(int i = 0; i < BATCH_SIZE; i++) {
        graycode_of_inputs[i].is_unit = 0;
    }

    #if defined(_OPENMP) && NUM_THREADS > 1
    int nt = NUM_THREADS;
    #else
    int nt = 1;
    #endif

    // バッチ処理内でそれぞれの入力に対する bmu を準備する．
    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);

    static visited_t **vtbl_pool = NULL;
    static int tbl_size = 0;
    if(vtbl_pool == NULL) {
        vtbl_pool = MALLOC(sizeof(visited_t *) * nt); 
        for(int t = 0; t < nt; t++) {
            vtbl_pool[t] = new_visited_table(H * W);
            CLEAR_VISITED(vtbl_pool[t]);
        }
        tbl_size = H * W;
    } else if(H * W > tbl_size) {
        for(int t = 0; t < nt; t++) {
            free_visited_table(vtbl_pool[t]);
            vtbl_pool[t] = new_visited_table(H * W);
            CLEAR_VISITED(vtbl_pool[t]);
        }
        tbl_size = H * W;
    } else {
        for(int t = 0; t < nt; t++) {
            CLEAR_VISITED(vtbl_pool[t]);
        }
    }
    struct timespec tp1, tp2, tp3, tp4;

    double cost_pre_selection = 0;
    double cost_semi_final = 0;
    double cost_final = 0;
    double local_cost_pre_selection[nt], local_cost_semi_final[nt], local_cost_final[nt];
    for(int t = 0; t < nt; t++) local_cost_pre_selection[t] = local_cost_semi_final[t] = local_cost_final[t] = 0;
    double cost_filtering = 0;
    double cost_preparation_input = 0;
	// 入力をBATCH_SIZE毎にまとめてSOMにマップする（bmuを選択する）
	int done = 0; // Mapが完了した入力数
	while(done < num_input) {
		// バッチ用の入力データを準備する．
        clock_gettime(CLOCK_METHOD, &tp1);
        clock_gettime(CLOCK_METHOD, &tp3);
		int batch_size_effective = done + BATCH_SIZE < num_input ? BATCH_SIZE : num_input - done;
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for
        #endif
		for(int i = 0; i < batch_size_effective; i++) {
            graycode_of_inputs[i].code = data_to_sketch(ds->ftr_id[done + i].ftr, pivot);
            graycode_of_inputs[i].id = i;
		}
        clock_gettime(CLOCK_METHOD, &tp2);
        cost_preparation_input += e_time(&tp1, &tp2);
        // 入力準備完了

		// ヒルベルト森風のフィルタリングで候補を選ぶ．
        clock_gettime(CLOCK_METHOD, &tp1);
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, NUM_SORTS, candidates);
        clock_gettime(CLOCK_METHOD, &tp2);
        #ifdef ENABLE_STATS
        STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
        #endif
        cost_filtering += e_time(&tp1, &tp2);
		// ヒルベルト森風のフィルタリング完了

        // 各入力について，選ばれた候補を元にBMU選択を行う
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        #endif
		for(int i = 0; i < batch_size_effective; i++) {
            struct timespec local_tp1, local_tp2;

            // 【Priorityによる事前選択】Pre-Selection
            clock_gettime(CLOCK_METHOD, &local_tp1);
            #if defined(_OPENMP) && NUM_THREADS > 1
            int t = omp_get_thread_num();
            #else
            int t = 0;
            #endif
            visited_t *vtbl = vtbl_pool[t];
            CLEAR_VISITED(vtbl);
            // まず，入力に対する候補の重複をチェックしながら，候補のユニットに対する priority を計算する．
			struct_query_sketch qs;
			query_type query = { .query_num = done + i, .ftr = ds->ftr_id[done + i].ftr };
			set_query_sketch(&qs, &query, pivot); // スケッチによる input の priority を計算する準備をする．
            // 候補の priority を求めて，dist に記入
            for(int c = 0; c < CANDIDATES_BUFFER_SIZE; c++) {
                int id = candidates[i][c].data_num;
                // 無効候補（id < 0）と重複を除去（この後の quick_select_k_answer で除外されるように .dist に最大値を記入）
                if(id < 0) { candidates[i][c].dist = UINT_MAX; continue; }
                if(IS_VISITED(vtbl, id)) { candidates[i][c].data_num = -1; candidates[i][c].dist = UINT_MAX; continue; }
                SET_VISITED(vtbl, id); // 訪問済み
                dist_type d = priority(som->sketch[id], &qs);
                candidates[i][c].dist = d;
            }
            // 上位 NUM_K_FOR_BMU 個を確定するために quick_select する．
            quick_select_k_answer(candidates[i], 0, CANDIDATES_BUFFER_SIZE - 1, NUM_K_FOR_BMU);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_pre_selection[t] += e_time(&local_tp1, &local_tp2);
            // 【Priorityによる事前選択】Pre-Selection 完了

            // 【準決勝】Semi-Final【Priorityによる事前選択】で候補になったユニットについて，入力との距離を求めて，
            // それぞれの入力に対して，距離が短いもの NUM_SEED_CANDIDATES 個の候補を選ぶ．（この候補に対して，SLIDE_REFINEMENT により精密化する） 
            // 【要確認】ここでは，NUM_K_FOR_BMU は，100～1000程度で，NUM_SEED_CANDIDATES は，5～20 程度であるので，kNN_buffer は使わない方が速くなるかもしれない．
            //          たとえば，候補の配列 candidates をそのまま使用して，dist に記録されている priority をベクトル距離で上書きして，ソートして選択する． 
            clock_gettime(CLOCK_METHOD, &local_tp1);
            // ここでは，実際の距離で選考するので，上の priority による選考時の訪問情報をクリアする．
            CLEAR_VISITED(vtbl);
            // kNN_buffer を空にして準備する．
            make_empty_kNN_buffer(knn[i]);
            // 候補になっている入力との距離を調べて，kNN_buffer に push して，上位を選択する．
            for(int c = 0; c < NUM_K_FOR_BMU; c++) {
                int id = candidates[i][c].data_num;
                if(id < 0) continue;
                SET_VISITED(vtbl, id); // 訪問済み
                distance_t d = DISTANCE_FOR_SOM(som->weight[id], ds->ftr_id[done + i].ftr, FTR_DIM);
                answer_type ans = { .data_num = id, .dist = d };
                push_kNN_buffer(&ans, knn[i]); // マルチスレッドのときは大丈夫？
            }
            final_flush_kNN_buffer(knn[i]); // バッファ内を距離順にソートして，余分なものを破棄する．
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_semi_final[t] += e_time(&local_tp1, &local_tp2);
            // 準決勝完了

            // 【決勝】各入力に対して Semi-Final で選んだ NUM_SEED_CANDIDATES 個の候補に対して，
            // その周辺 REFINEMENT_STEPS を調べて，最終候補を決定する．
            clock_gettime(CLOCK_METHOD, &local_tp1);
            CLEAR_VISITED(vtbl);
            distance_t min_dist = knn[i]->buff[0].dist; // 事前審査で見つけた最小距離
            int bmu_x = IDX_TO_X(W, knn[i]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[i]->buff[0].data_num); // その格子座標
            for(int v = 0; v < knn[i]->num; v++) {
                SET_VISITED(vtbl, knn[i]->buff[v].data_num);
            }
            for(int c = 0; c < knn[i]->num; c++) {
                int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
                int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
                const int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy = -steps; dy <= steps; dy++) {
                    int y = (cy + dy + H) % H; // トーラス対応
                    for(int dx = -steps; dx <= steps; dx++) {
                        if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                        int x = (cx + dx + W) % W; // トーラス対応
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), ds->ftr_id[done + i].ftr, FTR_DIM);
                        if(d < min_dist) {
                            min_dist = d; bmu_x = x; bmu_y = y;
                        } else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                            // BMU tie-break は必ず行う
                            bmu_x = x; bmu_y = y;
                        }
                    }
                }
            }
            // 上で求めた最終の候補（bmu_x, bmu_y) の周辺をもう一度だけ精査する
            int cx = bmu_x;
            int cy = bmu_y;
            const int steps = 1;
            for(int dy = -steps; dy <= steps; dy++) {
                int y = (cy + dy + H) % H; // トーラス対応
                for(int dx = -steps; dx <= steps; dx++) {
                    if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                    int x = (cx + dx + W) % W; // トーラス対応
                    int idx = IDX_OF_Y_X(W, y, x);
                    if(IS_VISITED(vtbl, idx)) continue;
                    SET_VISITED(vtbl, idx);
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), ds->ftr_id[done + i].ftr, FTR_DIM);
                    if(d < min_dist) {
                        min_dist = d; bmu_x = x; bmu_y = y;
                    } else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                        // BMU tie-break は必ず行う
                        bmu_x = x; bmu_y = y;
                    }
                }
            }
            bmu[i] = (bmu_result_t) { .grid = {.x = bmu_x, .y = bmu_y}, .qe = min_dist };
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_final[t] += e_time(&local_tp1, &local_tp2);
            // 決勝完了
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        #ifdef ENABLE_STATS
        STATS_RECORD.cost_bmu += e_time(&tp3, &tp4);
        #endif
        // 以上で，BMU 選択完了

        // マップする．各データのbmu_idxを配列に格納する．
		for(int i = 0; i < batch_size_effective; i++) {
            bmu_idx[done + i] = IDX_OF_Y_X(W, bmu[i].grid.y, bmu[i].grid.x);
		} // END OF バッチ処理
        done += batch_size_effective;
    } // END OF 全入力処理
    clock_gettime(CLOCK_METHOD, &total_tp2);

    cost_pre_selection = local_cost_pre_selection[0];
    cost_semi_final = local_cost_semi_final[0];
    cost_final = local_cost_final[0];
    for(int t = 1; t < nt; t++) {
        if(cost_pre_selection < local_cost_pre_selection[t]) cost_pre_selection = local_cost_pre_selection[t];;
        if(cost_semi_final < local_cost_semi_final[t]) cost_semi_final = local_cost_semi_final[t];
        if(cost_final < local_cost_final[t]) cost_final = local_cost_final[t];
    }
    printf("cost: input = %.2lf, filtering = %.2lf, preselection = %.2lf, semi-final = %.2lf, final = %.2lf, total = %.2lf\n", 
        cost_preparation_input, cost_filtering, cost_pre_selection, cost_semi_final, cost_final, e_time(&total_tp1, &total_tp2));
	// 後始末
    // 入力データのバッチ処理用バッファ
//	FREE(input_vec, sizeof(vec_t) * BATCH_SIZE); 

//    for(int i = 0; i < BATCH_SIZE; i++) {
//        free_bmu_candidate_buffer(candidates[i]);
//    }

    // スケッチフィルタリングでtop-kを選択するために用いるバッファ
	for(int b = 0; b < BATCH_SIZE; b++) free_kNN_buffer(knn[b]);
    FREE(knn, sizeof(kNN_buffer *) * BATCH_SIZE);

    // バッチ処理内でそれぞれの入力に対する bmu（と true_bmu）．
    FREE(bmu, sizeof(bmu_result_t) * BATCH_SIZE);

    // batch_bmu_candidates に渡すユニットおよび入力のスケッチのGraycode用配列を準備
    FREE(graycode_of_units, sizeof(graycode_with_id_t) * num_units);
    FREE(graycode_of_inputs, sizeof(graycode_with_id_t) * BATCH_SIZE);

}

// som にデータセットをバッチ形式でマップする．
// データセットのデータはファイルから読み込む．
// フィルタリングは，スケッチを Graycode 順にソートしたものを用いるヒルベルト森（風）の手法を用いる．
// som: SOM（ユニットの ケッチは前もって求めておくこと）
// ds: 入力データセット
// pivot: ここでは，入力のスケッチを求めてGraycodeソートを用いるので，必須
// bmu_idx (出力): データのbmuのidx（グリッド位置idx）の配列
void map_dataset_from_ftr_file(som_t *som, int num_ftr_files, char *dataset_ftr_filename[], pivot_type *pivot, int bmu_idx[]) {
    fprintf(stderr, "open ftr files at map_dataset_from_ftr_file (filename = %s, num_files = %d)", dataset_ftr_filename[0], num_ftr_files);
    #if defined(_OPENMP) && NUM_THREADS > 1
    int nt = NUM_THREADS;
    #else
    int nt = 1;
    #endif
	struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, BATCH_SIZE); // block_size = BATCH_SIZE とする．
    int num_input = mf->num_data;
    fprintf(stderr, " OK. num_input = %d, block_size = %d\n", num_input, mf->block_size);

    if(pivot == NULL) { fprintf(stderr, "map_dataset requires pivot."); exit(1); }
    if(som->sketch == NULL) { fprintf(stderr, "map_dataset requires sketches of SOM units."); exit(1); }
    const int H = som->grid_y, W = som->grid_x;
    static int fc = 1;
    if(fc) { fprintf(stderr, "map_dataset: batch size = %d by %d-thread\n", BATCH_SIZE, nt);  fc = 0; }

    // ブロック読込みのためにデータ番号リストを用意する．
    int *data_num = MALLOC(sizeof(int) * num_input);
    for(int i = 0; i < num_input; i++) data_num[i] = i;

    struct timespec total_tp1, total_tp2;
    clock_gettime(CLOCK_METHOD, &total_tp1);

    // フィルタリングで求めた候補から SLIDE-REFINEMENT の種として選択するための kNN_buffer を batch_size 個準備する．
	kNN_buffer **knn = MALLOC(sizeof(kNN_buffer *) * BATCH_SIZE);
	for(int b = 0; b < BATCH_SIZE; b++) knn[b] = new_kNN_buffer(NUM_SEED_CANDIDATES);

    // ヒルベルト森（風）のフィルタリングで候補を選択するために用いるバッファを batch_size 個準備する．
    #ifndef NUM_SORTS
    #define NUM_SORTS 20
    #endif
    #ifndef NUM_AROUND
    #define NUM_AROUND 8
    #endif

    // バッチ内で各入力に対するBMU候補を格納する配列
    #define CANDIDATES_BUFFER_SIZE (2 * NUM_AROUND * NUM_SORTS)
    static answer_type *candidates[BATCH_SIZE] = {NULL};
    if(candidates[0] == NULL) {
        for(int i = 0; i < BATCH_SIZE; i++) {
            candidates[i] = MALLOC(sizeof(answer_type) * CANDIDATES_BUFFER_SIZE);
        }
    }
    // batch_bmu_candidates に渡すユニットのスケッチのGraycode用配列を準備
    int num_units = ((H + GRID_STRIDE_EFFECTIVE - 1) / GRID_STRIDE_EFFECTIVE) * ((W + GRID_STRIDE_EFFECTIVE - 1) / GRID_STRIDE_EFFECTIVE) ;
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * num_units);
    int chk_num_units = 0;
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
            int id = IDX_OF_Y_X(W, y, x);
            graycode_of_units[chk_num_units++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }
    if(chk_num_units != num_units) { fprintf(stderr, "chk_num_units (%d) != num_units (%d)\n", chk_num_units, num_units); exit(1); }
    // batch_bmu_candidates で用いる入力スケッチのGraycode用配列を準備（内容は，バッチ処理内で設定する）
    graycode_with_id_t *graycode_of_inputs = MALLOC(sizeof(graycode_with_id_t) * BATCH_SIZE);
    for(int i = 0; i < BATCH_SIZE; i++) {
        graycode_of_inputs[i].is_unit = 0;
    }

    // バッチ処理内でそれぞれの入力に対する bmu を準備する．
    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    ftr_element_type **input = MALLOC(sizeof(ftr_element_type *) * BATCH_SIZE);

    static visited_t **vtbl_pool = NULL;
    static int tbl_size = 0;
    if(vtbl_pool == NULL) {
        vtbl_pool = MALLOC(sizeof(visited_t *) * nt); 
        for(int t = 0; t < nt; t++) {
            vtbl_pool[t] = new_visited_table(H * W);
            CLEAR_VISITED(vtbl_pool[t]);
        }
        tbl_size = H * W;
    } else if(H * W > tbl_size) {
        for(int t = 0; t < nt; t++) {
            free_visited_table(vtbl_pool[t]);
            vtbl_pool[t] = new_visited_table(H * W);
            CLEAR_VISITED(vtbl_pool[t]);
        }
        tbl_size = H * W;
    } else {
        for(int t = 0; t < nt; t++) {
            CLEAR_VISITED(vtbl_pool[t]);
        }
    }
    struct timespec tp1, tp2, tp3, tp4;

    double cost_pre_selection = 0;
    double cost_semi_final = 0;
    double cost_final = 0;
    double local_cost_pre_selection[nt], local_cost_semi_final[nt], local_cost_final[nt];
    for(int t = 0; t < nt; t++) local_cost_pre_selection[t] = local_cost_semi_final[t] = local_cost_final[t] = 0;
    double cost_filtering = 0;
    double cost_preparation_input = 0;
	// 入力をBATCH_SIZE毎にまとめてSOMにマップする（bmuを選択する）
	int done = 0; // Mapが完了した入力数
	while(done < num_input) {
		// バッチ用の入力データを準備する．
        clock_gettime(CLOCK_METHOD, &tp1);
        clock_gettime(CLOCK_METHOD, &tp3);
		int batch_size_effective = done + BATCH_SIZE < num_input ? BATCH_SIZE : num_input - done;

        // BATCH_SIZE 個の入力を読込む（直列に）
		for(int i = 0; i < batch_size_effective; i++) {
            struct_ftr_id *ftr_id = get_next_ftr_id_from_multi_ftr(mf, data_num, done + i, num_input);
            input[i] = ftr_id->ftr;
		}

        // 入力のスケッチを求める
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for
        #endif
		for(int i = 0; i < batch_size_effective; i++) {
            graycode_of_inputs[i].code = data_to_sketch(input[i], pivot);
            graycode_of_inputs[i].id = i;
		}
        clock_gettime(CLOCK_METHOD, &tp2);
        cost_preparation_input += e_time(&tp1, &tp2);
        // 入力準備完了

		// ヒルベルト森風のフィルタリングで候補を選ぶ．
        clock_gettime(CLOCK_METHOD, &tp1);
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, NUM_SORTS, candidates);
        clock_gettime(CLOCK_METHOD, &tp2);
        #ifdef ENABLE_STATS
        STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
        #endif
        cost_filtering += e_time(&tp1, &tp2);
		// ヒルベルト森風のフィルタリング完了

        // 各入力について，選ばれた候補を元にBMU選択を行う
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        #endif
		for(int i = 0; i < batch_size_effective; i++) {
            struct timespec local_tp1, local_tp2;

            // 【Priorityによる事前選択】Pre-Selection
            clock_gettime(CLOCK_METHOD, &local_tp1);
            #if defined(_OPENMP) && NUM_THREADS > 1
            int t = omp_get_thread_num();
            #else
            int t = 0;
            #endif
            visited_t *vtbl = vtbl_pool[t];
            CLEAR_VISITED(vtbl);
            // まず，入力に対する候補の重複をチェックしながら，候補のユニットに対する priority を計算する．
			struct_query_sketch qs;
			query_type query = { .query_num = done + i, .ftr = input[i] };
			set_query_sketch(&qs, &query, pivot); // スケッチによる input の priority を計算する準備をする．
            // 候補の priority を求めて，dist に記入
            for(int c = 0; c < CANDIDATES_BUFFER_SIZE; c++) {
                int id = candidates[i][c].data_num;
                // 無効候補（id < 0）と重複を除去（この後の quick_select_k_answer で除外されるように .dist に最大値を記入）
                if(id < 0) { candidates[i][c].dist = UINT_MAX; continue; }
                if(IS_VISITED(vtbl, id)) { candidates[i][c].data_num = -1; candidates[i][c].dist = UINT_MAX; continue; }
                SET_VISITED(vtbl, id); // 訪問済み
                dist_type d = priority(som->sketch[id], &qs);
                candidates[i][c].dist = d;
            }
            // 上位 NUM_K_FOR_BMU 個を確定するために quick_select する．
            quick_select_k_answer(candidates[i], 0, CANDIDATES_BUFFER_SIZE - 1, NUM_K_FOR_BMU);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_pre_selection[t] += e_time(&local_tp1, &local_tp2);
            // 【Priorityによる事前選択】Pre-Selection 完了

            // 【準決勝】Semi-Final【Priorityによる事前選択】で候補になったユニットについて，入力との距離を求めて，
            // それぞれの入力に対して，距離が短いもの NUM_SEED_CANDIDATES 個の候補を選ぶ．（この候補に対して，SLIDE_REFINEMENT により精密化する） 
            // 【要確認】ここでは，NUM_K_FOR_BMU は，100～1000程度で，NUM_SEED_CANDIDATES は，5～20 程度であるので，kNN_buffer は使わない方が速くなるかもしれない．
            //          たとえば，候補の配列 candidates をそのまま使用して，dist に記録されている priority をベクトル距離で上書きして，ソートして選択する． 
            clock_gettime(CLOCK_METHOD, &local_tp1);
            // ここでは，実際の距離で選考するので，上の priority による選考時の訪問情報をクリアする．
            CLEAR_VISITED(vtbl);
            // kNN_buffer を空にして準備する．
            make_empty_kNN_buffer(knn[i]);
            // 候補になっている入力との距離を調べて，kNN_buffer に push して，上位を選択する．
            for(int c = 0; c < NUM_K_FOR_BMU; c++) {
                int id = candidates[i][c].data_num;
                if(id < 0) continue;
                SET_VISITED(vtbl, id); // 訪問済み
                distance_t d = DISTANCE_FOR_SOM(som->weight[id], input[i], FTR_DIM);
                answer_type ans = { .data_num = id, .dist = d };
                push_kNN_buffer(&ans, knn[i]); // マルチスレッドのときは大丈夫？
            }
            final_flush_kNN_buffer(knn[i]); // バッファ内を距離順にソートして，余分なものを破棄する．
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_semi_final[t] += e_time(&local_tp1, &local_tp2);
            // 準決勝完了

            // 【決勝】各入力に対して Semi-Final で選んだ NUM_SEED_CANDIDATES 個の候補に対して，
            // その周辺 REFINEMENT_STEPS を調べて，最終候補を決定する．
            clock_gettime(CLOCK_METHOD, &local_tp1);
            CLEAR_VISITED(vtbl);
            distance_t min_dist = knn[i]->buff[0].dist; // 事前審査で見つけた最小距離
            int bmu_x = IDX_TO_X(W, knn[i]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[i]->buff[0].data_num); // その格子座標
            for(int v = 0; v < knn[i]->num; v++) {
                SET_VISITED(vtbl, knn[i]->buff[v].data_num);
            }
            for(int c = 0; c < knn[i]->num; c++) {
                int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
                int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
                const int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy = -steps; dy <= steps; dy++) {
                    int y = (cy + dy + H) % H; // トーラス対応
                    for(int dx = -steps; dx <= steps; dx++) {
                        if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                        int x = (cx + dx + W) % W; // トーラス対応
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input[i], FTR_DIM);
                        if(d < min_dist) {
                            min_dist = d; bmu_x = x; bmu_y = y;
                        } else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                            // BMU tie-break は必ず行う
                            bmu_x = x; bmu_y = y;
                        }
                    }
                }
            }
            // 上で求めた最終の候補（bmu_x, bmu_y) の周辺をもう一度だけ精査する
            int cx = bmu_x;
            int cy = bmu_y;
            const int steps = 1;
            for(int dy = -steps; dy <= steps; dy++) {
                int y = (cy + dy + H) % H; // トーラス対応
                for(int dx = -steps; dx <= steps; dx++) {
                    if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                    int x = (cx + dx + W) % W; // トーラス対応
                    int idx = IDX_OF_Y_X(W, y, x);
                    if(IS_VISITED(vtbl, idx)) continue;
                    SET_VISITED(vtbl, idx);
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input[i], FTR_DIM);
                    if(d < min_dist) {
                        min_dist = d; bmu_x = x; bmu_y = y;
                    } else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                        // BMU tie-break は必ず行う
                        bmu_x = x; bmu_y = y;
                    }
                }
            }
            bmu[i] = (bmu_result_t) { .grid = {.x = bmu_x, .y = bmu_y}, .qe = min_dist };
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_final[t] += e_time(&local_tp1, &local_tp2);
            // 決勝完了
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        #ifdef ENABLE_STATS
        STATS_RECORD.cost_bmu += e_time(&tp3, &tp4);
        #endif
        // 以上で，BMU 選択完了

        // マップする．各データのbmu_idxを配列に格納する．
		for(int i = 0; i < batch_size_effective; i++) {
            bmu_idx[done + i] = IDX_OF_Y_X(W, bmu[i].grid.y, bmu[i].grid.x);
		} // END OF バッチ処理
        done += batch_size_effective;
        fprintf(stderr, "map done %10d\r", done);
    } // END OF 全入力処理
    clock_gettime(CLOCK_METHOD, &total_tp2);

    cost_pre_selection = local_cost_pre_selection[0];
    cost_semi_final = local_cost_semi_final[0];
    cost_final = local_cost_final[0];
    for(int t = 1; t < nt; t++) {
        if(cost_pre_selection < local_cost_pre_selection[t]) cost_pre_selection = local_cost_pre_selection[t];;
        if(cost_semi_final < local_cost_semi_final[t]) cost_semi_final = local_cost_semi_final[t];
        if(cost_final < local_cost_final[t]) cost_final = local_cost_final[t];
    }
    printf("cost: input = %.2lf, filtering = %.2lf, preselection = %.2lf, semi-final = %.2lf, final = %.2lf, total = %.2lf\n", 
        cost_preparation_input, cost_filtering, cost_pre_selection, cost_semi_final, cost_final, e_time(&total_tp1, &total_tp2));
	// 後始末
    // 入力データのバッチ処理用バッファ
//	FREE(input_vec, sizeof(vec_t) * BATCH_SIZE); 

//    for(int i = 0; i < BATCH_SIZE; i++) {
//        free_bmu_candidate_buffer(candidates[i]);
//    }
    fflush(stdout);
    fprintf(stderr, "FREE data_num");
    FREE(data_num, sizeof(int) * num_input);
    fprintf(stderr, "DONE\n");
    fprintf(stderr, "FREE input ... ");
    FREE(input, sizeof(ftr_element_type *) * BATCH_SIZE);
    fprintf(stderr, "DONE\n");

    // スケッチフィルタリングでtop-kを選択するために用いるバッファ
	for(int b = 0; b < BATCH_SIZE; b++) free_kNN_buffer(knn[b]);
    FREE(knn, sizeof(kNN_buffer *) * BATCH_SIZE);

    // バッチ処理内でそれぞれの入力に対する bmu（と true_bmu）．
    FREE(bmu, sizeof(bmu_result_t) * BATCH_SIZE);

    // batch_bmu_candidates に渡すユニットおよび入力のスケッチのGraycode用配列を準備
    FREE(graycode_of_units, sizeof(graycode_with_id_t) * num_units);
    FREE(graycode_of_inputs, sizeof(graycode_with_id_t) * BATCH_SIZE);

    fprintf(stderr, "return map_dataset_from_ftr_file DONE!\n");

}

// データセットの Sketch を求める．
// データセットのデータはファイルから読み込む．
// pivot: 
// sketch (出力): データのsketchの配列．呼び出し元で割り当てておくこと
void make_sketch_of_dataset(struct_multi_ftr *mf, pivot_type *pivot, sketch_type sketch[]) {
    #if defined(_OPENMP) && NUM_THREADS > 1
    int nt = NUM_THREADS;
    #else
    int nt = 1;
    #endif
    int num_data = mf->num_data;
    int block_size = mf->block_size;
    fprintf(stderr, "make sketch of dataset: num_input = %d, block_size = %d\n", num_data, block_size);

    // ブロック読込みのためにデータ番号リストを用意する．
    int *data_num = MALLOC(sizeof(int) * num_data);
    for(int i = 0; i < num_data; i++) data_num[i] = i;
    ftr_element_type **input = MALLOC(sizeof(ftr_element_type *) * block_size);

    struct timespec tp1, tp2;

	// 入力をBATCH_SIZE毎にまとめてSOMにマップする（bmuを選択する）
    clock_gettime(CLOCK_METHOD, &tp1);
	int done = 0; // Mapが完了した入力数
	while(done < num_data) {
        // BATCH_SIZE 個の入力を読込む（直列に）
		int batch_size_effective = done + block_size < num_data ? block_size : num_data - done;
		for(int i = 0; i < batch_size_effective; i++) {
            struct_ftr_id *ftr_id = get_next_ftr_id_from_multi_ftr(mf, data_num, done + i, num_data);
            input[i] = ftr_id->ftr;
		}
        // 入力のスケッチを求める
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for
        #endif
        for(int i = 0; i < batch_size_effective; i++) {
            sketch[done + i] = data_to_sketch(input[i], pivot);
        }
        // 入力準備完了
        done += batch_size_effective;
        fprintf(stderr, "map done %10d\r", done);
    } // END OF 全入力処理
    clock_gettime(CLOCK_METHOD, &tp2);
    double cost = e_time(&tp1, &tp2);

    // 後始末
    FREE(data_num, sizeof(int) * num_data);
    FREE(input, sizeof(ftr_element_type *) * block_size);
    fprintf(stderr, "make_sketch_of_dataset done. cost = %.2lf\n", cost);

}

void save_sketch(char *filename, sketch_type sketch[], int num_data) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", filename); exit(1); }
    if (fwrite(&num_data, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    int sketch_size = sizeof(sketch_type);
    if (fwrite(&sketch_size, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(sketch, sizeof(sketch_type), num_data, fp) != (size_t)num_data)  { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }

    fclose(fp);
}

// 互換性チェック付き読み込み（エラー時は，全体を終了（exit(1)））
void load_sketch(char *filename, sketch_type sketch[], int expected_num_data) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", filename); exit(1); }

    int file_num_data, file_sketch_size;

    if (fread(&file_num_data, sizeof(int), 1, fp) != 1) { 
        fclose(fp);
        fprintf(stderr, "fread error (%s)\n", filename);
        exit(1); 
    }
    if (fread(&file_sketch_size, sizeof(int), 1, fp) != 1) { 
        fclose(fp);
        fprintf(stderr, "fread error (%s)\n", filename);
        exit(1); 
    }

    // 互換性チェック
    if (file_num_data != expected_num_data || file_sketch_size != sizeof(sketch_type)) {
        fclose(fp);
        fprintf(stderr, "Error: sketch file incompatible (file: number of data = %d, sketch size =%d, expected: number of data = %d, sketch size =%d)\n",
                file_num_data, file_sketch_size, expected_num_data, (int)sizeof(sketch_type));
        exit(1); 
    }

    // メモリ確保は呼び出し元で行うこと
    if (fread(sketch, sizeof(sketch_type), file_num_data, fp) != (size_t)file_num_data) {
        fclose(fp); 
        fprintf(stderr, "cannot fread bmu_idx_sorted (%s)\n", filename);
        exit(1); 
    }
    fclose(fp);
}

/*
// som に入力データをバッチ形式でマップする．
// som: SOM
// work: 入力を受け取るための作業域（合成データを作る）
// num_input: 入力データ総数
// pivot: スケッチフィルタリングを用いるときのピボット．使わないときは NULL
void map_data_batch(som_t *som, work_for_mixing_data *work, int num_input, pivot_type *pivot) {
	const int H = som->grid_y, W = som->grid_x;
    static int fc = 1;
    if(fc) { fprintf(stderr, "batch size = %d\n", BATCH_SIZE); fc = 0; }

    // 入力データのバッチ処理用バッファ
	ftr_element_type **input = MALLOC(sizeof(ftr_element_type *) * BATCH_SIZE); 

    // スケッチフィルタリングでtop-kを選択するために用いるバッファを BATCH_SIZE 個準備する．
	kNN_buffer **knn = MALLOC(sizeof(kNN_buffer *) * BATCH_SIZE);
	for(int b = 0; b < BATCH_SIZE; b++) knn[b] = new_kNN_buffer(NUM_K_FOR_BMU);

    // バッチ処理内でそれぞれの入力に対する bmu（と true_bmu（正答率を調べる場合））を準備する．
    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    #ifdef MEASURE_TE
    bmu_result_t *second_bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    #endif
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
    bmu_result_t *true_bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    #endif

	// フィルタリングで入力のBMU候補となったものをユニットごとにまとめるリストを準備する．
	typedef struct{
		int idx[BATCH_SIZE];	// 対応するユニットをBMU候補としている入力の番号（ここでは，バッチ内での順番）
		int num;				// 候補としている（バッチ内の）入力数
	} in_list_t;

    in_list_t *in_list = MALLOC(sizeof(in_list_t) * H * W);

    // マップするときに入力のラベルを覚えておくための配列
    #ifdef MNIST
    int *label = MALLOC(sizeof(int) * BATCH_SIZE);
    #endif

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
    // 訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    CLEAR_VISITED(vtbl);
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first = 1;
    #endif

//    #define PRINT_SUM(n,v) { int sum = 0; for(int j = 0; j < FTR_DIM; j++) sum += v[j]; printf("n = %d, sum = %d\n", n, sum); }

	// 入力をBATCH_SIZE毎にまとめてSOMにマップする（bmuを選択する）
	int done = 0; // Mapが完了した入力数
	while(done < num_input) {
        struct timespec tp1, tp2;
		// バッチ用の入力データを準備する．
		int i = 0;
		for(i = 0; i < BATCH_SIZE && done + i < num_input; i++) {
			struct_ftr_id *ftr_id = get_next_mixed_data(work);
			memcpy(input[i], ftr_id->ftr, sizeof(vec_t)); // ftr_idはwork内のバッファへのポインタなので，コピーする．
// PRINT_SUM(i, input[i])
            #ifdef MNIST
            label[i] = ftr_id->data_id.label;
            #endif
		}
		int batch_size_effective = i;
        clock_gettime(CLOCK_METHOD, &tp1);

		// スケッチフィルタリングで候補を選ぶ．
		for(int i = 0; i < batch_size_effective; i++) {
			struct_query_sketch qs;
			query_type query = { .query_num = done + i, .ftr = input[i] };
			set_query_sketch(&qs, &query, pivot); // スケッチによる input の priority を計算する準備をする．
			make_empty_kNN_buffer(knn[i]);
			knn[i]->k = NUM_K_FOR_BMU;	// 下でフィルタリングで用意した kNN_buffer の k を書き換えて流用しているので，リセットする．
			select_bmu_candidates(knn[i], &qs, som);

            // スケッチフィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
            // 【要注意】マルチスレッドのときは，大丈夫？
            #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
                true_bmu[i] = (bmu_result_t){ .grid = {.x = 0, .y = 0}, .qe = 0 };
                if(first) { fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive by map_data_batch\n"); first = 0; }
                true_bmu[i] = select_bmu_naive(som, input[i]);
                for(int k = 0; k < knn[i]->num; k++) {
                    int x = IDX_TO_X(som->grid_x, knn[i]->buff[k].data_num);
                    int y = IDX_TO_Y(som->grid_x, knn[i]->buff[k].data_num);
                    if((x == true_bmu[i].grid.x) && (y == true_bmu[i].grid.y)) {
                        STATS_RECORD.true_bmu_correctly_selected_by_sketch++; // ここの書き込みは，マルチスレッドのときには【要注意】
                        break;
                    }
                }
            #endif
		}
		// 候補となったユニットごとに入力をまとめる（ここは，並列化しない）
		for(int u = 0; u < H * W; u++) in_list[u].num = 0;
		for(int i = 0; i < batch_size_effective; i++) {
			for(int k = 0; k < knn[i]->num; k++) {
				int u = knn[i]->buff[k].data_num; // 候補ユニットのidx
				int n = in_list[u].num;		// このユニット u を候補としている入力数
				in_list[u].idx[n++] = i; 		// input[i] がユニット u を候補としている．
				in_list[u].num = n;
			}
		}

		// 【事前選択】フィルタリングで候補になったユニットについて，入力との距離を求めて，
		// それぞれの入力に対して，距離が短いもの NUM_SEED_CANDIDATES 個の候補を選ぶ．（この候補に対して，SLIDE_REFINEMENT により精密化する） 
        // knn バッファを空にして準備する．
		for(int i = 0; i < batch_size_effective; i++) {
			make_empty_kNN_buffer(knn[i]);
			knn[i]->k = NUM_SEED_CANDIDATES;	// 上のフィルタリングで用意した kNN_buffer の k を書き換えて流用する．
		}
        // ユニット毎に，候補になっている入力との距離を調べて，kNN_buffer に push して，上位を選択する．
        // （注意）ここでは，2重ループの外側は，ユニットで回す．（ここで，速度が稼げないときは，バッチ処理化をやり方を変えないとダメ）
		for(int u = 0; u < H * W; u++) {
			vec_t *v = &WEIGHT_OF(som, IDX_TO_Y(W, u), IDX_TO_X(W, u)); // 内側のループでは，v が固定される．
			for(int j = 0; j < in_list[u].num; j++) {
				int idx = in_list[u].idx[j];
				distance_t d = DISTANCE_FOR_SOM(*v, input[idx], FTR_DIM);
                answer_type ans = { .data_num = u, .dist = d };
				push_kNN_buffer(&ans, knn[idx]); // マルチスレッドのときは大丈夫？
			}
		}
		for(int i = 0; i < batch_size_effective; i++) {
			final_flush_kNN_buffer(knn[i]); // バッファ内を距離順にソートして，余分なものを破棄する．
		}

        // 各入力に対して選んだ NUM_SEED_CANDIDATES 個の候補に対して，
		// その周辺 REFINEMENT_STEPS を調べて，最終候補を決定する．
		for(int i = 0; i < batch_size_effective; i++) {
		    // 各候補の周囲ユニットを精査
		    distance_t min_dist = knn[i]->buff[0].dist; // 事前審査で見つけた最小距離
		    int bmu_x = IDX_TO_X(W, knn[i]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[i]->buff[0].data_num); // その格子座標
		    #ifdef MEASURE_TE
                distance_t second_min; // 事前審査で見つけた2番目に小さい距離
                int second_x, second_y;
                if(knn[i]->num > 1) {
                    second_min = knn[i]->buff[1].dist; // 事前審査で見つけた2番目に小さい距離
                    second_x = IDX_TO_X(W, knn[i]->buff[1].data_num); second_y = IDX_TO_Y(W, knn[i]->buff[1].data_num);
                } else {
                    second_min = UINT_MAX;
                    second_x = -1; second_y = -1;
                }
		    #endif
			for(int v = 0; v < knn[i]->num; v++) {
				SET_VISITED(vtbl, knn[i]->buff[v].data_num);
			}
			for(int c = 0; c < knn[i]->num; c++) {
				int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
				int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
				const int steps = REFINEMENT_STEPS_EFFECTIVE;
				for(int dy = -steps; dy <= steps; dy++) {
					int y = (cy + dy + H) % H; // トーラス対応
					for(int dx = -steps; dx <= steps; dx++) {
						if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
						int x = (cx + dx + W) % W; // トーラス対応
						int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
						distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input[i], FTR_DIM);
						if(d < min_dist) {
						#ifdef MEASURE_TE
						second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
						#endif
						min_dist = d; bmu_x = x; bmu_y = y;
						} else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
							// BMU tie-break は必ず行う
							#ifdef MEASURE_TE
							second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
							#endif
							bmu_x = x; bmu_y = y;
						}
						#ifdef MEASURE_TE
						else if(idx != IDX_OF_Y_X(W, bmu_y, bmu_x) && (d < second_min ||(d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x)))) {
					    	second_min = d; second_x = x; second_y = y;
						}
						#endif
					}
				}
			}
            // 上で求めた最終の候補（bmu_x, bmu_y) の周辺をもう一度だけ精査する
            int cx = bmu_x;
            int cy = bmu_y;
            const int steps = 1;
            for(int dy = -steps; dy <= steps; dy++) {
                int y = (cy + dy + H) % H; // トーラス対応
                for(int dx = -steps; dx <= steps; dx++) {
                    if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                    int x = (cx + dx + W) % W; // トーラス対応
                    int idx = IDX_OF_Y_X(W, y, x);
                    if(IS_VISITED(vtbl, idx)) continue;
                    SET_VISITED(vtbl, idx);
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input[i], FTR_DIM);
                    if(d < min_dist) {
                    #ifdef MEASURE_TE
                    second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                    #endif
                    min_dist = d; bmu_x = x; bmu_y = y;
                    } else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
                        // BMU tie-break は必ず行う
                        #ifdef MEASURE_TE
                        second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                        #endif
                        bmu_x = x; bmu_y = y;
                    }
                    #ifdef MEASURE_TE
                    else if(idx != IDX_OF_Y_X(W, bmu_y, bmu_x) && (d < second_min ||(d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x)))) {
                        second_min = d; second_x = x; second_y = y;
                    }
                    #endif
                }
            }
            bmu[i] = (bmu_result_t) { .grid = {.x = bmu_x, .y = bmu_y}, .qe = min_dist };
            #ifdef MEASURE_TE
            second_bmu[i] = (bmu_result_t) { .grid = {.x = second_x, .y = second_y}, .qe = second_min };
            #endif
        }
        // 以上で，BMU 選択完了
        clock_gettime(CLOCK_METHOD, &tp2);
        #ifdef ENABLE_STATS
        STATS_RECORD.cost_bmu += e_time(&tp1, &tp2);
        #endif

        // マップする．選ばれたユニットの selected や label などを更新する．
        // bmu の info（BMU に選ばれた回数やQE）を記録
		for(int i = 0; i < batch_size_effective; i++) {
            int bmu_idx = IDX_OF_Y_X(W, bmu[i].grid.y, bmu[i].grid.x);
            som->info[bmu_idx].selected++;
            #ifdef ENABLE_STATS
            if(som->info[bmu_idx].selected == 1) STATS_RECORD.num_live_units++;
            #endif
            som->info[bmu_idx].sum2_qe += bmu[i].qe;
            som->info[bmu_idx].sum_qe += sqrt(bmu[i].qe);
            #ifdef MNIST
            if(label[i] < 10) {
                som->info[bmu_idx].label_count[label[i]]++;
            } else {
                som->info[bmu_idx].unknown_count++;
            }
            #endif

			// 統計処理を行う
		    #ifdef ENABLE_STATS
		        #ifdef REPORT_ANN_BMU
		            if((bmu[i].grid.x == true_bmu[i].grid.x) && (bmu[i].grid.y == true_bmu[i].grid.y)) {
		                STATS_RECORD.true_bmu_correctly_selected++;
		            }
		        #endif
		        STATS_RECORD.sum_qe += sqrt(bmu[i].qe);
		        STATS_RECORD.sum2_qe += bmu[i].qe;
		        #ifdef MEASURE_TE
		            // secondが有効なときのみ 
		            if (second_bmu[i].grid.x >= 0) {
		                int dx = abs(bmu[i].grid.x - second_bmu[i].grid.x); dx = dx < (W - dx) ? dx : (W - dx);
		                int dy = abs(bmu[i].grid.y - second_bmu[i].grid.y); dy = dy < (H - dy) ? dy : (H - dy);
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
		} // END OF バッチ処理
        done += batch_size_effective;
    } // END OF 全入力処理
	
	// 後始末
    // 入力データのバッチ処理用バッファ
	FREE(input, sizeof(vec_t) * BATCH_SIZE); 

    // スケッチフィルタリングでtop-kを選択するために用いるバッファ
	for(int b = 0; b < BATCH_SIZE; b++) free_kNN_buffer(knn[b]);
    FREE(knn, sizeof(kNN_buffer *) * BATCH_SIZE);

    // バッチ処理内でそれぞれの入力に対する bmu（と true_bmu（正答率を調べる場合））を準備する．
    FREE(bmu, sizeof(bmu_result_t) * BATCH_SIZE);
    #ifdef MEASURE_TE
    FREE(second_bmu, sizeof(bmu_result_t) * BATCH_SIZE);
    #endif
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
    FREE(true_bmu, sizeof(bmu_result_t) * BATCH_SIZE);
    #endif

	// フィルタリングで入力のBMU候補となったものをユニットごとにまとめるリスト
    FREE(in_list, sizeof(in_list_t) * H * W);
}
*/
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

/*
// som の weight を保存する．保存時は uint8 (MNIST) にする．
// DEEP1B や PUBMED23 のときは，signed なので注意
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
*/
void save_som_weight(const char *filename, const som_t *som)
{
    const int H = som->grid_y;
    const int W = som->grid_x;

    FILE *fp = fopen(filename, "wb");
    if (!fp) exit(1);

    // 幅・高さ・次元を先頭に保存
    fwrite(&som->grid_x, sizeof(int), 1, fp);
    fwrite(&som->grid_y, sizeof(int), 1, fp);
    int dim = FTR_DIM;
    fwrite(&dim, sizeof(int), 1, fp);

    // 符号付きかどうかを判定
    const int is_signed = ((ftr_element_type)-1 < 0);

    const int minv = is_signed ? -128 : 0;
    const int maxv = is_signed ? 127 : 255;

    ftr_element_type buf[FTR_DIM];

    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            for (int i = 0; i < FTR_DIM; i++) {
                double w = WEIGHT_OF(som, y, x)[i];
                int v = (int)lrint(w);
                if (v < minv) v = minv;
                if (v > maxv) v = maxv;
                buf[i] = (ftr_element_type)v;
            }
            fwrite(buf, sizeof(ftr_element_type), FTR_DIM, fp);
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
                ftr_element_type a[FTR_DIM];
                if(fread(a, sizeof(ftr_element_type), dim, fp) != dim) exit(1);
                for(int i = 0; i < FTR_DIM; i++) {
                    WEIGHT_OF(som, y, x)[i] = a[i];
                }
            #else
                if(fread(WEIGHT_OF(som,y,x), sizeof(ftr_element_type), dim, fp) != dim) exit(1);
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

static double length(vec_t v) {
    double sum = 0;
    for(int i = 0; i < FTR_DIM; i++) sum += v[i] * v[i];
    return sqrt(sum);
}

void print_unit_length_stats(som_t *som) {
    int H = som->grid_y, W = som->grid_x;
    double lg_sum = 0, lg2_sum = 0;
    int num_units = 0;
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            double lg = length(WEIGHT_OF(som, y, x));
            lg_sum += lg;
            lg2_sum += lg * lg;
            num_units++;
        }
    }
    double ave = lg_sum / num_units;
    double std = sqrt(lg2_sum / num_units - ave * ave);
    printf("number of units = %d, average length of unit weight = %.2lf, std = %.2lf\n", num_units, ave, std);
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

// Sketch -> Gray code 変換（ビット順シャッフル対応）
sketch_type sketch_to_graycode(sketch_type sketch, int width, const unsigned char index_order[]) {
    sketch_type perm = 0;
    for (int i = 0; i < width; i++) {
        int src = index_order[i];
        sketch_type bit = (sketch >> src) & 1U;
        perm |= bit << i;
    }
    return perm ^ (perm >> 1); // Gray code 変換
}

// index_order[0..width-1] の並びをランダムにシャッフル
void shuffle_index_order(unsigned char index_order[], int width, int seed) {
    rng_t state;
    rng_seed(&state, seed); // 乱数SEEDを設定
    rng_next(&state); 
    // Fisher–Yates (Knuth) シャッフル
    for (int i = width - 1; i > 0; i--) {
        int j = rng_next(&state) % (i + 1);
        unsigned char tmp = index_order[i];
        index_order[i] = index_order[j];
        index_order[j] = tmp;
    }
}

/*
typedef struct {
    sketch_type code;     // 30ビットスケッチの graycode
    int id;               // 元のID（ユニット番号 or 入力番号）
    char is_unit;         // true = SOMユニット, false = 入力
} graycode_with_id_t;
*/
// qsort 用比較関数
int cmp_graycode_with_id_t(const void *a, const void *b) {
    const graycode_with_id_t *ea = (const graycode_with_id_t *)a;
    const graycode_with_id_t *eb = (const graycode_with_id_t *)b;
    if (ea->code < eb->code) return -1;
    if (ea->code > eb->code) return 1;
    if (ea->id < eb->id) return -1;
    if (ea->id > eb->id) return 1;
    return 0;
}

#ifndef NUM_AROUND
#define NUM_AROUND 2
#endif
/*
typedef struct {
    answer_type *buff;        // 候補ユニットの id（格子座標を1次元で表したもの）の配列
    int size;       // 配列の大きさ
    int num;        // 格納済み候補数
} bmu_candidate_buffer_t;
*/
/*
bmu_candidate_buffer_t *new_bmu_candidate_buffer(int size) {
    bmu_candidate_buffer_t *c = MALLOC(sizeof(bmu_candidate_buffer_t));
    c->buff = MALLOC(sizeof(answer_type) * size);
    c->size = size;
    c->num = 0;
    return c;
}

void free_bmu_candidate_buffer(bmu_candidate_buffer_t *c) {
    FREE(c->buff, sizeof(answer_type) * c->size);
    FREE(c, sizeof(bmu_candidate_buffer_t));
}

// arr は Gray code 順にソート済み
// n_total = arr の要素数
// candidates[i_input][*] に BMU 候補 id を格納
#define MAX_CANDIDATES (NUM_AROUND*2)

void collect_bmu_candidates_from_sorted_gray_code(graycode_with_id_t *arr, int n, bmu_candidate_buffer_t *candidates[])
{
    int unit_buff[MAX_CANDIDATES];
    for(int i = 0; i < MAX_CANDIDATES; i++) unit_buff[i] = -1;

    for(int i = 0; i < n; i++) {
        if(arr[i].is_unit) {
            // バッファ全体を左にシフトして最新ユニットIDを追加
            for(int j=0;j<MAX_CANDIDATES-1;j++)
                unit_buff[j] = unit_buff[j+1];
            unit_buff[MAX_CANDIDATES-1] = arr[i].id;
        } else {
            // 入力の場合は現在のバッファをコピー
            bmu_candidate_buffer_t *c = candidates[arr[i].id];
            int base = c->num; // コピー前のバッファの要素数
            if(base + MAX_CANDIDATES > c->size) { fprintf(stderr,"candidates buffer full\n"); exit(1); }
            for(int j = 0; j < MAX_CANDIDATES; j++) {
                c->buff[base + j].data_num = unit_buff[j];
            }
            c->num += MAX_CANDIDATES;
        }
    }
}

// ------------------------------------------------------------
// バッチ形式 BMU 候補取得
//  units: ユニットのスケッチとid（ユニットの格子座標を表す）種別の構造体の配列, num_units: ユニット数
//  inputs: 入力のスケッチとid（入力の通し番号）種別の構造体の配列, num_inputs: 入力数
//  width: スケッチのビット長
//  num_mappings: 森の数（座標軸シャッフルの数）
//  candidates: 入力ごとのBMU候補を格納する2次元配列
// ------------------------------------------------------------
void batch_bmu_candidates(graycode_with_id_t *units, int num_units,
                          graycode_with_id_t *inputs, int num_inputs,
                          int width, int num_mappings,
                          bmu_candidate_buffer_t *candidates[])
{
    int total = num_units + num_inputs;
    graycode_with_id_t *arr = (graycode_with_id_t *)malloc(sizeof(graycode_with_id_t) * total);
    unsigned char index_order[width];
    // index_order を初期化
    for (int i = 0; i < width; i++) index_order[i] = i;

    // 複数の森（座標シャッフル）に対応
    for (int m = 0; m < num_mappings; m++) {
        shuffle_index_order(index_order, width, m + 1); // m + 1 を乱数SEED
        // ユニットを Gray code に変換して配列に格納
        for (int i = 0; i < num_units; i++) {
            arr[i].code = sketch_to_graycode(units[i].code, width, index_order);
            arr[i].id = units[i].id;        // ユニットID
            arr[i].is_unit = 1;
        }
        // 入力を Gray code に変換して配列に格納
        for (int i = 0; i < num_inputs; i++) {
            arr[num_units + i].code = sketch_to_graycode(inputs[i].code, width, index_order);
            arr[num_units + i].id = inputs[i].id; // 入力ID
            arr[num_units + i].is_unit = 0;
        }

        // Gray code 順にソート
//        qsort(arr, total, sizeof(graycode_with_id_t), cmp_graycode_with_id_t);
//        quick_partial_sort(arr, 0, total - 1);
        radix_sort_graycode(arr, total);
        // ソート済み配列から BMU 候補を取り出して candidates 配列に格納
        collect_bmu_candidates_from_sorted_gray_code(arr, total, candidates);
    }

    free(arr);
}
*/

#define MAX_CANDIDATES (NUM_AROUND*2)

// arr は Gray code 順にソート済み
// n_total = arr の要素数
// candidates[i_input][*] に BMU 候補 id を格納
// sort_num 本目のソートから候補を選んでいるので，candidates に格納する位置をそれに合わせて調整して，マルチスレッドに対応
void collect_bmu_candidates_from_sorted_gray_code(graycode_with_id_t *arr, int n, answer_type *candidates[], int sort_num)
{
    int unit_buff[MAX_CANDIDATES];
    for(int i = 0; i < MAX_CANDIDATES; i++) unit_buff[i] = -1;

    for(int i = 0; i < n; i++) {
        if(arr[i].is_unit) {
            // バッファ全体を左にシフトして最新ユニットIDを追加
            for(int j=0;j<MAX_CANDIDATES-1;j++)
                unit_buff[j] = unit_buff[j+1];
            unit_buff[MAX_CANDIDATES-1] = arr[i].id;
        } else {
            // 入力の場合は現在のバッファをコピー
            answer_type *c = candidates[arr[i].id] + sort_num * MAX_CANDIDATES;
            for(int j = 0; j < MAX_CANDIDATES; j++) {
                c[j].data_num = unit_buff[j];
            }
        }
    }
}

// ------------------------------------------------------------
// バッチ形式「ヒルベルト森（風）」 BMU 候補取得
//  units: ユニットのスケッチとid（ユニットの格子座標を表す）種別の構造体の配列, num_units: ユニット数
//  inputs: 入力のスケッチとid（入力の通し番号）種別の構造体の配列, num_inputs: 入力数
//  width: スケッチのビット長
//  num_mappings: 森の数（座標軸シャッフルの数）
//  candidates: 入力ごとのBMU候補を格納する2次元配列
// ------------------------------------------------------------
void batch_bmu_candidates(graycode_with_id_t *units, int num_units,
                          graycode_with_id_t *inputs, int num_inputs,
                          int width, int num_mappings,
                          answer_type *candidates[])
{
    int total = num_units + num_inputs;
    #if defined(_OPENMP) && NUM_THREADS > 1
    int nt = NUM_THREADS;
    static graycode_with_id_t *arr_pool[NUM_THREADS] = {NULL};
    static unsigned char *index_order_pool[NUM_THREADS];
    if(arr_pool[0] == NULL) {
        for(int t = 0; t < nt; t++) {
            arr_pool[t]= (graycode_with_id_t *)malloc(sizeof(graycode_with_id_t) * total);
            index_order_pool[t] = malloc(sizeof(unsigned char) * width);
        }
    }
    #else
        static graycode_with_id_t *arr = NULL;
        if(arr == NULL) arr = malloc(sizeof(graycode_with_id_t) * total);
        unsigned char index_order[width];
    #endif

    // 複数の森（座標シャッフル）に対応
    #if defined(_OPENMP) && NUM_THREADS > 1
    omp_set_num_threads(NUM_THREADS);
    #pragma omp parallel for schedule(static)
    #endif
    for (int m = 0; m < num_mappings; m++) {
        #if defined(_OPENMP) && NUM_THREADS > 1
        int t = omp_get_thread_num();
        graycode_with_id_t *arr = arr_pool[t];
        unsigned char *index_order = index_order_pool[t];
        #endif
        for(int i = 0; i < width; i++) index_order[i] = i;
        shuffle_index_order(index_order, width, m + 1); // m + 1 を乱数SEED
        // ユニットを Gray code に変換して配列に格納
        for (int i = 0; i < num_units; i++) {
            arr[i].code = sketch_to_graycode(units[i].code, width, index_order);
            arr[i].id = units[i].id;        // ユニットID
            arr[i].is_unit = 1;
        }
        // 入力を Gray code に変換して配列に格納
        for (int i = 0; i < num_inputs; i++) {
            arr[num_units + i].code = sketch_to_graycode(inputs[i].code, width, index_order);
            arr[num_units + i].id = inputs[i].id; // 入力ID
            arr[num_units + i].is_unit = 0;
        }

        // Gray code 順にソート
//        qsort(arr, total, sizeof(graycode_with_id_t), cmp_graycode_with_id_t);
//        quick_partial_sort(arr, 0, total - 1);
        radix_sort_graycode(arr, total);
        // ソート済み配列から BMU 候補を取り出して candidates 配列に格納
        collect_bmu_candidates_from_sorted_gray_code(arr, total, candidates, m);
    }
}

/*
int main() {
    // 例: ユニット5個、入力3個
    int num_units = 5;
    int num_inputs = 3;
    int width = 30;
    unsigned char index_order[30]; // ビット順シャッフル
    for (int i = 0; i < width; i++) index_order[i] = i; // まずは順番通り

    Element *arr = malloc(sizeof(Element) * (num_units + num_inputs));
    // --- 初期化: sketch と id, is_unit を設定 ---

    // 1. Gray code 変換
    for (int i = 0; i < num_units + num_inputs; i++) {
        arr[i].sketch = sketch_to_graycode(arr[i].sketch, width, index_order);
    }

    // 2. ソート
    qsort(arr, num_units + num_inputs, sizeof(Element), cmp_element);

    // 3. BMU候補取得
    int candidate_ids[10]; // 前後候補を格納
    get_bmu_candidates(arr, num_units + num_inputs, candidate_ids, 10);

    free(arr);
    return 0;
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

/*
typedef struct {
unsigned long long *bittbl;
int size;
} visited_t;
*/

visited_t *new_visited_table(int size) {
    visited_t *v = MALLOC(sizeof(visited_t));
    v->bittbl = MALLOC(WORD_SIZE * NUM_WORDS(size));
    v->size = size;
    return v;
}

void free_visited_table(visited_t *v) {
    FREE(v->bittbl, WORD_SIZE * NUM_WORDS(v->size));
    v->bittbl = NULL;
    v->size = 0;
    FREE(v, sizeof(visited_t));
}

/////////////////////////////
// Quick Partial Sort
/////////////////////////////

// 配列 arr[i..j] を quicksort 風にソート
// 区間内に SOM ユニットが 1 個以下になったら打ち切る
void quick_partial_sort(graycode_with_id_t arr[], int i, int j) {
    if (i >= j) return;

    int left = i, right = j;
    graycode_with_id_t pivot = arr[(i+j)/2];

    while (left <= right) {
        while (arr[left].code < pivot.code) left++;
        while (arr[right].code > pivot.code) right--;
        if (left <= right) {
            graycode_with_id_t tmp = arr[left];
            arr[left] = arr[right];
            arr[right] = tmp;
            left++; right--;
        }
    }

    // SOMユニットが1個以下かチェック
    int count_units = 0;
    for (int k = i; k <= j; k++) {
        if (arr[k].is_unit) count_units++;
    }
    if (count_units <= 1) return;

    if (i < right) quick_partial_sort(arr, i, right);
    if (left < j) quick_partial_sort(arr, left, j);
}

#ifdef WITH_TIE_CARE

static inline int cmp_id(const void *a, const void *b) {
    graycode_with_id_t *x = (graycode_with_id_t*)a;
    graycode_with_id_t *y = (graycode_with_id_t*)b;
    return (x->id - y->id);
}

// ------------------------------------------------------------
// 64ビット以下の Radix Sort Graycode + tie-break by ID
// ------------------------------------------------------------
void radix_sort_graycode(graycode_with_id_t arr[], int n) {
    #define BITS 8
    #define BUCKET (1 << BITS)
    graycode_with_id_t *tmp = (graycode_with_id_t*)malloc(n * sizeof(graycode_with_id_t));
    if (!tmp) { fprintf(stderr, "malloc failed\n"); return; }

    int total_bits = sizeof(sketch_type) * 8; // 63 ビット想定
    for (int shift = 0; shift < total_bits; shift += BITS) {
        int count[BUCKET] = {0};

        // カウント
        for (int i = 0; i < n; i++) {
            int idx = (arr[i].code >> shift) & (BUCKET - 1);
            count[idx]++;
        }

        // 累積和
        for (int i = 1; i < BUCKET; i++) count[i] += count[i-1];

        // 配列コピー（後ろから安定ソート）
        for (int i = n - 1; i >= 0; i--) {
            int idx = (arr[i].code >> shift) & (BUCKET - 1);
            tmp[--count[idx]] = arr[i];
        }

        // コピー戻し
        memcpy(arr, tmp, n * sizeof(graycode_with_id_t));
    }

    // ------------------------------------------------------------
    // 同値ブロックを ID で安定化
    // ------------------------------------------------------------
    int start = 0;
    while (start < n) {
        int end = start + 1;
        while (end < n && arr[end].code == arr[start].code) end++;
        if (end - start > 1) {
            qsort(arr + start, end - start, sizeof(graycode_with_id_t), cmp_id);
        }
        start = end;
    }

    free(tmp);
}

/*
#ifdef WITH_TIE_CARE
// ------------------------------------------------------------
// 64ビットにパックして Radix Sort（IDでTIEを安定化）
// ------------------------------------------------------------
void radix_sort_graycode(graycode_with_id_t arr[], int n) {
    #define BITS 8
    #define BUCKET (1 << BITS)
    uint64_t *packed = (uint64_t*)malloc(sizeof(uint64_t) * n);
    graycode_with_id_t *tmp = (graycode_with_id_t*)malloc(sizeof(graycode_with_id_t) * n);
    if(!packed || !tmp) { fprintf(stderr,"malloc failed\n"); return; }

    // 63ビット Graycode + 32ビット ID を 64ビットにパック
    // 上位63ビット = code、下位1ビットはIDのLSB（必要なら拡張）
    // ここでは tie-break のために ID は下位 32 ビットに詰める
    for(int i=0;i<n;i++){
        uint64_t code_part = arr[i].code & 0x7FFFFFFFFFFFFFFFULL; // 63ビット
        uint64_t id_part = ((uint64_t)(arr[i].id) & 0xFFFFFFFFULL);
        packed[i] = (code_part << 32) | id_part;
    }

    int total_bits = 64;
    for(int shift = 0; shift < total_bits; shift += BITS){
        int count[BUCKET] = {0};

        // カウント
        for(int i=0;i<n;i++){
            int idx = (packed[i] >> shift) & (BUCKET-1);
            count[idx]++;
        }

        // 累積和
        for(int i=1;i<BUCKET;i++) count[i] += count[i-1];

        // コピー（後ろから安定ソート）
        for(int i=n-1;i>=0;i--){
            int idx = (packed[i] >> shift) & (BUCKET-1);
            tmp[--count[idx]] = arr[i];
        }

        memcpy(arr, tmp, n*sizeof(graycode_with_id_t));
    }

    free(packed);
    free(tmp);
}
*/
#else

/////////////////////////////
// Radix Sort Graycode
/////////////////////////////

void radix_sort_graycode(graycode_with_id_t arr[], int n) {
    #define BITS 8
    #define BUCKET (1 << BITS)
//    const int BITS = 8;                  // バケット幅
//    const int BUCKET = 1 << BITS;        // 256
    int total_bits = sizeof(sketch_type)*8;
    graycode_with_id_t *tmp = (graycode_with_id_t*)malloc(n*sizeof(graycode_with_id_t));
    if (!tmp) { fprintf(stderr,"malloc failed\n"); return; }

    for (int shift = 0; shift < total_bits; shift += BITS) {
        int count[BUCKET] = {0};

        // カウント
        for (int i = 0; i < n; i++) {
            int idx = (arr[i].code >> shift) & (BUCKET-1);
            count[idx]++;
        }

        // 累積和
        for (int i = 1; i < BUCKET; i++) count[i] += count[i-1];

        // 配列コピー（後ろから安定ソート）
        for (int i = n-1; i >=0; i--) {
            int idx = (arr[i].code >> shift) & (BUCKET-1);
            tmp[--count[idx]] = arr[i];
        }

        // コピー戻し
        memcpy(arr, tmp, n*sizeof(graycode_with_id_t));
    }

    free(tmp);
}
#endif

// bmu_idx			元のBMUインデックス配列（長さ num_data）
// num_data			データ数
// num_units		SOMユニット数（例: 257*257）
// bmu_idx_sorted	出力: 昇順に並んだBMUインデックス配列（長さ num_data）
// bkt 				出力: 各ユニットの先頭位置（長さ num_units + 1）
void build_bmu_bkt(const int *bmu_idx, int num_data, int num_units, int *bmu_idx_sorted, int *bkt)
{
    // 1. 各ユニットのデータ数をカウント
    int *count = (int*)calloc(num_units, sizeof(int));
    for (int i = 0; i < num_data; i++) {
        count[bmu_idx[i]]++;
    }

    // 2. バケットの先頭位置を計算
    bkt[0] = 0;
    for (int i = 1; i <= num_units; i++) {
        bkt[i] = bkt[i-1] + count[i-1];
    }

    // 3. バケットごとの次の挿入位置をコピー
    int *pos = (int*)malloc(num_units * sizeof(int));
    memcpy(pos, bkt, num_units * sizeof(int));

    // 4. BMUを昇順にソートして bmu_idx_sorted に配置
    for (int i = 0; i < num_data; i++) {
        int u = bmu_idx[i];
        bmu_idx_sorted[pos[u]++] = i;
    }

    free(count);
    free(pos);
}

// バケット表をファイルに保存
void save_bmu_bkt(const char *filename, int num_data, int num_units, const int *bmu_idx_sorted, const int *bkt) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", filename); exit(1); }

    if (fwrite(&num_data, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(&num_units, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(bmu_idx_sorted, sizeof(int), num_data, fp) != (size_t)num_data)  { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(bkt, sizeof(int), num_units + 1, fp) != (size_t)(num_units + 1))  { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }

    fclose(fp);
}

// 互換性チェック付き読み込み（エラー時は，全体を終了（exit(1)））
void load_bmu_bkt(const char *filename, int expected_num_data, int expected_num_units, int *bmu_idx_sorted, int *bkt) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", filename); exit(1); }

    int file_num_data, file_num_units;

    if (fread(&file_num_data, sizeof(int), 1, fp) != 1) { 
        fclose(fp);
        fprintf(stderr, "fread error (%s)\n", filename);
        exit(1); 
    }
    if (fread(&file_num_units, sizeof(int), 1, fp) != 1) { 
        fclose(fp);
        fprintf(stderr, "fread error (%s)\n", filename);
        exit(1); 
    }

    // 互換性チェック
    if (file_num_data != expected_num_data || file_num_units != expected_num_units) {
        fclose(fp);
        fprintf(stderr, "Error: BMU map incompatible (file: %d units=%d, expected: %d units=%d)\n",
                file_num_data, file_num_units, expected_num_data, expected_num_units);
        exit(1); 
    }

    // メモリ確保は呼び出し元で行うこと
    if (fread(bmu_idx_sorted, sizeof(int), file_num_data, fp) != (size_t)file_num_data) {
        fclose(fp); 
        fprintf(stderr, "cannot fread bmu_idx_sorted (%s)\n", filename);
        exit(1); 
    }

    if (fread(bkt, sizeof(int), file_num_units + 1, fp) != (size_t)(file_num_units + 1)) {
        fclose(fp); 
        fprintf(stderr, "cannot fread bkt (%s)\n", filename);
        exit(1); 
    }

    fclose(fp);
}