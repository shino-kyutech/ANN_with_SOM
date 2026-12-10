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
#include "som.h"
#include <float.h>
#include <assert.h>

// 実行時統計用
#ifdef ENABLE_STATS
extern learning_stats STATS_RECORD = (learning_stats) {
    .grid_stride = GRID_STRIDE,
    #ifdef NUM_K_FOR_BMU
    .num_k = NUM_K_FOR_BMU,
    #endif
    .num_seed_candidates = NUM_SEED_CANDIDATES,
    .refinement_steps = REFINEMENT_STEPS_EFFECTIVE
};

learning_stats STATS_RECORD_NULL, STATS_RECORD_TEMP;


//#define MEASURE_COVERAGE
#ifdef MEASURE_COVERAGE

#ifndef MAX_NUM_SEEDS
#define MAX_NUM_SEEDS 1000
#endif
#ifndef MAX_GS_STAGES
#define MAX_GS_STAGES 10
#endif
int coverage_count[MAX_GS_STAGES][MAX_NUM_SEEDS + 1] = {0};
int final_stage;
#endif

// エポック開始時に呼び出す．
void reset_stats(SOMStage schedule, int grid_x, int grid_y) {
    printf("reset_stats: grid_x = %d, grid_y = %d\n", grid_x, grid_y);

    STATS_RECORD_TEMP = STATS_RECORD;
    STATS_RECORD = STATS_RECORD_NULL;
    STATS_RECORD.schedule = schedule;
    STATS_RECORD.num_units = grid_x * grid_y;
    STATS_RECORD.grid_stride = STATS_RECORD_TEMP.grid_stride;
    STATS_RECORD.num_k = STATS_RECORD_TEMP.num_k;
    STATS_RECORD.num_seed_candidates = STATS_RECORD_TEMP.num_seed_candidates;
    STATS_RECORD.refinement_steps = STATS_RECORD_TEMP.refinement_steps;
    #ifdef MEASURE_COVERAGE
    for(int s = 0; s < MAX_GS_STAGES; s++) {
        for(int n = 0; n < MAX_NUM_SEEDS + 1; n++) coverage_count[s][n] = 0;
    }
    final_stage = 0;
    #endif
/*
    STATS_RECORD.num_updated_units = 0;
    STATS_RECORD.num_updated_sketches = 0;
    STATS_RECORD.sum_qe = 0;
    STATS_RECORD.sum2_qe = 0;
    STATS_RECORD.num_live_units = 0;
    STATS_RECORD.enable_distance_computation_count = 0;
    STATS_RECORD.distance_computation_count = 0;
    STATS_RECORD.priority_computation_count = 0;
    STATS_RECORD.sketch_computation_count = 0;
    STATS_RECORD.true_bmu_correctly_selected = 0;
    STATS_RECORD.true_bmu_correctly_selected_by_sketch = 0;
    STATS_RECORD.true_bmu_selected_within_refinement_steps_by_sketch = 0;
    STATS_RECORD.cost_bmu = 0;
    STATS_RECORD.cost_update = 0;
    STATS_RECORD.cost_filtering = 0;
    STATS_RECORD.cost_priority = 0;
    STATS_RECORD.cost_seed_selection = 0;
    STATS_RECORD.cost_slide_refinement = 0;
    STATS_RECORD.cost_top_k_selection = 0;
    STATS_RECORD.cost_set_query = 0;
    STATS_RECORD.cost_dist_1st_stage = 0;
    STATS_RECORD.cost_1st = 0;
    STATS_RECORD.cost_ms_refinement = 0;
    STATS_RECORD.num_visited_units_at_slide_refinement = 0;
    #ifdef MEASURE_TE
    STATS_RECORD.te_errors = 0;
    STATS_RECORD.te_total = 0;  
    STATS_RECORD.te_dist_sum = 0; 
    STATS_RECORD.te_dist_max = 0; 
    for(int i = 0; i <= MAX_TE_DIST; i++) 
       STATS_RECORD.te_dist_hist[i] = 0;
    STATS_RECORD.te_dist_overflow = 0;
    #endif
    STATS_RECORD.num_visited_8 = 0;
    STATS_RECORD.num_improved_8 = 0;
    STATS_RECORD.num_tie_updated_8 = 0;
*/
}

#ifndef INITIAL_SEED_MULTIPLIER
#define INITIAL_SEED_MULTIPLIER 1
#endif

double initial_seed_multiplier = INITIAL_SEED_MULTIPLIER;

void print_stats(void) {
    int epochs = STATS_RECORD.schedule.epochs;
    int num_inputs = STATS_RECORD.schedule.num_inputs;
    int bmu_count = epochs * num_inputs;
    int num_updated_units = STATS_RECORD.num_updated_units;
    long long num_updated_sketches = STATS_RECORD.num_updated_sketches;
    long long sketch_computation_count = STATS_RECORD.sketch_computation_count;
    printf("number of updates units = %d (%.2lf / bmu), ", num_updated_units, (double)num_updated_units / bmu_count);
    printf("number of sketch computation = %lld (%.2lf / bmu), ", sketch_computation_count, (double)sketch_computation_count / bmu_count);
    printf("number of updated sketches = %lld (%.2lf / bmu)\n", num_updated_sketches, (double)num_updated_sketches / bmu_count);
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
    int grid_stride = STATS_RECORD.grid_stride;
    int num_k = STATS_RECORD.num_k;
    int num_seed_candidates = STATS_RECORD.num_seed_candidates;
    int refinement_steps = STATS_RECORD.refinement_steps;
    printf("number of selected true BMU's = %d (%.2lf%%), improved by refinement = %d (%.2lf%%), selected within refinement steps = %d, (%.2lf%%)",
        true_bmu_correctly_selected, 100.0 * true_bmu_correctly_selected / bmu_count, 
        improved, 100.0 * improved / bmu_count, true_bmu_selected_within_refinement_steps_by_sketch, 100.0 * true_bmu_selected_within_refinement_steps_by_sketch / bmu_count);
    printf("Seeds = %d, Stride = %d, Steps = %d\n", num_seed_candidates, grid_stride, refinement_steps);
    #endif
    printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, num_dead_units, 100.0 * num_dead_units / num_units);
    printf("Cost = %.4lf (bmu_selection %.4lf (%.4lf (ms/bmu)) + update %.4lf (%.4lf (ms/bmu))\n", 
        STATS_RECORD.cost_bmu + STATS_RECORD.cost_update, 
        STATS_RECORD.cost_bmu, 1000.0 * STATS_RECORD.cost_bmu / bmu_count,
        STATS_RECORD.cost_update, 1000.0 * STATS_RECORD.cost_update / bmu_count);
    printf("bmu selection cost = %.4lf (ms/bmu)) (filtering (%.4lf (ms/bmu)) + seed selection (%.4lf (ms/bmu)) + slide refinement (%.4lf (ms/bmu)))\n",
        1000.0 * STATS_RECORD.cost_bmu / bmu_count, 
        1000.0 * STATS_RECORD.cost_filtering / bmu_count, 
        1000.0 * STATS_RECORD.cost_seed_selection / bmu_count, 
        1000.0 * STATS_RECORD.cost_slide_refinement / bmu_count); 
    printf("numbef of visited units at slide refinement = %lld (%.2lf (units/bmu)) (grid_stride = %d, refinement steps = %d, num_seeds = %d)\n",
        STATS_RECORD.num_visited_units_at_slide_refinement, (double)STATS_RECORD.num_visited_units_at_slide_refinement / bmu_count,
        grid_stride, refinement_steps, num_seed_candidates);
    printf("cost for 1st stage  = %.4lf (ms/bmu)\n", 1000.0 * STATS_RECORD.cost_1st / bmu_count); 
    printf("cost for priority = %.4lf (ms/bmu)\n", 1000.0 * STATS_RECORD.cost_priority / bmu_count); 
    printf("cost for set_query = %.4lf (ms/bmu)\n", 1000.0 * STATS_RECORD.cost_set_query / bmu_count);
    printf("cost for top-k selection = %.4lf (ms/bmu)\n", 1000.0 * STATS_RECORD.cost_top_k_selection / bmu_count);
    printf("cost for distance 1st stage = %.4lf (ms/bmu)\n", 1000.0 * STATS_RECORD.cost_dist_1st_stage / bmu_count);
    printf("num_visited_8 = %lld, num_improved_8 = %lld\n", STATS_RECORD.num_visited_8, STATS_RECORD.num_improved_8);

    #ifdef MEASURE_TE
    printf("TE = %d (%.2lf%%)", STATS_RECORD.te_errors, 100.0 * STATS_RECORD.te_errors / bmu_count);
    printf(", TE rate = %.6f", (double)STATS_RECORD.te_errors / STATS_RECORD.te_total);
    printf(", Mean grid dist = %.6f", (double)STATS_RECORD.te_dist_sum / STATS_RECORD.te_total);
    printf(", Max grid dist  = %lld", STATS_RECORD.te_dist_max);
    printf(", Overflow count = %lld\n", STATS_RECORD.te_dist_overflow);
    // 出力したいもの
    // BMU選択法，STRIDE，NUM_K，SEEDS，STEPS，BMU正答率，BMU選択コスト，フィルタリング，SEED選択，SLIDE-REFINEMENT，距離計算回数
    // %s        %d,     %d,    %d,    %d,    %.2lf,    %.2lf,        %.2lf,        %.2lf,    %.2lf,           %d
    // "%s, %d, %d, %d, %d, %.2lf, %.2lf, %.2lf, %.2lf, %.2lf, %d
    #ifdef PIVOT_FILE
    char *method = "ANN-BMU";
    if(num_k == 0) method = "GS+SR";
//    int num_k = NUM_K_FOR_BMU;
    #else
    char *method = "GS+SR";
//    int num_k = 0;
    #endif
    #ifdef NUM_THREADS
    int nt = NUM_THREADS;
    #else
    int nt = 1;
    #endif
    #if SOM_DATA_TYPE == DATA_DOUBLE
    char *dt = "double";
    #elif SOM_DATA_TYPE == DATA_FLOAT
    char *dt = "float";
    #else
    char *dt = "char";
    #endif
    double sm = initial_seed_multiplier;
    printf("# %s, %6s, %d, %d, %d, %d, %d, %.4lf, %d, %.4lf, %.4lf, %.4lf, %.4lf, %.4lf, %.4lf, %.4lf, %.4lf, %.4lf, %d", 
        method, dt, (int)sqrt(num_units), nt, 
        grid_stride, num_k, num_seed_candidates, sm, refinement_steps,
        100.0 * true_bmu_correctly_selected / bmu_count, 
        1000.0 * STATS_RECORD.cost_bmu / bmu_count, 
        1000.0 * STATS_RECORD.cost_filtering / bmu_count, 
        1000.0 * STATS_RECORD.cost_seed_selection / bmu_count, 
        1000.0 * STATS_RECORD.cost_1st / bmu_count, 
        1000.0 * STATS_RECORD.cost_gs_subsampling / bmu_count, 
        1000.0 * STATS_RECORD.cost_top_k_selection / bmu_count, 
        1000.0 * STATS_RECORD.cost_ms_refinement / bmu_count, 
        1000.0 * STATS_RECORD.cost_slide_refinement / bmu_count,
        (int)(distance_computation_count / bmu_count)
    );
    #ifndef INDIVISUAL_COST
    printf("\n");
    #else
    printf(", %.4lf, %.4lf, %.4lf, %.4lf\n", 
        1000.0 * STATS_RECORD.trial_cost_1st[0], 
        1000.0 * STATS_RECORD.trial_cost_dist_1st_stage[0],
        1000.0 * STATS_RECORD.trial_cost_top_k_selection[0],
        1000.0 * STATS_RECORD.trial_cost_ms_refinement[0]
    );
    #endif
    printf("Cost: bmu %.4lf, 1st %.4lf, gs_subsampling %.4lf, dist_1st %.4lf, priority %.4lf, top-k %.4lf\n",
        1000.0 * STATS_RECORD.cost_bmu / bmu_count, 
        1000.0 * STATS_RECORD.cost_1st / bmu_count, 
        1000.0 * STATS_RECORD.cost_gs_subsampling / bmu_count, 
        1000.0 * STATS_RECORD.cost_dist_1st_stage / bmu_count,
        1000.0 * STATS_RECORD.cost_priority / bmu_count,
        1000.0 * STATS_RECORD.cost_top_k_selection / bmu_count
    );
    #ifdef MEASURE_COVERAGE
    int covered[MAX_GS_STAGES];
    for(int s = 0; s <= final_stage; s++) {
        covered[s] = 0;
    }

    int max_n = 0;

    for(int n = 1; n <= MAX_NUM_SEEDS; n++) {
        int all_done = 1;

        for(int s = 0; s <= final_stage; s++) {
            if(covered[s] < bmu_count) {
                covered[s] += coverage_count[s][n];
                max_n = n;

                if(covered[s] < bmu_count) {
                    all_done = 0;
                }
            }
        }

        if(all_done) break;
    }

    for(int s = 0; s <= final_stage; s++) {
        covered[s] = 0;
    }

    for(int n = 1; n <= max_n; n++) {
        printf("coverd[%3d] = ", n);

        for(int s = 0; s <= final_stage; s++) {
            if(covered[s] < bmu_count) {
                covered[s] += coverage_count[s][n];
            }

            printf("%5d, %5d (%6.2lf%%)",
                coverage_count[s][n],
                covered[s],
                100.0 * covered[s] / bmu_count);
        }
        printf("\n");
    }
    #endif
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
//#ifdef ENABLE_STATS
//if(STATS_RECORD.enable_distance_computation_count) STATS_RECORD.distance_computation_count++;
//#endif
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
//#ifdef ENABLE_STATS
//if(STATS_RECORD.enable_distance_computation_count) STATS_RECORD.distance_computation_count++;
//#endif
    return dist;
}

// 全ユニットの重みベクトル（double）から input（uint8）との距離が最小ももの BMU を求めて，その座標を返す． 
// Naive版：BMU正答率を調べるときに用いるためのもので，この下にある間引き無しのものと同一．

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

// TE計測のための第2BMUの求め方（各スレッドで求めた第1BMUと第2BMUを統合する処理）にバグがありそう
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

    #ifdef MEASURE_TE
    STATS_RECORD.te_total++;
    STATS_RECORD.te_dist_sum += grid_dist;
    if(grid_dist > STATS_RECORD.te_dist_max) STATS_RECORD.te_dist_max = grid_dist;
    if(grid_dist <= MAX_TE_DIST) STATS_RECORD.te_dist_hist[grid_dist]++;
    else STATS_RECORD.te_dist_overflow++;
    if(grid_dist != 1) STATS_RECORD.te_errors++;
    #endif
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

// With and without using SKETCH FILTERING && without GRID_STRIDE (間引き事前審査なしとありの統合)
bmu_result_t select_bmu(const som_t *som, ftr_element_type *input, int grid_stride, int num_seed_candidates, int refinement_steps) {

    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #endif

    const int H = som->grid_y;
    const int W = som->grid_x;
    if(grid_stride == 1) {
        // Without using SKETCH FILTERING && without GRID_STRIDE (間引き事前審査なし) (BF-BMUと基本的に同じ)
        static int first = 1;
        if(first) {
            printf("select_bmu without using STRIDE\n"); first = 0;
        }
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
        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_bmu += e_time(&tp1, &tp2);
        #endif

        return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
    }
    answer_type candidates[num_seed_candidates];
    for(int i = 0; i < num_seed_candidates; i++) {
        candidates[i].dist = UINT_MAX;
        candidates[i].data_num = -1;
    }
    if(grid_stride == -1) {
#define MULTI_THREAD_MULTI_STAGE_GS
        #ifdef MULTI_THREAD_MULTI_STAGE_GS
        // Without using SKETCH FILTERING && with multi-stage GRID_STRIDE
        static int first = 1;
        if(first) {
            printf("select_bmu with multi-stage STRIDE, NUM-SEED-CANDIDATES = %d\n",
                   num_seed_candidates);
            first = 0;
        }

        answer_type seeds[num_seed_candidates];

        // Determine initial grid stride
        int min_count = INITIAL_SEED_MULTIPLIER * num_seed_candidates;
        int gs = 1;
        while(1) {
            int next_gs = gs * 2;
            int count = ((H + next_gs - 1) / next_gs)
                      * ((W + next_gs - 1) / next_gs);
            if(count < min_count) break;
            gs = next_gs;
        }

        // First stage: coarse search
        int nx = (W + gs - 1) / gs;
        int ny = (H + gs - 1) / gs;
        int first_count = nx * ny;

        answer_type first_items[first_count];

        // Parallel distance calculation
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int n = 0; n < first_count; n++) {
            int y = (n / nx) * gs;
            int x = (n % nx) * gs;
            int idx = IDX_OF_Y_X(W, y, x);
            first_items[n].data_num = idx;
            first_items[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
        }

        // Sequential top-k selection
        for(int n = 0; n < first_count; n++) {
            int idx = first_items[n].data_num;
            distance_t d = first_items[n].dist;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num)) {
                    for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }

        // Multi-stage refinement
        static const int offset_y[8] = {-1, -1, -1,  0,  0,  1,  1,  1};
        static const int offset_x[8] = {-1,  0,  1, -1,  1, -1,  0,  1};

        while(gs > 2 * refinement_steps) {
            // Save current SEEDs
            for(int k = 0; k < num_seed_candidates; k++) {
                seeds[k] = candidates[k];
            }
            gs /= 2;
            // 8 neighbors for each SEED
            int num_items = 8 * num_seed_candidates;
            answer_type stage_items[num_items];

            // Parallel distance calculation (without eliminating duplicate units)
            #if defined(_OPENMP) && NUM_THREADS > 1
            #pragma omp parallel for schedule(static)
            #endif
            for(int n = 0; n < num_items; n++) {
                int k = n / 8;
                int q = n % 8;
                int sy = IDX_TO_Y(W, seeds[k].data_num);
                int sx = IDX_TO_X(W, seeds[k].data_num);
                int y = (sy + offset_y[q] * gs + H) % H;
                int x = (sx + offset_x[q] * gs + W) % W;
                int idx = IDX_OF_Y_X(W, y, x);
                stage_items[n].data_num = idx;
                stage_items[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
            }

            // Sequential top-k selection with eliminating duplicate units
            for(int n = 0; n < num_items; n++) {
                int idx = stage_items[n].data_num;
                distance_t d = stage_items[n].dist;
                // Avoid duplicate unit IDs in the SEED list
                int duplicate = 0;
                for(int k = 0; k < num_seed_candidates; k++) {
                    if(candidates[k].data_num == idx) {
                        duplicate = 1;
                        break;
                    }
                }
                if(duplicate) continue;
                for(int k = 0; k < num_seed_candidates; k++) {
                    if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num)) {
                        for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                            candidates[shift] = candidates[shift - 1];
                        }
                        candidates[k].dist = d;
                        candidates[k].data_num = idx;
                        break;
                    }
                }
            }
        }
        #else
        // Without using SKETCH FILTERING && with multi-stage GRID_STRIDE (多段間引き事前審査)
        static int first = 1;
        if(first) {
            printf("select_bmu with multi-stage STRIDE, NUM-SEED-CANDIDATES = %d\n", num_seed_candidates); first = 0;
        }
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
        answer_type seeds[num_seed_candidates];

        int gs = 1;
        while(1) {
            int next_gs = gs * 2;
            int count = ((H + next_gs - 1) / next_gs)
                    * ((W + next_gs - 1) / next_gs);
            if(count < num_seed_candidates) break;
            gs = next_gs;
        }
        // シングルスレッド版
        // まず，全体のユニットからgs飛びのものに限定してSEEDを選ぶ．
        for(int y = 0; y < H; y += gs) {
            for(int x = 0; x < W; x += gs) {
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                for(int k = 0; k < num_seed_candidates; k++) {
                    int idx = IDX_OF_Y_X(W,y,x);
                    if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num) ) {
                        for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                            candidates[shift] = candidates[shift - 1];
                        }
                        candidates[k].dist = d;
                        candidates[k].data_num = idx;
                        break;
                    }
                }
            }
        }
        // 訪問済みのユニットを記録
        CLEAR_VISITED(vtbl);
        for(int c = 0; c < num_seed_candidates; c++) {
            if(candidates[c].data_num != -1) { SET_VISITED(vtbl, candidates[c].data_num); }
        }

        // gs を半分半分にして，その範囲で局所探索してSEEDを精査する．
        // gs <= 2 * refinement_steps になると，最終のselect_bmu_by_slide_refinementで各SEEDの縦横前後refinement_stepsを調べるので，そうでない間だけくり返す．
        while(gs > 2 * refinement_steps) {
            // 選んだSEEDを確定する．
            for(int k = 0; k < num_seed_candidates; k++) seeds[k] = candidates[k];
            gs /= 2;
            // 各SEEDの周囲（縦横前後gs）を調べる．
            for(int k = 0; k < num_seed_candidates; k++) {
                int sy = IDX_TO_Y(W, seeds[k].data_num);
                int sx = IDX_TO_X(W, seeds[k].data_num);
                for(int j = -1; j <= 1; j++) {
                    for(int i = -1; i <= 1; i++) {
                        if(j == 0 && i == 0) continue; // 元のSEEDは調査済み
                        int y = (sy + j * gs + H) % H; // トーラス対応
                        int x = (sx + i * gs + W) % W; // トーラス対応 
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                        for(int k = 0; k < num_seed_candidates; k++) {
                            int idx = IDX_OF_Y_X(W,y,x);
                            if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num) ) {
                                for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                                    candidates[shift] = candidates[shift - 1];
                                }
                                candidates[k].dist = d;
                                candidates[k].data_num = idx;
                                break;
                            }
                        }
                    }
                }
            }

        }
        #endif
    } else if(grid_stride < -1) {
        #define NUM_RANDOM_SEEDS 10000
        // 乱択SEED選択法（すべてのユニットからSEEDを乱択する）
        static int *rd = NULL;
        if(!rd) {
            rd = malloc(sizeof(int) * H * W);
            for(int i = 0; i < H * W; i++) rd[i] = i;
        }
        shuffle(rd, H * W, NUM_RANDOM_SEEDS);
        // 選んだ SEED と入力の距離を求めて candidates に入れておく．
        for(int i = 0; i < NUM_RANDOM_SEEDS; i++) {
            int x = IDX_TO_X(W, rd[i]);
            int y = IDX_TO_Y(W, rd[i]);
            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
            for(int k = 0; k < num_seed_candidates; k++) {
                int idx = IDX_OF_Y_X(W,y,x);
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num) ) {
                    for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }
    } else {
        // Without using SKETCH FILTERING && GRID_STRIDE（間引き事前審査後，近傍補正）
        // grid_stride = 間引く間隔，num_seed_candidates = 事前審査を通過させる候補数（近傍補正対象）
        // REFINE_STEPS = 近傍補正のステップ数
        static int first = 1;
        if(first) {
            printf("select_bmu with STRIDE = %d, NUM-SEED-CANDIDATES = %d\n", grid_stride, num_seed_candidates); first = 0;
        }

        // 粗探索（grid_stride 毎のユニットだけに間引いて，num_seed_canidates 個を SEED 候補として選択する）
        #ifdef ENABLE_STATS
        struct timespec tp1, tp2;
        clock_gettime(CLOCK_METHOD, &tp1);
        #endif
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel
        {
            answer_type local_candidates[num_seed_candidates];
            for(int i = 0; i < num_seed_candidates; i++) {
                local_candidates[i].dist = UINT_MAX;
                local_candidates[i].data_num = -1;
            }

            #pragma omp for nowait
            for(int y = 0; y < H; y += grid_stride) {
                for(int x = 0; x < W; x += grid_stride) {
                    distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                    // top num_seed_candidates 更新
                    for(int k = 0; k < num_seed_candidates; k++) {
                        int idx = IDX_OF_Y_X(W,y,x);
                        if(d < local_candidates[k].dist || (d == local_candidates[k].dist && idx < local_candidates[k].data_num)) {
                            for(int shift = num_seed_candidates - 1; shift > k; shift--) {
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
                for(int k = 0; k < num_seed_candidates; k++) {
                    dist_type d = local_candidates[k].dist;
                    if(d >= UINT_MAX) continue;
                    for(int m = 0; m < num_seed_candidates; m++) {
                        if(d < candidates[m].dist || (d == candidates[m].dist && local_candidates[k].data_num < candidates[m].data_num)) {
                            for(int shift = num_seed_candidates - 1; shift > m; shift--) {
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
        for(int y = 0; y < H; y += grid_stride) {
            for(int x = 0; x < W; x += grid_stride) {
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                for(int k = 0; k < num_seed_candidates; k++) {
                    int idx = IDX_OF_Y_X(W,y,x);
                    if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num) ) {
                        for(int shift = num_seed_candidates - 1; shift > k; shift--) {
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
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_seed_selection += e_time(&tp1, &tp2);
        #endif
    }
    // GRID-STRIDE法で求めた事前審査で求めた候補が真のBMUかどうかを調べる．(実装の都合上，スケッチフィルタリングでの候補がBMUを見つけたことにする)
    #ifndef USE_GS_SR
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first2 = 1;
        bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
//            if(first2) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu with GS+SR: GRID_STRIDE = 5, REFINEMENT_STEPS = 3, NUM_SEEDS = 6\n");
//            true_bmu = select_bmu(som, input, 5, 6, 3);
//            #else
        if(first2) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive\n");
        #ifndef INPUT_BMU_FILE
        true_bmu = select_bmu_naive(som, input);
        #else
        true_bmu = pre_true_bmu;
        #endif
//            #endif
        if((IDX_TO_X(W,candidates[0].data_num) == true_bmu.grid.x) && (IDX_TO_Y(W,candidates[0].data_num) == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
        }
    #endif
    #endif

    bmu_result_t second_bmu;
    bmu_result_t refined_bmu = select_bmu_by_slide_refinement(som, input, candidates, num_seed_candidates, refinement_steps, &second_bmu);
    // GRID-STRIDE法で求めたBMUが真のBMUかどうかを調べる．
    #ifndef USE_GS_SR
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        if((refined_bmu.grid.x == true_bmu.grid.x) && (refined_bmu.grid.y == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected++;
        }
        first2 = 0;
    #endif
    #endif
    #ifdef ENABLE_STATS
    STATS_RECORD.sum_qe += sqrt(refined_bmu.qe);
    STATS_RECORD.sum2_qe += refined_bmu.qe;
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_bmu += e_time(&tp1, &tp2);
    update_te_stats(som->grid_y, som->grid_x, &refined_bmu, &second_bmu);
    #endif
    return refined_bmu;
}

#define WITH_COVERAGE_MEASURE

#ifdef WITH_COVERAGE_MEASURE

typedef struct {
    int num_items;
    answer_type *items;
} item_set;

// grid-stride subsampling でユニットIDを選択する．
// num_items（= 選択されるユニット数）は，
// H = W = 4097 では，grid_stride = 64, 128 などになるので，1000 以上にはなる．
// H = W = 513 では，grid_stride = 16, 64 などになるので，64 程度となることもある．
void gs_subsampling(const som_t *som, int grid_stride, item_set *subsample)
{
    const int H = som->grid_y;
    const int W = som->grid_x;
    int nx = (W + grid_stride - 1) / grid_stride;
    int ny = (H + grid_stride - 1) / grid_stride;
    int num_samples = nx * ny;
    if(subsample->items == NULL || subsample->num_items != num_samples) {
        if(subsample->items != NULL) FREE(subsample->items, sizeof(answer_type) * subsample->num_items);
        subsample->num_items = num_samples;
        subsample->items = MALLOC(sizeof(answer_type) * num_samples);
    }
    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for schedule(static)
    #endif
    for(int n = 0; n < num_samples; n++) {
        int y = (n / nx) * grid_stride;
        int x = (n % nx) * grid_stride;
        int idx = IDX_OF_Y_X(W, y, x);
        subsample->items[n].data_num = idx;
    }
}

void compute_distance_of_subsample(const som_t *som, ftr_element_type *input, item_set *subsample) {
    const int W = som->grid_x;

    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for schedule(static)
    #endif
    for(int n = 0; n < subsample->num_items; n++) {
        int idx = subsample->items[n].data_num;
        int y = IDX_TO_Y(W, idx);
        int x = IDX_TO_X(W, idx);
        subsample->items[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
    }
}

void compute_priority_of_subsample(const som_t *som, struct_query_sketch *qs, item_set *subsample) {
    const int W = som->grid_x;

    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for schedule(static)
    #endif
    for(int n = 0; n < subsample->num_items; n++) {
        int idx = subsample->items[n].data_num;
        int y = IDX_TO_Y(W, idx);
        int x = IDX_TO_X(W, idx);
        subsample->items[n].dist = priority(SKETCH_OF(som, y,x), qs);
    }
}

inline dist_type grid_dist(const som_t *som, grid_t a, grid_t b)
{
    int dx = abs(a.x - b.x);
    int dy = abs(a.y - b.y);

    dx = (dx < som->grid_x - dx) ? dx : som->grid_x - dx;
    dy = (dy < som->grid_y - dy) ? dy : som->grid_y - dy;

    return (dx < dy) ? dy : dx;
}

// 真のBMUが（ベクトル距離やpriorityで)ソートされたgrid_strideによるsumsampleの内で，カバーされる最小順位を求める．
int check_coverage_of_seeds(const som_t *som, const int grid_stride, const answer_type *items, const int num_items, const bmu_result_t bmu) {
    int W = som->grid_x;
    int n;
    for(n = 0; n < num_items; n++) {
        int idx = items[n].data_num;
        if(grid_dist(som, (grid_t){.x = IDX_TO_X(W, idx), .y = IDX_TO_Y(W, idx)}, bmu.grid) < grid_stride) return n + 1;
    }
    return n + 1;
}

// 多段GS法によるBMU選択．GS-BMU（スケッチフィルタリングを用いない）とSK-BMU（スケッチフィルタリングを用いる）を統合
// スケッチフィルタリングを用いるときは，pivotを設定する．そうでないときは，pivot をNULLとすること．
// GS-BMUとSK-BMUは，初段だけが異なる．2段目以降はスケッチフィルタリングは用いない．
// input, input_num: BMUを求める入力と番号
// grid_stride: 第1段でのgrid_stride
// num_seed_candidates: 各段で求めるSEED数
// refinement_steps: 最終のLS-REFINEMENTでの探索範囲（この探索はこの多段法内ではなく，別関数で実行する）
bmu_result_t select_bmu_by_shrinking_grid_stride(
	const som_t *som, ftr_element_type *input, int input_num, 
	int grid_stride, int num_seed_candidates, int refinement_steps, 
    pivot_type *pivot, int num_k)
{
    #ifdef ENABLE_STATS
    struct timespec tp0;
    clock_gettime(CLOCK_METHOD, &tp0);
    #endif

    const int H = som->grid_y;
    const int W = som->grid_x;
    // Without using SKETCH FILTERING && with multi-stage GRID_STRIDE

    // top-k (k = num_seed_candidates) を選択するときに用いるバッファー．
    // 第1段では，k = num_seed_candidates * initial_seed_multiplier とする．
    // initial_seed_multiplier は，とりあえずの実装なので，外部変数としている．
    int num_seed_candidates_1st = num_seed_candidates * initial_seed_multiplier; 
    int candidate_buffer_size = num_seed_candidates_1st < num_seed_candidates ? num_seed_candidates : num_seed_candidates_1st;
    answer_type candidates[candidate_buffer_size];
    for(int i = 0; i < candidate_buffer_size; i++) {
    	candidates[i] = (answer_type){ .data_num = -1, .dist = UINT_MAX };
    }
    static int first = 1;
    if(first) {
        if(pivot == NULL) {
            printf("(#) select_bmu with multi-stage STRIDE without SKETCH FILTERING, NUM-SEED-CANDIDATES = %d\n", num_seed_candidates);
            num_k = 0;
        } else {
            printf("(#) select_bmu with multi-stage STRIDE with SKETCH FILTERING, NUM_K_FOR_BMU = %d, NUM-SEED-CANDIDATES = %d\n", num_k, num_seed_candidates);
            assert(num_k >= num_seed_candidates);
        }
        printf("num_seed_candidates = %d, num_seed_candidates_1st = %d\n", num_seed_candidates, num_seed_candidates_1st);
        first = 0;
    }

    // Initial grid stride = grid_stride
	int gs = grid_stride;

    // First stage: coarse search
    int nx = (W + gs - 1) / gs;
    int ny = (H + gs - 1) / gs;
    int first_count = nx * ny;
	assert(first_count >= num_seed_candidates);
	assert(first_count >= num_seed_candidates_1st);
    if(pivot != NULL) {
        assert(first_count >= num_k);
        assert(num_k >= num_seed_candidates_1st);
    }

    static item_set *subsample = NULL;
    if(subsample == NULL) {
        subsample = MALLOC(sizeof(item_set));
        subsample->items = NULL;
        subsample->num_items = 0;
    }

    #ifdef ENABLE_STATS
    struct timespec tp[10];
    clock_gettime(CLOCK_METHOD, &tp[0]);
    #endif
    gs_subsampling(som, grid_stride, subsample);
    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp[1]);
    STATS_RECORD.cost_gs_subsampling += e_time(&tp[0], &tp[1]);
    #endif

    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first2 = 1;
        bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
        if(first2) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive\n");
        #ifndef INPUT_BMU_FILE
        true_bmu = select_bmu_naive(som, input);
        #else
        true_bmu = pre_true_bmu;
        #endif
    #endif

    #ifdef ENABLE_STATS
    double cost_1st;
    #endif

    if(pivot == NULL) {
        // without filtering by sketches

        compute_distance_of_subsample(som, input, subsample);
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[2]);
        STATS_RECORD.cost_dist_1st_stage += e_time(&tp[1], &tp[2]);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_dist_1st_stage[input_num] = e_time(&tp[1], &tp[2]);
        #endif
        #endif

        // 上位の num_seed_candidates_1st のみ確定し，順序は問わないのであれば，quick_select_answer_k などを使う方が速い（かも）
        // とりあえず，SEED数とは関係なく，全体をソートして見る．=> select して，選んだとこだけソートするようにしてみる．
        if(subsample->num_items >= 1000) {
            quick_select_k_answer(subsample->items, 0, subsample->num_items - 1, num_seed_candidates_1st);
            quick_sort_answer(subsample->items, 0, num_seed_candidates_1st - 1);
        } else {
            insertion_sort_answer(subsample->items, subsample->num_items);
        }

        for(int n = 0; n < num_seed_candidates_1st; n++) candidates[n] = subsample->items[n];
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[3]);
        STATS_RECORD.cost_top_k_selection += e_time(&tp[2], &tp[3]);
        STATS_RECORD.cost_1st += e_time(&tp0, &tp[3]);
        cost_1st = e_time(&tp0, &tp[3]);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_top_k_selection[input_num] = e_time(&tp[2], &tp[3]);
        STATS_RECORD.trial_cost_1st[input_num] = e_time(&tp[0], &tp[3]);
        #endif
        #endif
        #ifdef MEASURE_COVERAGE
        int min_rank = check_coverage_of_seeds(som, grid_stride, subsample->items, num_seed_candidates_1st, true_bmu);
        coverage_count[0][min_rank]++;
        #endif
    } else {
        // using filtering by sketches
        // preparation for priority calculation
        struct_query_sketch qs;
        query_type query = (query_type){ .query_num = input_num, .ftr = input };
        set_query_sketch(&qs, &query, pivot);
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[2]);
        STATS_RECORD.cost_set_query += e_time(&tp[1], &tp[2]);
        #endif
        // priority calculation
        compute_priority_of_subsample(som, &qs, subsample);
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[3]);
        STATS_RECORD.cost_priority += e_time(&tp[2], &tp[3]);
        #endif
        // top-num_k selection by priority
        if(subsample->num_items >= 1000) {
            quick_select_k_answer(subsample->items, 0, subsample->num_items - 1, num_k);
            quick_sort_answer(subsample->items, 0, num_k - 1);
        } else {
            insertion_sort_answer(subsample->items, subsample->num_items);
        }
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[4]);
        STATS_RECORD.cost_top_k_selection += e_time(&tp[3], &tp[4]);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_top_k_selection[input_num] = e_time(&tp[3], &tp[4]);
        #endif
        #endif
        #ifdef MEASURE_COVERAGE
        int min_rank = check_coverage_of_seeds(som, grid_stride, subsample->items, num_k, true_bmu);
        coverage_count[0][min_rank]++;
        #endif
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[5]);
        #endif

        // Parallel distance calculation
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int n = 0; n < num_k; n++) {
            // .dist のところを priority から distance に書き換える．
            int idx = subsample->items[n].data_num;
            int y = IDX_TO_Y(W, idx);
            int x = IDX_TO_X(W, idx);
            subsample->items[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
        }
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[6]);
        STATS_RECORD.cost_dist_1st_stage += e_time(&tp[5], &tp[6]);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_dist_1st_stage[input_num] = e_time(&tp[5], &tp[6]);
        #endif
        #endif

        insertion_sort_answer(subsample->items, num_k);
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[7]);
        STATS_RECORD.cost_top_k_selection += e_time(&tp[6], &tp[7]);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_top_k_selection[input_num] = e_time(&tp[6], &tp[7]);
        #endif
        #endif

        #ifdef MEASURE_COVERAGE
        int min_rank2 = check_coverage_of_seeds(som, grid_stride, subsample->items, num_seed_candidates_1st, true_bmu);
        coverage_count[1][min_rank2]++;
        #endif
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp[8]);
        #endif
        for(int n = 0; n < num_seed_candidates_1st; n++) candidates[n] = subsample->items[n];

/*
        // Sequential top-k (k = num_k) from num_seed_candidates seeds
        for(int n = 0; n < num_k; n++) {
            int idx = subsample->items[n].data_num;
            distance_t d = subsample->items[n].dist;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num)) {
                    for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }
        int min_rank2 = check_coverage_of_seeds(som, grid_stride, subsample->items, num_seed_candidates, true_bmu);
        coverage_count[1][min_rank2]++;
*/
        #ifdef ENABLE_STATS
        cost_1st = e_time(&tp0, &tp[8]) - e_time(&tp[4], &tp[5]), e_time(&tp[7], &tp[8]);
        STATS_RECORD.cost_1st += cost_1st;
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_1st[input_num] = cost_1st;
        #endif
        #endif
    }

    // Multi-stage refinement
    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #endif
    answer_type seeds[candidate_buffer_size]; // 前の段で選択されたseedを退避するために，一旦これにコピーするための配列．
    // 8近傍方向を表すオフセット．これにより，2重ループを1重のループで8近傍を調べることができる．
    static const int offset_y[8] = {-1, -1, -1,  0,  0,  1,  1,  1};
    static const int offset_x[8] = {-1,  0,  1, -1,  1, -1,  0,  1};

    int stage = 0;
    if(pivot != NULL) stage++; // sketchを使うときには，すでに2回coverageを調べているので

    while(gs > 2 * refinement_steps) {
        int num_seed_candidates_of_former_stage; // ひとつ前の段階で求めたSEED数
        if((stage == 0 && pivot == NULL) || (stage == 1 && pivot != NULL)) {
            // このループの1回目は，第1段で求めたSEES数
            num_seed_candidates_of_former_stage = num_seed_candidates_1st;
        } else {
            num_seed_candidates_of_former_stage = num_seed_candidates;
        }
        stage++;
        #ifdef MEASURE_COVERAGE
        if(stage > final_stage) final_stage = stage;
        #endif
        // Save current SEEDs
        for(int k = 0; k < num_seed_candidates_of_former_stage; k++) {
            seeds[k] = candidates[k];
        }
        gs /= 2;
        // 8 neighbors for each SEED
        int num_items = 8 * num_seed_candidates_of_former_stage;
        answer_type stage_items[num_items];

        // Parallel distance calculation (without eliminating duplicate units)
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int n = 0; n < num_items; n++) {
            int k = n / 8;
            int q = n % 8;
            int sy = IDX_TO_Y(W, seeds[k].data_num);
            int sx = IDX_TO_X(W, seeds[k].data_num);
            int y = (sy + offset_y[q] * gs + H) % H;
            int x = (sx + offset_x[q] * gs + W) % W;
            int idx = IDX_OF_Y_X(W, y, x);
            stage_items[n].data_num = idx;
            stage_items[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
        }

        // Sequential top-k selection with eliminating duplicate units
        for(int n = 0; n < num_items; n++) {
            int idx = stage_items[n].data_num;
            distance_t d = stage_items[n].dist;
            // Avoid duplicate unit IDs in the SEED list
            int duplicate = 0;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(candidates[k].data_num == idx) {
                    duplicate = 1;
                    break;
                }
            }
            if(duplicate) continue;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num)) {
                    for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }
        #ifdef MEASURE_COVERAGE
            int min_rank = check_coverage_of_seeds(som, gs, candidates, num_seed_candidates, true_bmu);
            coverage_count[stage][min_rank]++;
        #endif

    }

    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_bmu += e_time(&tp1, &tp2) + cost_1st;
    STATS_RECORD.cost_ms_refinement += e_time(&tp1, &tp2);
    #ifdef INDIVISUAL_COST
    STATS_RECORD.trial_cost_ms_refinement[input_num] = e_time(&tp1, &tp2);
    #endif
    #endif

    // GRID-STRIDE法で求めた事前審査で求めた候補が真のBMUかどうかを調べる．(実装の都合上，スケッチフィルタリングでの候補がBMUを見つけたことにする)
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
//        static int first2 = 1;
//        bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
//        if(first2) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive\n");
//        #ifndef INPUT_BMU_FILE
//        true_bmu = select_bmu_naive(som, input);
//        #else
//        true_bmu = pre_true_bmu;
//        #endif
        if((IDX_TO_X(W,candidates[0].data_num) == true_bmu.grid.x) && (IDX_TO_Y(W,candidates[0].data_num) == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
        }
    #endif

	// 最終のLS-REFINEMENTにより，ここまでで求めたSEEDを中心としてグリッド上でのLSによって，より近いユニットを探す，
    bmu_result_t second_bmu;
    bmu_result_t refined_bmu = select_bmu_by_slide_refinement(som, input, candidates, num_seed_candidates, refinement_steps, &second_bmu);

//    if(input_num < 10) {
//        som_data_t *weight = WEIGHT_OF(som,pre_true_bmu.grid.y,pre_true_bmu.grid.x);
//        som_data_t sum = 0;
//        for(int i = 300; i < 500; i++) sum += weight[i];
//        fprintf(stderr, "i = %d, pre_true_bmu = (%d, %d), sum = %lf, refined_bmu = (%d, %d)\n", input_num, pre_true_bmu.grid.x, pre_true_bmu.grid.y, sum, refined_bmu.grid.x, refined_bmu.grid.y);
//    }

    // GRID-STRIDE法で求めたBMUが真のBMUかどうかを調べる．
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        if((refined_bmu.grid.x == true_bmu.grid.x) && (refined_bmu.grid.y == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected++;
        }
        first2 = 0;
    #endif

    #ifdef ENABLE_STATS
    STATS_RECORD.sum_qe += sqrt(refined_bmu.qe);
    STATS_RECORD.sum2_qe += refined_bmu.qe;
    update_te_stats(som->grid_y, som->grid_x, &refined_bmu, &second_bmu);
    #endif
    return refined_bmu;
}

#else
// 多段GS法によるBMU選択．GS-BMU（スケッチフィルタリングを用いない）とSK-BMU（スケッチフィルタリングを用いる）を統合
// スケッチフィルタリングを用いるときは，pivotを設定する．そうでないときは，pivot をNULLとすること．
// GS-BMUとSK-BMUは，初段だけが異なる．2段目以降はスケッチフィルタリングは用いない．
// input, input_num: BMUを求める入力と番号
// grid_stride: 第1段でのgrid_stride
// num_seed_candidates: 各段で求めるSEED数
// refinement_steps: 最終のLS-REFINEMENTでの探索範囲（この探索はこの多段法内ではなく，別関数で実行する）
bmu_result_t select_bmu_by_shrinking_grid_stride(
	const som_t *som, ftr_element_type *input, int input_num, 
	int grid_stride, int num_seed_candidates, int refinement_steps, 
    pivot_type *pivot, int num_k)
{
    const int H = som->grid_y;
    const int W = som->grid_x;
    // Without using SKETCH FILTERING && with multi-stage GRID_STRIDE
    static int first = 1;
    if(first) {
        if(pivot == NULL) {
            printf("select_bmu with multi-stage STRIDE without SKETCH FILTERING, NUM-SEED-CANDIDATES = %d\n", num_seed_candidates);
            num_k = 0;
        } else {
            printf("select_bmu with multi-stage STRIDE with SKETCH FILTERING, NUM_K_FOR_BMU = %d, NUM-SEED-CANDIDATES = %d\n", num_k, num_seed_candidates);
            assert(num_k >= num_seed_candidates);
        }
        first = 0;
    }

    // top-k (k = num_seed_candidates) を選択するときに用いるバッファー．
    // 第1段では，k = num_seed_candidates * initial_seed_multiplier とする．
    // initial_seed_multiplier は，とりあえずの実装なので，外部変数としている．
    int num_seed_candidates_1st = num_seed_candidates * initial_seed_multiplier; 
    int candidate_buffer_size = num_seed_candidates_1st < num_seed_candidates_1st ? num_seed_candidates : num_seed_candidates_1st;
    answer_type candidates[candidate_buffer_size];
    for(int i = 0; i < candidate_buffer_size; i++) {
    	candidates[i] = (answer_type){ .data_num = -1, .dist = UINT_MAX };
    }
    // スケッチを用いるときに初段でpriorityを用いて top-k (k = num_k) を選択するときに用いるバッファー
    answer_type candidates_by_priority[num_k];
    for(int i = 0; i < num_k; i++) {
    	candidates_by_priority[i] = (answer_type){ .data_num = -1, .dist = UINT_MAX };
    }

    // Initial grid stride = grid_stride
	int gs = grid_stride;

    // First stage: coarse search
    int nx = (W + gs - 1) / gs;
    int ny = (H + gs - 1) / gs;
    int first_count = nx * ny;
	assert(first_count >= num_seed_candidates);
	assert(first_count >= num_seed_candidates_1st);
    assert(first_count >= num_k);

    answer_type first_items[first_count];

    if(pivot == NULL) {
        #ifdef ENABLE_STATS
        struct timespec tp1, tp2, tp3;
        clock_gettime(CLOCK_METHOD, &tp1);
        #endif
        // Parallel distance calculation
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int n = 0; n < first_count; n++) {
            int y = (n / nx) * gs;
            int x = (n % nx) * gs;
            int idx = IDX_OF_Y_X(W, y, x);
            first_items[n].data_num = idx;
            first_items[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
        }
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_dist_1st_stage += e_time(&tp1, &tp2);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_dist_1st_stage[input_num] = e_time(&tp1, &tp2);
        #endif
        #endif

        // Sequential top-k selection
        for(int n = 0; n < first_count; n++) {
            int idx = first_items[n].data_num;
            distance_t d = first_items[n].dist;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num)) {
                    for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp3);
        STATS_RECORD.cost_top_k_selection += e_time(&tp2, &tp3);
        STATS_RECORD.cost_1st += e_time(&tp1, &tp3);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_dist_1st_stage[input_num] = e_time(&tp1, &tp2);
        STATS_RECORD.trial_cost_top_k_selection[input_num] = e_time(&tp2, &tp3);
        STATS_RECORD.trial_cost_1st[input_num] = e_time(&tp1, &tp3);
        #endif
        #endif
    } else {
        #ifdef ENABLE_STATS
        struct timespec tp1, tp2, tp3, tp4, tp5, tp6;
        clock_gettime(CLOCK_METHOD, &tp1);
        #endif
        // preparation for priority calculation
        struct_query_sketch qs;
        query_type query = (query_type){ .query_num = input_num, .ftr = input };
        set_query_sketch(&qs, &query, pivot);
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_set_query += e_time(&tp1, &tp2);
        #endif

        // Parallel priority calculation
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int n = 0; n < first_count; n++) {
            int y = (n / nx) * gs;
            int x = (n % nx) * gs;
            int idx = IDX_OF_Y_X(W, y, x);
            first_items[n].data_num = idx;
            first_items[n].dist = priority(SKETCH_OF(som, y,x), &qs);
        }
        #ifdef ENABLE_STATS
        STATS_RECORD.priority_computation_count += first_count;
        clock_gettime(CLOCK_METHOD, &tp3);
        STATS_RECORD.cost_priority += e_time(&tp2, &tp3);
        #endif

        if(first_count < 1000) {
            // Sequential top-k (k = num_k) selection
            for(int n = 0; n < first_count; n++) {
                int idx = first_items[n].data_num;
                distance_t d = first_items[n].dist;
                for(int k = 0; k < num_k; k++) {
                    if(d < candidates_by_priority[k].dist || (d == candidates_by_priority[k].dist && idx < candidates_by_priority[k].data_num)) {
                        for(int shift = num_k - 1; shift > k; shift--) {
                            candidates_by_priority[shift] = candidates_by_priority[shift - 1];
                        }
                        candidates_by_priority[k].dist = d;
                        candidates_by_priority[k].data_num = idx;
                        break;
                    }
                }
            }
        } else {
            quick_select_k_answer(first_items, 0, first_count - 1, num_k);
            for(int j = 0; j < num_k; j++) {
                candidates_by_priority[j] = first_items[j];
            }
        }
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp4);
        STATS_RECORD.cost_top_k_selection += e_time(&tp3, &tp4);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_top_k_selection[input_num] = e_time(&tp3, &tp4);
        #endif
        #endif

        // Parallel distance calculation
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int n = 0; n < num_k; n++) {
            // .dist のところを priority から distance に書き換える．
            int idx = candidates_by_priority[n].data_num;
            int y = IDX_TO_Y(W, idx);
            int x = IDX_TO_X(W, idx);
            candidates_by_priority[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
        }
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp5);
        STATS_RECORD.cost_dist_1st_stage += e_time(&tp4, &tp5);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_dist_1st_stage[input_num] = e_time(&tp1, &tp2);
        #endif
        #endif

        // Sequential top-k (k = num_seed_candidates) selection
        for(int n = 0; n < num_k; n++) {
            int idx = candidates_by_priority[n].data_num;
            distance_t d = candidates_by_priority[n].dist;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num)) {
                    for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp6);
        STATS_RECORD.cost_top_k_selection += e_time(&tp5, &tp6);
        STATS_RECORD.cost_1st += e_time(&tp1, &tp6);
        #ifdef INDIVISUAL_COST
        STATS_RECORD.trial_cost_top_k_selection[input_num] = e_time(&tp5, &tp6);
        STATS_RECORD.trial_cost_1st[input_num] = e_time(&tp1, &tp6);
        #endif
        #endif
    }

    // Multi-stage refinement
    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #endif
    answer_type seeds[num_seed_candidates]; // 前の段で選択されたseedを退避するために，一旦これにこぴーするための配列．
    // 8近傍方向を表すオフセット．これにより，2重ループを1重のループで8近傍を調べることができる．
    static const int offset_y[8] = {-1, -1, -1,  0,  0,  1,  1,  1};
    static const int offset_x[8] = {-1,  0,  1, -1,  1, -1,  0,  1};

    while(gs > 2 * refinement_steps) {
        // Save current SEEDs
        for(int k = 0; k < num_seed_candidates; k++) {
            seeds[k] = candidates[k];
        }
        gs /= 2;
        // 8 neighbors for each SEED
        int num_items = 8 * num_seed_candidates;
        answer_type stage_items[num_items];

        // Parallel distance calculation (without eliminating duplicate units)
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int n = 0; n < num_items; n++) {
            int k = n / 8;
            int q = n % 8;
            int sy = IDX_TO_Y(W, seeds[k].data_num);
            int sx = IDX_TO_X(W, seeds[k].data_num);
            int y = (sy + offset_y[q] * gs + H) % H;
            int x = (sx + offset_x[q] * gs + W) % W;
            int idx = IDX_OF_Y_X(W, y, x);
            stage_items[n].data_num = idx;
            stage_items[n].dist = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
        }

        // Sequential top-k selection with eliminating duplicate units
        for(int n = 0; n < num_items; n++) {
            int idx = stage_items[n].data_num;
            distance_t d = stage_items[n].dist;
            // Avoid duplicate unit IDs in the SEED list
            int duplicate = 0;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(candidates[k].data_num == idx) {
                    duplicate = 1;
                    break;
                }
            }
            if(duplicate) continue;
            for(int k = 0; k < num_seed_candidates; k++) {
                if(d < candidates[k].dist || (d == candidates[k].dist && idx < candidates[k].data_num)) {
                    for(int shift = num_seed_candidates - 1; shift > k; shift--) {
                        candidates[shift] = candidates[shift - 1];
                    }
                    candidates[k].dist = d;
                    candidates[k].data_num = idx;
                    break;
                }
            }
        }
    }

    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_ms_refinement += e_time(&tp1, &tp2);
    #ifdef INDIVISUAL_COST
    STATS_RECORD.trial_cost_ms_refinement[input_num] = e_time(&tp1, &tp2);
    #endif
    #endif

    // GRID-STRIDE法で求めた事前審査で求めた候補が真のBMUかどうかを調べる．(実装の都合上，スケッチフィルタリングでの候補がBMUを見つけたことにする)
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        static int first2 = 1;
        bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
        if(first2) fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive\n");
        #ifndef INPUT_BMU_FILE
        true_bmu = select_bmu_naive(som, input);
        #else
        true_bmu = pre_true_bmu;
        #endif
        if((IDX_TO_X(W,candidates[0].data_num) == true_bmu.grid.x) && (IDX_TO_Y(W,candidates[0].data_num) == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected_by_sketch++;
        }
    #endif

	// 最終のLS-REFINEMENTにより，ここまでで求めたSEEDを中心としてグリッド上でのLSによって，より近いユニットを探す，
    bmu_result_t second_bmu;
    bmu_result_t refined_bmu = select_bmu_by_slide_refinement(som, input, candidates, num_seed_candidates, refinement_steps, &second_bmu);

//    if(input_num < 10) {
//        som_data_t *weight = WEIGHT_OF(som,pre_true_bmu.grid.y,pre_true_bmu.grid.x);
//        som_data_t sum = 0;
//        for(int i = 300; i < 500; i++) sum += weight[i];
//        fprintf(stderr, "i = %d, pre_true_bmu = (%d, %d), sum = %lf, refined_bmu = (%d, %d)\n", input_num, pre_true_bmu.grid.x, pre_true_bmu.grid.y, sum, refined_bmu.grid.x, refined_bmu.grid.y);
//    }

    // GRID-STRIDE法で求めたBMUが真のBMUかどうかを調べる．
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        if((refined_bmu.grid.x == true_bmu.grid.x) && (refined_bmu.grid.y == true_bmu.grid.y)) {
            STATS_RECORD.true_bmu_correctly_selected++;
        }
        first2 = 0;
    #endif

    #ifdef ENABLE_STATS
    STATS_RECORD.sum_qe += sqrt(refined_bmu.qe);
    STATS_RECORD.sum2_qe += refined_bmu.qe;
    update_te_stats(som->grid_y, som->grid_x, &refined_bmu, &second_bmu);
    #endif
    return refined_bmu;
}
#endif

#ifndef NUM_K_FOR_BMU
#define NUM_K_FOR_BMU 100
#endif

#define REFINEMENT_IN_PARALLEL
typedef struct {
    int idx;
    double dist;
    int need_calc;
} refinement_item_t;


// 異なるユニットIDを持つ上位2件を管理する
static inline void update_top2(
    int idx, double d,
    int *best_idx, double *best_dist,
    int *second_idx, double *second_dist
)
{
    // 既に登録されているユニットなら無視
    if(idx == *best_idx || idx == *second_idx) return;

    // BMUを更新
    if(*best_idx < 0 ||
       d < *best_dist ||
       (d == *best_dist && idx < *best_idx)) {

        *second_idx = *best_idx;
        *second_dist = *best_dist;

        *best_idx = idx;
        *best_dist = d;
    }
    // second BMUを更新
    else if(*second_idx < 0 ||
            d < *second_dist ||
            (d == *second_dist && idx < *second_idx)) {

        *second_idx = idx;
        *second_dist = d;
    }
}

bmu_result_t select_bmu_by_slide_refinement(
    const som_t *som, const ftr_element_type *input,
    const answer_type candidates[], const int num_seed_candidates,
    int refinement_steps, bmu_result_t *second_bmu
)
{
    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    long long num_visited = 0;
    #endif

    const int H = som->grid_y;
    const int W = som->grid_x;

//    {
//        answer_type ans = candidates[0];
//        int x = IDX_TO_X(W, ans.data_num);
//        int y = IDX_TO_Y(W, ans.data_num);
//        return (bmu_result_t){
//            (grid_t){ .x = x, .y = y },
//            .qe = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM)
//        };
//    }
    const int side = 2 * refinement_steps + 1;

    // 最大登録数（SEED自身＋その近傍＋追加8近傍）
    const int max_items =
        num_seed_candidates * side * side + 8;

    refinement_item_t items[max_items];

    int n_items = 0;

    // --------------------------------------------------
    // 1. SEED候補とその近傍を登録
    // --------------------------------------------------

    for(int c = 0; c < num_seed_candidates; c++) {

        int seed_idx = candidates[c].data_num;
        if(seed_idx < 0) continue;

        int cx = IDX_TO_X(W, seed_idx);
        int cy = IDX_TO_Y(W, seed_idx);

        // SEED自身は距離計算済み
        items[n_items++] = (refinement_item_t){
            .idx = seed_idx,
            .dist = candidates[c].dist,
            .need_calc = 0
        };

        for(int dy = -refinement_steps;
            dy <= refinement_steps; dy++) {

            int y = (cy + dy + H) % H;

            for(int dx = -refinement_steps;
                dx <= refinement_steps; dx++) {

                if(dy == 0 && dx == 0) continue;

                int x = (cx + dx + W) % W;
                int idx = IDX_OF_Y_X(W, y, x);

                items[n_items++] = (refinement_item_t){
                    .idx = idx,
                    .dist = 0.0,
                    .need_calc = 1
                };

                #ifdef ENABLE_STATS
                num_visited++;
                #endif
            }
        }
    }

    // --------------------------------------------------
    // 2. 距離計算を並列実行
    // --------------------------------------------------

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for(int i = 0; i < n_items; i++) {

        if(!items[i].need_calc) continue;

        int idx = items[i].idx;
        int x = IDX_TO_X(W, idx);
        int y = IDX_TO_Y(W, idx);

        items[i].dist =
            DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x),
                             input, FTR_DIM);
    }

    // --------------------------------------------------
    // 3. 直列でBMUとsecond BMUを選択
    // --------------------------------------------------

    int best_idx = -1;
    int second_idx = -1;

    double best_dist = INFINITY;
    double second_dist = INFINITY;

    for(int i = 0; i < n_items; i++) {

        update_top2(
            items[i].idx, items[i].dist,
            &best_idx, &best_dist,
            &second_idx, &second_dist
        );
    }

    // --------------------------------------------------
    // 4. ADDITIONAL_REFINEMENT
    // --------------------------------------------------

    #define ADDITIONAL_REFINEMENT

    #ifdef ADDITIONAL_REFINEMENT

    int additional_start = n_items;

    int bmu_x = IDX_TO_X(W, best_idx);
    int bmu_y = IDX_TO_Y(W, best_idx);

    for(int dy = -1; dy <= 1; dy++) {

        int y = (bmu_y + dy + H) % H;

        for(int dx = -1; dx <= 1; dx++) {

            if(dy == 0 && dx == 0) continue;

            int x = (bmu_x + dx + W) % W;
            int idx = IDX_OF_Y_X(W, y, x);

            items[n_items++] = (refinement_item_t){
                .idx = idx,
                .dist = 0.0,
                .need_calc = 1
            };

            #ifdef ENABLE_STATS
            num_visited++;
            STATS_RECORD.num_visited_8++;
            #endif
        }
    }

    // 追加近傍の距離計算
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for(int i = additional_start; i < n_items; i++) {

        int idx = items[i].idx;
        int x = IDX_TO_X(W, idx);
        int y = IDX_TO_Y(W, idx);

        items[i].dist =
            DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x),
                             input, FTR_DIM);
    }

    // 追加近傍の結果を直列でtop-2に反映
    for(int i = additional_start; i < n_items; i++) {

        double d = items[i].dist;
        int idx = items[i].idx;

        if(d < best_dist) {
            #ifdef ENABLE_STATS
            STATS_RECORD.num_improved_8++;
            #endif
        }

        update_top2(
            idx, d,
            &best_idx, &best_dist,
            &second_idx, &second_dist
        );
    }

    #endif

    // --------------------------------------------------
    // 5. 結果を返す
    // --------------------------------------------------

    bmu_x = IDX_TO_X(W, best_idx);
    bmu_y = IDX_TO_Y(W, best_idx);

    #ifdef MEASURE_TE
    if(second_idx >= 0) {
        second_bmu->grid.x = IDX_TO_X(W, second_idx);
        second_bmu->grid.y = IDX_TO_Y(W, second_idx);
        second_bmu->qe = second_dist;
    } else {
        second_bmu->grid.x = -1;
        second_bmu->grid.y = -1;
        second_bmu->qe = INFINITY;
    }
    #endif

    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_slide_refinement += e_time(&tp1, &tp2);
    STATS_RECORD.num_visited_units_at_slide_refinement += num_visited;
    #endif

    return (bmu_result_t){
        (grid_t){ .x = bmu_x, .y = bmu_y },
        .qe = best_dist
    };
}
#ifdef REFINEMENT_IN_PARALLEL
#else
// 事前審査（GRID-STRIDE法で間引いたユニットから選択）で求めた num_seed_candidates 個のSEED候補とそれぞれの近傍（周囲ユニット）からBMUを選択する．
bmu_result_t select_bmu_by_slide_refinement(
    const som_t *som, const ftr_element_type *input, 
    const answer_type candidates[], const int num_seed_candidates, 
    int refinement_steps, bmu_result_t *second_bmu
)
{
    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #endif
    const int H = som->grid_y, W = som->grid_x;
    double min_dist = candidates[0].dist;                                               // 事前審査で見つけた最小距離
    int bmu_x = IDX_TO_X(W,candidates[0].data_num), bmu_y = IDX_TO_Y(W,candidates[0].data_num);   // その格子座標    
    #ifdef MEASURE_TE
        distance_t second_min = candidates[1].dist; // 事前審査で見つけた2番目に小さい距離
        int second_x = IDX_TO_X(W,candidates[1].data_num), second_y = IDX_TO_Y(W,candidates[1].data_num);
    #endif

//#define CHECK_DUPLICATE_VISIT
    #ifdef CHECK_DUPLICATE_VISIT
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
    for(int c = 0; c < num_seed_candidates; c++) {
        if(candidates[c].data_num != -1) { SET_VISITED(vtbl, candidates[c].data_num); }
    }
    #endif

    #ifdef ENABLE_STATS
    long long num_visited = 0;
    #endif
    for(int c = 0; c < num_seed_candidates; c++) {
        if(candidates[c].data_num < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動かないはず．
        int cx = IDX_TO_X(W, candidates[c].data_num);
        int cy = IDX_TO_Y(W, candidates[c].data_num);
        int steps = refinement_steps;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                int x = (cx + dx + W) % W; // トーラス対応
                int idx = IDX_OF_Y_X(W, y, x);
                #ifdef CHECK_DUPLICATE_VISIT
                if(IS_VISITED(vtbl, idx)) continue;
                SET_VISITED(vtbl, idx);
                #endif
                #ifdef ENABLE_STATS
                num_visited++;
                #endif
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

#define ADDITIONAL_REFINEMENT
    #ifdef ADDITIONAL_REFINEMENT
    // ほとんど効果が無いので，コメントアウトした．
    // ここで，最後にもう一度，近傍補正行う．
    // 上で求めた bmu_x, bmu_y の8近傍を見てみる．
    for(int dy = -1; dy <= 1; dy++) {
        int y = (bmu_y + dy + H) % H; // トーラス対応
        for(int dx = -1; dx <= 1; dx++) {
            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
            int x = (bmu_x + dx + W) % W; // トーラス対応
            int idx = IDX_OF_Y_X(W, y, x);
            #ifdef CHECK_DUPLICATE_VISIT
            if(IS_VISITED(vtbl, idx)) continue;
            SET_VISITED(vtbl, idx);
            #endif
            #ifdef ENABLE_STATS
            num_visited++;
            STATS_RECORD.num_visited_8++;
            #endif
            double d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
            if(d < min_dist) {
                #ifdef MEASURE_TE
                    second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
                #endif
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
                #ifdef ENABLE_STATS
                STATS_RECORD.num_improved_8++;
                #endif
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
    #endif

    #ifdef MEASURE_TE
    second_bmu->grid.x = second_x; second_bmu->grid.y = second_y; second_bmu->qe = second_min;
    #endif
    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_slide_refinement += e_time(&tp1, &tp2);
    STATS_RECORD.num_visited_units_at_slide_refinement += num_visited;
    #endif
    return (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y}, .qe = min_dist };
}
#endif

// 事前審査（GRID-STRIDE法で間引いたユニットから選択）で求めた num_seed_candidates 個のSEED候補のそれぞれの近傍（周囲ユニット）を精査してSEED候補を選び直す．
void refine_seeds(const som_t *som, const ftr_element_type *input, answer_type candidates[], const int num_seed_candidates, int refinement_steps)
{
    const int H = som->grid_y, W = som->grid_x;
    answer_type refined_seeds[num_seed_candidates];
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
    // 元のSEEDを候補にコピー．訪問済みのユニットを記録（ただし，事前審査で候補に残ったものだけ．全部記録するとコストがかかり過ぎる）
    dist_type max_min_dist = candidates[0].dist; // 事前審査で見つけたSEED候補中の最長距離
    int max_min_idx = candidates[0].data_num;
    CLEAR_VISITED(vtbl);
    for(int c = 0; c < num_seed_candidates; c++) {
        refined_seeds[c] = candidates[c];
        if(candidates[c].data_num != -1) {
            SET_VISITED(vtbl, candidates[c].data_num);
            if(candidates[c].dist > max_min_dist) {
                max_min_dist = candidates[c].dist;
                max_min_idx = candidates[c].data_num;
            }
        } else {
            refined_seeds[c].dist = UINT_MAX;
        }
    }

    for(int c = 0; c < num_seed_candidates; c++) {
        if(candidates[c].data_num < 0) continue; // 上で求めているので，この判定は不要．というより，ここでcontinueとなるときは，ちゃんと動かないはず．
        int cx = IDX_TO_X(W, candidates[c].data_num);
        int cy = IDX_TO_Y(W, candidates[c].data_num);
        int steps = refinement_steps;
        for(int dy = -steps; dy <= steps; dy++) {
            int y = (cy + dy + H) % H; // トーラス対応
            for(int dx = -steps; dx <= steps; dx++) {
                if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                int x = (cx + dx + W) % W; // トーラス対応
                int idx = IDX_OF_Y_X(W, y, x);
                if(IS_VISITED(vtbl, idx)) continue;
                SET_VISITED(vtbl, idx);
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input, FTR_DIM);
                if(d < max_min_dist || (d == max_min_dist && idx < max_min_idx)) {
                    int j;
                    for(j = num_seed_candidates - 1; j > 0 && (d < refined_seeds[j].dist || (d == refined_seeds[j].dist && idx < refined_seeds[j].data_num)); j--) {
                        refined_seeds[j] = refined_seeds[j - 1];
                    }
                    refined_seeds[j].dist = d;
                    refined_seeds[j].data_num = idx;
                    max_min_dist = refined_seeds[num_seed_candidates - 1].dist;
                    max_min_idx = refined_seeds[num_seed_candidates - 1].data_num;
                }
            }
        }
    }
    for(int c = 0; c < num_seed_candidates; c++)
        candidates[c] = refined_seeds[c];
    // ここで，最後にもう一度，近傍補正行う．（ここでは，行わない？）
/*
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
*/
}

#ifdef PIVOT_FILE

#ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
struct_bucket *new_bucket_for_som(som_t *som, int grid_stride)
// version 2.0 (using arrays only idx and bucket)
{
	const int H = som->grid_y, W = som->grid_x;
	const int num_data = ((H + grid_stride - 1) / grid_stride) * ((W + grid_stride - 1 ) / grid_stride);
	struct_bucket *b = (struct_bucket *)malloc(sizeof(struct_bucket));
    printf("new_bucket_for_som: num_data = %d\n", num_data);
	b->num_data = num_data;
	// つぎの二つのメンバは，ここでは未使用
	b->ftr_data = NULL;
	b->sk = NULL; 

	b->idx = (int *)malloc(sizeof(int) * num_data);
	b->bkt = (int *)calloc((1ULL << PJT_DIM) + 2, sizeof(int));

	int *bucket = b->bkt + 1;
	for(int y = 0; y < H; y += grid_stride)
		for(int x = 0; x < W; x += grid_stride)
			bucket[SKETCH_OF(som, y, x) + 1U]++;
	for(long i = 0; i < (1L << PJT_DIM); i++) bucket[i + 1] += bucket[i];
	for(int y = 0; y < H; y += grid_stride)
		for(int x = 0; x < W; x += grid_stride)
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
// grid_stride = -1     => 多段GS法
// grid_stride = -n     => 多段GS法(2) 各段では，スケッチフィルタリング後にベクトル距離による選択も行う．
//                         スケッチフィルタリングでは，k (num_k for sketch filtering) のn倍を選び，ベクトル距離でk個を選ぶ．
// grid_stride = 1      => すべてのユニット
// grid_stride = n >= 2 => n個置きに間引いたユニット
// まず，スケッチの非対称距離（priority）で上位（少ないほど上位）のものに候補を絞り込む．
// 求める候補数は，kNN_buffer の knn->k で設定されている．
// #ifdef REFINE_AT_SKETCH_FILTERING
//  =>  それぞれの8近傍を何段階か展開して，補正によって選び直す候補をリストを作成する（ここは直列）．
//      最後に，それから NUM_K_FOR_BMU 個を選んで，BMU候補として返す．
void select_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, const som_t *som, int grid_stride) {
    static int first = 1;
    const int H = som->grid_y;
    const int W = som->grid_x;
//    #ifdef ENABLE_STATS
//    struct timespec tp1, tp2;
//    clock_gettime(CLOCK_METHOD, &tp1);
//    #endif
    
    make_empty_kNN_buffer(knn);

    // スケッチによる候補選択時に，grid_stride が2以上のときは，
    // REFINE_AT_SKETCH_FILTERING が定義されていれば，後で間引かれたスケッチを近傍補正で候補に加える．
/*
    #ifdef REFINE_AT_SKETCH_FILTERING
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
*/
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
    #ifdef ENABLE_STATS
    struct timespec tp3, tp4;
    clock_gettime(CLOCK_METHOD, &tp3);
    #endif
    int pr_count = 0;

    static int gs_chk = 1;
    if(grid_stride == -1) {
        // Without using SKETCH FILTERING && with multi-stage GRID_STRIDE (多段間引き事前審査)
        static int first = 1;
        if(first) {
            printf("select_bmu with multi-stage STRIDE, k = %d\n", knn->k); first = 0;
        }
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
        int k = knn->k;
        answer_type top_k[k];

        // 多段GSの初期の grid-stride を求める（gs飛びのユニット数が求める候補数以上である最大のもの，ただし，2^mのもの）
        int gs = 1;
        while(1) {
            int next_gs = gs * 2;
            int count = ((H + next_gs - 1) / next_gs)
                    * ((W + next_gs - 1) / next_gs);
            if(count < k) break;
            gs = next_gs;
        }
        if(gs_chk) fprintf(stderr, "grid-stride = %d, k = %d, gs = %d\n", grid_stride, k, gs);
        // シングルスレッド版
        // まず，全体のユニットからgs飛びのものに限定してpriorityを求める．
        CLEAR_VISITED(vtbl);
        for(int y = 0; y < H; y += gs) {
            for(int x = 0; x < W; x += gs) {
                int idx = IDX_OF_Y_X(W, y, x);
                dist_type pr = priority(SKETCH_OF(som, y, x), qs);
                pr_count++;
                answer_type ans = { .data_num = idx, .dist = pr };
                push_kNN_buffer(&ans, knn);
                SET_VISITED(vtbl, idx); // 訪問済みのユニットを記録
            }
        }
        flush_kNN_buffer(knn); // この時点での top-k を確定

        // gs を半分半分にして，その範囲で局所探索してSEEDを精査する．
        // gs <= 2 * refinement_steps になると，最終のselect_bmu_by_slide_refinementで各SEEDの縦横前後refinement_stepsを調べるので，そうでない間だけくり返す．
        while(gs > 2 * REFINEMENT_STEPS_EFFECTIVE) {
            // 前の段階での top-k をコピーして確定する（kNN_bufferは，この後からpushでtop-kが入れ替わるので）
            for(int c = 0; c < k; c++) top_k[c] = knn->buff[c];
            gs /= 2;
            if(gs_chk) fprintf(stderr, "gs = %d\n", gs);
            // 各SEEDの周囲（縦横前後gs）を調べる．
            for(int c = 0; c < k; c++) {
                int sy = IDX_TO_Y(W, top_k[c].data_num);
                int sx = IDX_TO_X(W, top_k[c].data_num);
                for(int j = -1; j <= 1; j++) {
                    for(int i = -1; i <= 1; i++) {
                        if(j == 0 && i == 0) continue; // 元のSEEDは調査済み
                        int y = (sy + j * gs + H) % H; // トーラス対応
                        int x = (sx + i * gs + W) % W; // トーラス対応 
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        dist_type pr = priority(SKETCH_OF(som, y, x), qs);
                        pr_count++;
                        answer_type ans = { .data_num = idx, .dist = pr };
                        push_kNN_buffer(&ans, knn);
                        SET_VISITED(vtbl, idx);
                    }
                }
            }
            flush_kNN_buffer(knn); // この時点での top-k を確定
//            getchar();
        }
        if(gs_chk) gs_chk = 0;
    } else if(grid_stride <= -2) {
//#define SHRINK_BY_QUATER
        int shrink_factor = 2, range = 1;
        #ifdef SHRINK_BY_QUATER
        shrink_factor = 4; range = 2;
        #endif
        // gs を半分半分にして（SHRINK_BY_QUATERのときは4分の1ずつ減らして），その範囲で局所探索してSEEDを精査する．
#define MULTI_STAGE_GS_SK_BMU_IN_PARALLEL
        #ifdef MULTI_STAGE_GS_SK_BMU_IN_PARALLEL
        // Multi-stage GRID-STRIDE with SKETCH FILTERING
        // 各段階でスケッチフィルタリングとベクトル距離による選択を行う．

        static int first = 1;
        if(first) {
            printf("select_bmu with multi-stage STRIDE, k = %d\n",
                   knn->k);
            first = 0;
        }

        // 重複訪問を避けるためのテーブル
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
        int k = knn->k;

        // スケッチフィルタリング用kNN_buffer
        int k2 = k * (-grid_stride);

        /*
        // 初期のgrid-strideを求める
        int gs = 1;
        while(1) {
            int next_gs = gs * 2;
            int count =
                ((H + next_gs - 1) / next_gs) *
                ((W + next_gs - 1) / next_gs);

            if(count < k2) break;
            gs = next_gs;
        }
*/
        // -------------------------------------------------
        // Determine initial grid stride
        // -------------------------------------------------
        int min_count = INITIAL_SEED_MULTIPLIER * k2;

        int gs = 1;
        while(1) {
            int next_gs = gs * 2;
            int count = ((H + next_gs - 1) / next_gs)
                      * ((W + next_gs - 1) / next_gs);

            if(count < min_count) break;
            gs = next_gs;
        }

        if(gs_chk) {
            fprintf(stderr,
                    "grid-stride = %d, k2 = %d, k = %d, gs = %d\n",
                    grid_stride, k2, k, gs);
        }

//#define USE_QUICK_SELECT
        #ifndef USE_QUICK_SELECT

        static kNN_buffer *knn2 = NULL;
        if(knn2 == NULL || knn2->k < k2) {
            if(knn2 != NULL) free_kNN_buffer(knn2);
            knn2 = new_kNN_buffer(k2);
        }

        answer_type top_k[k];

        // 作業用配列
        // 初期段階の候補数と，後続段階の候補数の大きい方を確保する．
        int first_capacity = ((H + gs - 1) / gs) * ((W + gs - 1) / gs);
        #ifdef SHRINK_BY_QUATER
        int stage_capacity = k * 25;
        #else
        int stage_capacity = k * 8;
        #endif
        int capacity = first_capacity > stage_capacity ? first_capacity : stage_capacity;
        answer_type *candidate_answers = (answer_type *)MALLOC(sizeof(answer_type) * capacity);

        #if defined(_OPENMP) && NUM_THREADS > 1
            omp_set_num_threads(NUM_THREADS);
        #endif

        // --------------------------------------------------
        // 最初の段階：GSサンプリング
        // --------------------------------------------------

        make_empty_kNN_buffer(knn2);
        CLEAR_VISITED(vtbl);

        // 候補ユニットの列挙と重複除去（直列）
        int candidate_count = 0;
        for(int y = 0; y < H; y += gs) {
            for(int x = 0; x < W; x += gs) {
                int idx = IDX_OF_Y_X(W, y, x);
                candidate_answers[candidate_count++].data_num = idx;
                SET_VISITED(vtbl, idx);
            }
        }

        if(gs_chk) {
            fprintf(stderr,
                    "grid-stride = %d, k2 = %d, k = %d, gs = %d, candidate_count = %d\n",
                    grid_stride, k2, k, gs, candidate_count);
        }

        // priority計算（並列）
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int c = 0; c < candidate_count; c++) {
            int idx = candidate_answers[c].data_num;
            int x = IDX_TO_X(W, idx);
            int y = IDX_TO_Y(W, idx);
            dist_type pr = priority(SKETCH_OF(som, y, x), qs);
            candidate_answers[c].dist = pr;
        }

        pr_count += candidate_count;

        // kNN_bufferを用いて top-k2 を選択（直列）
        for(int c = 0; c < candidate_count; c++) {
            push_kNN_buffer(&candidate_answers[c], knn2);
        }
        if(knn2->num >= knn2->k) {
            flush_kNN_buffer(knn2);
        }

        // ベクトル距離計算（並列）
        int distance_count = k2 < knn2->num ? k2 : knn2->num;

        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int c = 0; c < distance_count; c++) {
            int idx = knn2->buff[c].data_num;
            int x = IDX_TO_X(W, idx);
            int y = IDX_TO_Y(W, idx);
            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), qs->query.ftr, FTR_DIM);
            candidate_answers[c].data_num = idx;
            candidate_answers[c].dist = d;
        }

        // kNN_bufferを用いて top-k を選択（直列）
        for(int c = 0; c < distance_count; c++) {
            push_kNN_buffer(&candidate_answers[c], knn);
        }
        flush_kNN_buffer(knn);

        // --------------------------------------------------
        // 2段階目以降：GSを半分ずつ縮小して探索
        // --------------------------------------------------

        while(gs > 2 * REFINEMENT_STEPS_EFFECTIVE) {

            // 前段階のSEEDを保存
            for(int c = 0; c < k; c++) {
                top_k[c] = knn->buff[c];
            }

            // GSを半分にする
//            gs /= 2;
            gs /= shrink_factor;

            if(gs_chk) {
                fprintf(stderr, "gs = %d\n", gs);
            }

            make_empty_kNN_buffer(knn2);

            // 候補ユニットの列挙と重複除去（直列）
            candidate_count = 0;
            for(int c = 0; c < k; c++) {
                int sy = IDX_TO_Y(W, top_k[c].data_num);
                int sx = IDX_TO_X(W, top_k[c].data_num);
                // 8近傍を調べる
                for(int j = -range; j <= range; j++) {
                    for(int i = -range; i <= range; i++) {
                        if(j == 0 && i == 0) continue;
                        int y = (sy + j * gs + H) % H;
                        int x = (sx + i * gs + W) % W;
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        candidate_answers[candidate_count++].data_num = idx;
                        SET_VISITED(vtbl, idx);
                    }
                }
            }
            if(gs_chk) {
                fprintf(stderr,
                        "grid-stride = %d, k2 = %d, k = %d, gs = %d, candidate_count = %d\n",
                        grid_stride, k2, k, gs, candidate_count);
            }
            // priority計算（並列）
            #if defined(_OPENMP) && NUM_THREADS > 1
            #pragma omp parallel for schedule(static)
            #endif
            for(int c = 0; c < candidate_count; c++) {
                int idx = candidate_answers[c].data_num;
                int x = IDX_TO_X(W, idx);
                int y = IDX_TO_Y(W, idx);
                dist_type pr = priority(SKETCH_OF(som, y, x), qs);
                candidate_answers[c].dist = pr;
            }
            pr_count += candidate_count;
            // kNN_bufferへの登録（直列）
            for(int c = 0; c < candidate_count; c++) {
                push_kNN_buffer(&candidate_answers[c], knn2);
            }

            if(knn2->num >= knn2->k) {
                flush_kNN_buffer(knn2);
            }

            // ベクトル距離計算（並列）
            int distance_count = k2 < knn2->num ? k2 : knn2->num;

            #if defined(_OPENMP) && NUM_THREADS > 1
            #pragma omp parallel for schedule(static)
            #endif
            for(int c = 0; c < distance_count; c++) {
                int idx = knn2->buff[c].data_num;
                int x = IDX_TO_X(W, idx);
                int y = IDX_TO_Y(W, idx);
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), qs->query.ftr, FTR_DIM);
                candidate_answers[c].data_num = idx;
                candidate_answers[c].dist = d;
            }

            // kNN_bufferへの登録（直列）
            for(int c = 0; c < distance_count; c++) {
                push_kNN_buffer(&candidate_answers[c], knn);
            }
            flush_kNN_buffer(knn);
        }
        #else
        #ifdef SHRINK_BY_QUATER
        int stage_capacity = k * 26;
        #else
        int stage_capacity = k * 9;
        #endif
        int first_capacity = ((H + gs - 1) / gs) * ((W + gs - 1) / gs);
        int capacity = first_capacity > stage_capacity ? first_capacity : stage_capacity;
        answer_type *candidate_answers = (answer_type *)MALLOC(sizeof(answer_type) * capacity);

        #if defined(_OPENMP) && NUM_THREADS > 1
            omp_set_num_threads(NUM_THREADS);
        #endif

        // --------------------------------------------------
        // 最初の段階：GSサンプリング
        // --------------------------------------------------
        CLEAR_VISITED(vtbl);

        // 候補ユニットの列挙と重複除去（直列）
        int candidate_count = 0;
        for(int y = 0; y < H; y += gs) {
            for(int x = 0; x < W; x += gs) {
                int idx = IDX_OF_Y_X(W, y, x);
                candidate_answers[candidate_count++].data_num = idx;
                SET_VISITED(vtbl, idx);
            }
        }

        // priority計算（並列）
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int c = 0; c < candidate_count; c++) {
            int idx = candidate_answers[c].data_num;
            int x = IDX_TO_X(W, idx);
            int y = IDX_TO_Y(W, idx);
            dist_type pr = priority(SKETCH_OF(som, y, x), qs);
            candidate_answers[c].dist = pr;
        }

        pr_count += candidate_count;

        quick_select_k_answer(candidate_answers, 0, candidate_count - 1, k2);

        // ベクトル距離計算（並列）
        int distance_count = k2 < candidate_count ? k2 : candidate_count;

        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for schedule(static)
        #endif
        for(int c = 0; c < distance_count; c++) {
            int idx = candidate_answers[c].data_num;
            int x = IDX_TO_X(W, idx);
            int y = IDX_TO_Y(W, idx);
            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), qs->query.ftr, FTR_DIM);
            candidate_answers[c].dist = d;
        }

        quick_select_k_answer(candidate_answers, 0, distance_count - 1, k);

        // --------------------------------------------------
        // 2段階目以降：GSを半分ずつ縮小して探索
        // --------------------------------------------------

        while(gs > 2 * REFINEMENT_STEPS_EFFECTIVE) {
            // GSを半分にする
            // gs /= 2;
            gs /= shrink_factor;

            if(gs_chk) {
                fprintf(stderr, "gs = %d\n", gs);
            }

            // 候補ユニットの列挙と重複除去（直列）
            candidate_count = 0;
            // candidate_answers[c] (c = 0, ... k - 1) : 前回までのSEED
            // candidate_answers[k + i] (i = 0, ... , candidate_count) : SEED の8近傍（重複除去）
            for(int c = 0; c < k; c++) {
                int sy = IDX_TO_Y(W, candidate_answers[c].data_num);
                int sx = IDX_TO_X(W, candidate_answers[c].data_num);
                // 8近傍を調べる
                for(int j = -range; j <= range; j++) {
                    for(int i = -range; i <= range; i++) {
                        if(j == 0 && i == 0) continue;
                        int y = (sy + j * gs + H) % H;
                        int x = (sx + i * gs + W) % W;
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        candidate_answers[k + candidate_count++].data_num = idx; 
                        SET_VISITED(vtbl, idx);
                    }
                }
            }

            // priority計算（並列）
            #if defined(_OPENMP) && NUM_THREADS > 1
            #pragma omp parallel for schedule(static)
            #endif
            for(int c = 0; c < candidate_count; c++) {
                int idx = candidate_answers[k + c].data_num;
                int x = IDX_TO_X(W, idx);
                int y = IDX_TO_Y(W, idx);
                dist_type pr = priority(SKETCH_OF(som, y, x), qs);
                candidate_answers[k + c].dist = pr;
            }
            pr_count += candidate_count;
            quick_select_k_answer(candidate_answers, k, k + candidate_count - 1, k2);

            // ベクトル距離計算（並列）
            #if defined(_OPENMP) && NUM_THREADS > 1
            #pragma omp parallel for schedule(static)
            #endif
            for(int c = 0; c < k2; c++) {
                int idx = candidate_answers[k + c].data_num;
                int x = IDX_TO_X(W, idx);
                int y = IDX_TO_Y(W, idx);
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), qs->query.ftr, FTR_DIM);
                candidate_answers[k + c].dist = d;
            }
            quick_select_k_answer(candidate_answers, 0, k + k2 - 1, k);
        }
        assert(knn->num == 0);
        // make_empty_kNN_buffer(knn);
        for(int c = 0; c < k; c++) {
            push_kNN_buffer(&candidate_answers[c], knn);
        }
        // flush_kNN_buffer(knn);
        #endif

        #else
        // Without using SKETCH FILTERING && with multi-stage GRID_STRIDE (2) (多段間引き事前審査)
        // 各段において，GS法で限定したユニットからスケッチフィルタリングで k * (- grid_stride) を選択してから，ベクトル距離によってseedを選択する．
        static int first = 1;
        if(first) {
            printf("select_bmu with multi-stage STRIDE, k = %d\n", knn->k); first = 0;
        }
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
        // スケッチフィルタリングのためのkNN_buffer
        int k2 = knn->k * (-grid_stride);
        static kNN_buffer *knn2 = NULL;
        if(knn2 == NULL || knn2->k < k2) {
            if(knn2 != NULL) free_kNN_buffer(knn2);
            knn2 = new_kNN_buffer(k2);
        }

        int k = knn->k;
        answer_type top_k[k];

        // 多段GSの初期の grid-stride を求める（gs飛びのユニット数が求める候補数以上である最大のもの，ただし，2^mのもの）
        int gs = 1;
        while(1) {
            int next_gs = gs * 2;
            int count = ((H + next_gs - 1) / next_gs)
                    * ((W + next_gs - 1) / next_gs);
            if(count < k2) break;
            gs = next_gs;
        }
        if(gs_chk) fprintf(stderr, "grid-stride = %d, k2 = %d, k = %d, gs = %d\n", grid_stride, k2, k, gs);
        // シングルスレッド版
        // まず，全体のユニットからgs飛びのものに限定してpriorityを求める．
        make_empty_kNN_buffer(knn2);
        CLEAR_VISITED(vtbl);
        for(int y = 0; y < H; y += gs) {
            for(int x = 0; x < W; x += gs) {
                int idx = IDX_OF_Y_X(W, y, x);
                dist_type pr = priority(SKETCH_OF(som, y, x), qs);
                pr_count++;
                answer_type ans = { .data_num = idx, .dist = pr };
                push_kNN_buffer(&ans, knn2);
                SET_VISITED(vtbl, idx); // 訪問済みのユニットを記録
            }
        }
        if(knn2->num >= knn2->k) {
            flush_kNN_buffer(knn2); // この時点での top-k2 を確定
        }
        // ベクトル距離計算でtop-kを選択
        for(int c = 0; c < (k2 < knn2->num ? k2 : knn2->num); c++) {
            int idx = knn2->buff[c].data_num;
            int x = IDX_TO_X(W, idx);
            int y = IDX_TO_Y(W, idx);
            distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), qs->query.ftr, FTR_DIM);
            answer_type ans = { .data_num = idx, .dist = d };
            push_kNN_buffer(&ans, knn); // ベクトル距離での選択には knn を用いる．
        }
        flush_kNN_buffer(knn); // top-k を確定
        
// #define SHRINK_BY_QUATER
        int shrink_factor = 2, range = 1;
        #ifdef SHRINK_BY_QUATER
        shrink_factor = 4; range = 2;
        #endif
        // gs を半分半分にして（SHRINK_BY_QUATERのときは4分の1ずつ減らして），その範囲で局所探索してSEEDを精査する．
        // gs <= 2 * refinement_steps になると，最終のselect_bmu_by_slide_refinementで各SEEDの縦横前後refinement_stepsを調べるので，そうでない間だけくり返す．
        while(gs > 2 * REFINEMENT_STEPS_EFFECTIVE) {
            // 前の段階での top-k をコピーして確定する（kNN_bufferは，この後からpushでtop-kが入れ替わるので）
            for(int c = 0; c < k; c++) top_k[c] = knn->buff[c];
            gs /= shrink_factor;
            if(gs_chk) fprintf(stderr, "gs = %d\n", gs);
            // 各SEEDの周囲（縦横前後gs）を調べる．
            make_empty_kNN_buffer(knn2); // 前段でのseedは除外してフィルタリングする．
            for(int c = 0; c < k; c++) {
                int sy = IDX_TO_Y(W, top_k[c].data_num);
                int sx = IDX_TO_X(W, top_k[c].data_num);
                for(int j = -range; j <= range; j++) {
                    for(int i = -range; i <= range; i++) {
                        if(j == 0 && i == 0) continue; // 元のSEEDは調査済み
                        int y = (sy + j * gs + H) % H; // トーラス対応
                        int x = (sx + i * gs + W) % W; // トーラス対応 
                        int idx = IDX_OF_Y_X(W, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        dist_type pr = priority(SKETCH_OF(som, y, x), qs);
                        pr_count++;
                        answer_type ans = { .data_num = idx, .dist = pr };
                        push_kNN_buffer(&ans, knn2);
                        SET_VISITED(vtbl, idx);
                    }
                }
            }
            if(knn2->num >= knn2->k) {
                flush_kNN_buffer(knn2); // この時点での top-k2 を確定
            }
            // ベクトル距離計算でtop-kを選択
            for(int c = 0; c < (k2 < knn2->num ? k2 : knn2->num); c++) {
                int idx = knn2->buff[c].data_num;
                int x = IDX_TO_X(W, idx);
                int y = IDX_TO_Y(W, idx);
                distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), qs->query.ftr, FTR_DIM);
                answer_type ans = { .data_num = idx, .dist = d };
                push_kNN_buffer(&ans, knn); // ベクトル距離での選択には knn を用いる．
            }
            flush_kNN_buffer(knn); // top-k を確定
        }
        #endif
        if(gs_chk) gs_chk = 0;
    } else {
        #if defined(_OPENMP) && NUM_THREADS > 1
            if(first) { printf("select_bmu_candidates: GRID-STRIDE = %d, Multi-Thread\n", grid_stride); first = 0; }
            omp_set_num_threads(NUM_THREADS);
            #pragma omp parallel for schedule(static)
            for(int y = 0; y < H; y += grid_stride) {
                for(int x = 0; x < W; x += grid_stride) {
                    int idx = IDX_OF_Y_X(W, y, x);
                    pr_table[idx] = priority(SKETCH_OF(som, y, x), qs);
                }
            }
        #else
            if(first) { printf("select_bmu_candidates: GRID-STRIDE = %d, Single-Thread\n", grid_stride); first = 0; }
            for(int y = 0; y < H; y += grid_stride) {
                for(int x = 0; x < W; x += grid_stride) {
                    int idx = IDX_OF_Y_X(W, y, x);
                    pr_table[idx] = priority(SKETCH_OF(som, y, x), qs);
                    pr_count++;
                }
            }
        #endif
    /*
        #ifdef ENABLE_STATS
        clock_gettime(CLOCK_METHOD, &tp4);
        STATS_RECORD.cost_priority += e_time(&tp3, &tp4);
        STATS_RECORD.priority_computation_count += (H / grid_stride) * (W / grid_stride);
        #endif
    */
        // kNN_buffer に priority を idx とともに push（直列）して，上位を選択する．
        for(int y = 0; y < H; y += grid_stride) {
            for(int x = 0; x < W; x += grid_stride) {
                int idx = IDX_OF_Y_X(W, y, x);
                answer_type ans = { .data_num = idx, .dist = pr_table[idx] };
                push_kNN_buffer(&ans, knn);
    //            #ifdef REFINE_AT_SKETCH_FILTERING
    //            SET_VISITED(vtbl, idx);
    //            #endif
            }
        }
        flush_kNN_buffer(knn);
    }
    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp4);
    STATS_RECORD.cost_priority += e_time(&tp3, &tp4);
    STATS_RECORD.priority_computation_count += pr_count;
    #endif
    /*
    #ifdef REFINE_AT_SKETCH_FILTERING
        // 間引かれたユニットによる候補に対して，近傍補正で候補に加える．
        // ここでも，8近傍だけでなく，STRIDEの半分以上のステップ数にしてみる方が良いかも．
        // knn_buff には，後で候補が push されていくので，いったん，この時点での候補を取り出しておく．
        int idx[knn->k];
        for(int k = 0; k < knn->k; k++) { idx[k] = knn->buff[k].data_num; }

        // 8近傍補正（直列）（1段階のみ）
        for(int k = 0; k < knn->k; k++){
            int y = IDX_TO_Y(W, idx[k]);
            int x = IDX_TO_X(W, idx[k]);
            const int steps = 1;
            for(int dy = -steps; dy <= steps; dy++){
                for(int dx = -steps; dx <= steps; dx++){
                    if(dy == 0 && dx == 0) continue; // 自分自身は，すでに訪問済み
                    int ny = (y + dy + H) % H;
                    int nx = (x + dx + W) % W;
                    int nidx = IDX_OF_Y_X(W, ny, nx);
                    if(!IS_VISITED(vtbl, nidx)){
                        SET_VISITED(vtbl, nidx);
                        answer_type ans_n = { .data_num = nidx, .dist = priority(SKETCH_OF(som, ny, nx), qs) };
                        push_kNN_buffer(&ans_n, knn);
                    }
                }
            }
        }
        flush_kNN_buffer(knn);sch
    #endif
*/
//    #ifdef ENABLE_STATS
//    clock_gettime(CLOCK_METHOD, &tp2);
//    STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
//    #endif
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
// 求めた target_num_candidates 個の候補は，candidates に格納する．
// 列挙法は，ENUMERATION_BY_SINGLE_THREAD_ONLY のみ対応．並列化版は未完成．
// refinement_steps はフィルタリングで求めた候補の周辺に正解があるかどうかを評価するために用いている．実際の slide refinement を行うわけでなはい．
void select_candidates_by_sketch_filtering(
    const som_t *som, ftr_element_type *input, const pivot_type *pivot, 
    int grid_stride, int target_num_candidates, answer_type candidates[], 
    int refinement_steps, bmu_result_t true_bmu) 
{
    // input を質問とする priority 計算の準備
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    struct_query_sketch qs;
    static query_type query = {.query_num = 0, .ftr = NULL};
    query.query_num++;
    query.ftr = input;
    #ifdef SCORE_P_1ST
    set_query_sketch_p(&qs, &query, pivot, 0.1 * SCORE_P_1ST);
    #else
    set_query_sketch(&qs, &query, pivot);
    #endif

    #ifdef ENABLE_STATS
    // set_query_sketch_p または set_query_sketch では，PJT_DIM 回ベクトル距離計算を行っている．
    STATS_RECORD.distance_computation_count += PJT_DIM;
    #endif
    // スケッチを用いた非対称距離によって上位 target_num_candidates 個を選ぶ．
    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
        // 列挙法を用いる．
        static interval_list *ivl = NULL;
        static int fst = 1;
        #ifdef ENUMERATION_BY_SINGLE_THREAD_ONLY
        int nt_for_enumeration = 1;
        #else
        int nt_for_enumeration = NUM_THREADS;
        #endif
        if(ivl == NULL || ivl->size < target_num_candidates) {
            if(ivl != NULL) free_interval_list(ivl);
            ivl = new_interval_list(nt_for_enumeration, target_num_candidates);
        }
        if(fst) { fprintf(stderr, "filtering_by_sketch_enumeration_c2_n_interval (nt for enumeration = %d) ... ", nt_for_enumeration);}
        int nc = filtering_by_sketch_enumeration_c2_n_interval(&qs, som->bkt, som->que, ivl, target_num_candidates);
        if(fst) { fprintf(stderr, "OK: nc = %d\n", nc);}
        fst=0;

        // 求めた候補を candidates に格納．区間表現を用いる列挙法では，目標より多く候補が求められている（priorityが同じものが複数ある場合）が，ここでは，目標数だけを格納する．
        int num_candidates = 0;
        for(int t = 0; t < ivl->nt && num_candidates < target_num_candidates; t++) {
            interval *list = ivl->list + t * ivl->size; // 区間リスト（一本のlistをsize個ごとに区切ってそれぞれをスレッドで用いる）
            int lg = ivl->lg[t];                        // 区間数
            for(int a = 0; a < lg && num_candidates < target_num_candidates; a++) {
                for(int z = list[a].start; z < list[a].start + list[a].run && num_candidates < target_num_candidates; z++) {
                    int idx = som->bkt->idx[z];
                    candidates[num_candidates++].data_num = idx;
                    // candidates[num_candidates++].dist = unknown; // ここでは，未定のまま．
                }
            }
        }
        // フィルタリングで求めた個数が目標に達していないことは，まずないはず．でも，念のため，不足しているなら，無効の候補 idx として -1 を格納しておく．
        while(num_candidates < target_num_candidates) {
            candidates[num_candidates++].data_num = -1;
        }
    #else
        // 対象ユニットの全数走査で行う．
        // SOM の全ユニットに対して，スケッチを用いた非対称距離によって上位 target_num_candidates 個を選ぶ．
        // ただし，grid_stride >= 2 のときは，間引いたユニットから選ぶ．
        // 検索対象のユニット数がNUM_K_FOR_BMUのときは，全部が候補になる（priority計算は無駄だけれど，そのままにする．
        static kNN_buffer *knn = NULL;
        if(knn == NULL || knn->k != target_num_candidates) {
            if(knn != NULL) free_kNN_buffer(knn);
            knn = new_kNN_buffer(target_num_candidates);
        }
        select_bmu_candidates(knn, &qs, som, grid_stride);
        int num_k = target_num_candidates;
        if(knn->num < num_k) num_k = knn->num;

        // 求めた候補を candidates に格納．
        int num_candidates = 0;
        for(num_candidates = 0; num_candidates < num_k; num_candidates++) {
            candidates[num_candidates] = knn->buff[num_candidates];
        }
        // フィルタリングで求めた個数が目標に達していないことは，まずないはず．でも，念のため，不足しているなら，無効の候補 idx として -1 を格納しておく．
        while(num_candidates < target_num_candidates) {
            candidates[num_candidates++].data_num = -1;
        }
    #endif
    clock_gettime(CLOCK_METHOD, &tp2);
    #ifdef ENABLE_STATS
    STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
    #endif

    /*
    // 念のため，候補に重複がないかをチェック
    for(int c = 0; c < num_candidates - 1; c++) {
        int idx = candidates[c].data_num;
        if(idx < 0) continue;
        for(int d = c + 1; d < num_candidates; d++) {
            if(idx == candidates[d].data_num) {
                fprintf(stderr, "duplicate seed! candidates[%d].data_num = candidates[%d].data_num = %d\n", c, d, idx); getchar();
            }
        }
    }
    */

    // スケッチフィルタリングで求めたBMU候補内に真のBMUが含まれているかどうかを調べる．
    #if defined(ENABLE_STATS)
        // true_bmu_grid.x = -1 --> dummy，正答率は調べない．
        if(true_bmu.grid.x  >= 0) {
            int within_steps = 0;
            for(int z = 0; z < target_num_candidates; z++) {
                int idx = candidates[z].data_num;
                if(idx < 0) continue;
                int x = IDX_TO_X(som->grid_x, idx);
                int y = IDX_TO_Y(som->grid_x, idx);
                if(torus_L1(x, y, true_bmu.grid.x, true_bmu.grid.y, som->grid_x, som->grid_y) <= refinement_steps) {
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

/*
static float float_distance(const vec_t v1, const vec_t v2, int dim) {
    float dist = 0;
#if SOM_DIST_METHOD == DIST_L2
    for (int i = 0; i < dim; i++) {
        float diff = v1[i] - v2[i];
        dist += diff * diff; // BMU探索では sqrt は不要
    }
#elif SOM_DIST_METHOD == DIST_L1
    for (int i = 0; i < dim; i++) {
        float diff = v1[i] - v2[i];
        dist += (diff >= 0 ? diff : -diff);
    }
#endif
//#ifdef ENABLE_STATS
//if(STATS_RECORD.enable_distance_computation_count) STATS_RECORD.distance_computation_count++;
//#endif
    return dist;
}
*/

// candidates に格納されている num_candidates 個の候補から，実距離によって上位（距離が近いもの）を num_seeds 個選ぶ．
void select_seed_candidates(const som_t *som, ftr_element_type *input, answer_type candidates[], int num_candidates, int num_seeds) {
    // num_candidates はそれほど多くない．num_seedsは多くても10程度．kNN_buffer は使用しない．
    // 並列に処理してもいいかもしれない．
// fprintf(stderr, "select_seed_candidates: num_candidates = %d, num_seeds = %d\n", num_candiadtes, num_seeds); getchar();
    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #endif
    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for
    #endif
    for(int i = 0; i < num_candidates; i++) {
        if(candidates[i].data_num < 0) {
            candidates[i].dist = UINT_MAX;
        } else {
//            candidates[i].dist = distance(som->weight[candidates[i].data_num], input, FTR_DIM);
            candidates[i].dist = DISTANCE_FOR_SOM(som->weight[candidates[i].data_num], input, FTR_DIM);
        }
    }
    quick_sort_answer(candidates, 0, num_candidates - 1);
    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_seed_selection += e_time(&tp1, &tp2);
    #endif
}

/*
// candidates に格納されている候補から，実距離によって上位（距離が近いもの）を選ぶ．
void select_seed_candidates(const som_t *som, ftr_element_type *input, answer_type candidates[], int num_candiadtes, int num_seeds) {
    // num_candidates はそれほど多くない．num_seedsは多くても10程度．kNN_buffer は使用しない．
    // 並列に処理してもいいかもしれない．
    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #endif

    vec_t temp;
    for(int j = 0; j < FTR_DIM; j++) temp[j] = input[j];

    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for
    #endif
    for(int i = 0; i < num_candiadtes; i++) {
        if(candidates[i].data_num < 0) {
            candidates[i].dist = UINT_MAX;
        } else {
            candidates[i].dist = float_distance(som->weight[candidates[i].data_num], temp, FTR_DIM);
        }
    }
//    quick_sort_answer(candidates, 0, num_candiadtes - 1);
    quick_select_k_answer(candidates, 0, num_candiadtes, num_seeds);
    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_seed_selection += e_time(&tp1, &tp2);
    #endif
}
*/
// SOM 学習時（som_train_v2 の main から呼び出される）は，重みベクトルが double などで表現されているものを用いる．
// MAPIING 時には，重みベクトルは uint8 で表現されているものを用いる．
// いずれの場合も，重みベクトルは vec_t 型に統一されているので，問題ないはず．
// Multi thread と single-thread 共通
// GRID-STRIDE法を用いるときは，grid_stride >= 2 とすること．
bmu_result_t select_bmu_by_sketch(
    const som_t *som, ftr_element_type *input, pivot_type *pivot, 
    int grid_stride, int num_candidates, int num_seed_candidates, int refinement_steps
) 
{
    #ifdef ENABLE_STATS
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    #endif

    bmu_result_t true_bmu = { .grid = {.x = 0, .y = 0}, .qe = 0 };
    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
        #ifndef INPUT_BMU_FILE
            #ifdef USE_GS_SR
            true_bmu = select_bmu(som, input, 5, 6, 3);
            #else
            true_bmu = select_bmu_naive(som, input);
            #endif
        #else
            true_bmu = pre_true_bmu;
        #endif
    #endif
    // スケッチフィルタリングで num_candidates 個の候補を求める．
    static answer_type *candidates = NULL;
    static int candidates_size = 0;
    if(candidates == NULL || candidates_size < num_candidates) {
        if(candidates != NULL) FREE(candidates, sizeof(answer_type) * candidates_size);
        candidates = MALLOC(sizeof(answer_type) * num_candidates);
        candidates_size = num_candidates;
    }
    select_candidates_by_sketch_filtering(som, input, pivot, grid_stride, num_candidates, candidates, refinement_steps, true_bmu);

    #ifndef REFINE_AT_SKETCH_FILTERING
    // 実距離によって，上位 num_seed_candidates 個を選ぶ．
    static int f1 = 1;
    if(f1) {
        fprintf(stderr, "select_seed_candidates: g = %d, k = %d, n = %d, s = %d\n", grid_stride, num_candidates, num_seed_candidates, refinement_steps);
        f1=0;
    }
    if(grid_stride <= -2) {
        // このときは，candidatesにはベクトル距離がはいっているので，ソートするだけで上位をSEEDとして選択する．
//        quick_sort_answer(candidates, 0, num_candidates - 1);
        insertion_sort_answer(candidates, num_candidates);
    } else {
        select_seed_candidates(som, input, candidates, num_candidates, num_seed_candidates);
    }
    #else
    // この部分の実装は意味不明？ (たぶん，スケッチの非対称距離で局所探索を行いたかったのかも)(いずれにしても，ちゃんと動きそうにない)
    for(int k = 0; k < num_seed_candidates; k++) {
        candidates[k].dist = DISTANCE_FOR_SOM(som->weight[candidates[k].data_num], input, FTR_DIM);
    }
    insertion_sort_answer(candidates, num_candidates);
    #endif

    // SEED候補の周辺を精査する．ただし，grid_stride = 1 のときは，slide_refinement は行わない．
    bmu_result_t bmu, second_bmu;
    if(grid_stride == 1) {
        static int fst = 1;
        if(fst) { fprintf(stderr, "grid_stride = 1: ==> SKIP slide refinement.\n"); /* getchar(); */ }
        fst = 0;
        int bmu_x, bmu_y;
        bmu_x = IDX_TO_X(som->grid_x, candidates[0].data_num);
        bmu_y = IDX_TO_Y(som->grid_x, candidates[0].data_num);
        distance_t min_dist = candidates[0].dist;
        bmu = (bmu_result_t){ (grid_t){ .x = bmu_x, .y = bmu_y }, .qe = min_dist };
        #ifdef MEASURE_TE
        int second_x = IDX_TO_X(som->grid_x, candidates[1].data_num);
        int second_y = IDX_TO_Y(som->grid_x, candidates[1].data_num);
        second_bmu = (bmu_result_t){ (grid_t){ .x = second_x, .y = second_y }, .qe = candidates[1].dist };
        #endif
    } else {
        bmu = select_bmu_by_slide_refinement(som, input, candidates, num_seed_candidates, refinement_steps, &second_bmu);
    }
    int bmu_x = bmu.grid.x, bmu_y = bmu.grid.y;
    distance_t min_dist = bmu.qe;
//  #ifdef MEASURE_TE
//  int second_x = second_bmu.grid.x, second_y = second_bmu.grid.y;
//  #endif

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
        update_te_stats(som->grid_y, som->grid_x, &bmu, &second_bmu);
/*          if (second_x >= 0) {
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
*/
        #endif
    #endif

    #ifdef ENABLE_STATS
    clock_gettime(CLOCK_METHOD, &tp2);
    STATS_RECORD.cost_bmu += e_time(&tp1, &tp2);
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

#define PRE_Q
            if(pivot != NULL) {
                if(x % GRID_STRIDE_EFFECTIVE == 0 && y % GRID_STRIDE_EFFECTIVE == 0) { 
                    // スケッチを更新する．（weightの変化が微小で，uint8 の重みとして変化していないかもしれないが，さほどコストは大きくないので，更新?）
                    #if SOM_DATA_TYPE == DATA_DOUBLE
                    sketch_type sk = data_to_sketch_double(WEIGHT_OF(som, y, x), pivot);
                    #elif SOM_DATA_TYPE == DATA_FLOAT
                    #ifdef PRE_Q
                    ftr_element_type qo[FTR_DIM];
                    for(int i = 0; i < FTR_DIM; i++) {
                        qo[i] = (int)WEIGHT_OF(som, y, x)[i];
                    }
                    sketch_type sk = data_to_sketch(qo, pivot);
                    #else
                    sketch_type sk = data_to_sketch_float(WEIGHT_OF(som, y, x), pivot);
                    #endif
                    #elif SOM_DATA_TYPE == DATA_UINT8
                    sketch_type sk = data_to_sketch(WEIGHT_OF(som, y, x), pivot);
                    #endif
                    #ifdef ENABLE_STATS
                    STATS_RECORD.sketch_computation_count++;
                    #endif
                    if(sk != SKETCH_OF(som, y, x)) {
                        SKETCH_OF(som, y, x) = sk;
                        #ifdef ENABLE_STATS
                        STATS_RECORD.num_updated_sketches++;
                        #endif
                    }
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

//  n 個の整数（0, 1, ... , n - 1) から m 個を乱択するためのシャッフル
// 使い方：
// 1. 準備
//    n 個の整数（0, 1, ... , n - 1) が入った配列を用意する．（arrayとする）
// 2. shuffle(array, n, m)で array の要素をシャッフルする．
// 3. array[0], array[1], ... , array[m - 1] が求める整数
void shuffle(int a[], int n, int m)
{
	int i, r, t;
	if(n > m) {
		for(i = 0; i < m; i++) {
			//	a[0], ... , a[i], ... , a[r + i], ... , a[n - 1] 
			r = random() % (n - i); 
			t = a[i];
			a[i] = a[r + i];
			a[r + i] = t;
		}
	}
//	qsort(a, m, sizeof(int), comp_int);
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
    SOMStage schedule,		    // 学習スケジュール（エポック数，初期学習率，初期シグマ）
    int grid_stride,            // GRID-STRIDE法のSTRIDE
    int num_candidates,         // スケッチフィルタリングで求める候補数
    int num_seed_candidates,    // SEED候補数
    int refinement_steps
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
            if(GRID_STRIDE_EFFECTIVE < -1) {
                bmu = select_bmu_by_shrinking_grid_stride(som, input, sample_idx, - grid_stride, 
                    num_seed_candidates, refinement_steps, pivot, num_candidates);
            } else if(pivot != NULL) {
                bmu = select_bmu_by_sketch(som, input, pivot, grid_stride, num_candidates, num_seed_candidates, refinement_steps);
            } else {
                bmu = select_bmu(som, input, grid_stride, num_seed_candidates, refinement_steps);
            }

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
}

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

//    #if defined(ENABLE_STATS) && defined(REPORT_ANN_BMU) 
//        static int first = 1;
//    #endif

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
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, NUM_SORTS, NUM_AROUND, candidates);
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
//                if(first) { fprintf(stderr, "REPORT_ANN_BMU: using select_bmu_naive by map_data_batch_using_graycode_sort\n"); first = 0; }
                #ifdef USE_GS_SR
                true_bmu = select_bmu(som, input_vec[i], 5, 6, 3);
                #else
                true_bmu[i] = select_bmu_naive(som, input_vec[i]);
                #endif
//                int within_steps = 0;
                for(int c = 0; c < CANDIDATES_BUFFER_SIZE; c++) {
                    int id = candidates[i][c].data_num;
                    if(id < 0) continue;
                    int x = IDX_TO_X(W, id), y = IDX_TO_Y(W, id);
                    if(torus_L1(x, y, true_bmu[i].grid.x, true_bmu[i].grid.y, W, H) <= REFINEMENT_STEPS_EFFECTIVE) {
//                        within_steps = 1;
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
        fprintf(stderr, "map done %10d\r", done);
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

// som にデータセットをバッチ形式でマップする．
// フィルタリングは，スケッチを Graycode 順にソートしたものを用いるヒルベルト森（風）の手法を用いる．
// som: SOM（ユニットの ケッチは前もって求めておくこと）
// ds: 入力データセット
// pivot: ここでは，入力のスケッチを求めてGraycodeソートを用いるので，必須
// bmu_idx (出力): データのbmuのidx（グリッド位置idx）の配列
void map_dataset(som_t *som, struct_dataset *ds, pivot_type *pivot, int bmu_idx[], int batch_size, 
    int grid_stride, int refinement_steps, int num_candidates_by_graycode_filtering, int num_seed_candidates, int num_sorts, int num_around
) 
{
    int num_input = ds->num_data;
    if(pivot == NULL) { fprintf(stderr, "map_dataset requires pivot."); exit(1); }
    if(som->sketch == NULL) { fprintf(stderr, "map_dataset requires sketches of SOM units."); exit(1); }
    const int H = som->grid_y, W = som->grid_x;
    static int fc = 1;
    if(fc) { fprintf(stderr, "map_dataset: batch size = %d\n", batch_size);  fc = 0; }

    struct timespec total_tp1, total_tp2;
    clock_gettime(CLOCK_METHOD, &total_tp1);

    // フィルタリングで求めた候補から SLIDE-REFINEMENT の種として選択するための kNN_buffer を batch_size 個準備する．
	kNN_buffer **knn = MALLOC(sizeof(kNN_buffer *) * batch_size);
	for(int b = 0; b < batch_size; b++) knn[b] = new_kNN_buffer(num_seed_candidates);

    // ヒルベルト森（風）のフィルタリングで候補を選択するために用いるバッファを batch_size 個準備する．
    #ifndef NUM_SORTS
    #define NUM_SORTS 20
    #endif
    #ifndef NUM_AROUND
    #define NUM_AROUND 8
    #endif

    // バッチ内で各入力に対するBMU候補を格納する配列
    int candidates_buffer_size = 2 * num_around * num_sorts;
    static answer_type **candidates = NULL;
    if(candidates == NULL) {
        candidates = MALLOC(sizeof(answer_type *) * batch_size);
        for(int i = 0; i < batch_size; i++) {
            candidates[i] = MALLOC(sizeof(answer_type) * candidates_buffer_size);
        }
    }
    // batch_bmu_candidates に渡すユニットのスケッチのGraycode用配列を準備
    int num_units = ((H + grid_stride - 1) / grid_stride) * ((W + grid_stride - 1) / grid_stride) ;
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * num_units);
    int chk_num_units = 0;
    for(int y = 0; y < H; y += grid_stride) {
        for(int x = 0; x < W; x += grid_stride) {
            int id = IDX_OF_Y_X(W, y, x);
            graycode_of_units[chk_num_units++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }
    if(chk_num_units != num_units) { fprintf(stderr, "chk_num_units (%d) != num_units (%d)\n", chk_num_units, num_units); exit(1); }
    // batch_bmu_candidates で用いる入力スケッチのGraycode用配列を準備（内容は，バッチ処理内で設定する）
    graycode_with_id_t *graycode_of_inputs = MALLOC(sizeof(graycode_with_id_t) * batch_size);
    for(int i = 0; i < batch_size; i++) {
        graycode_of_inputs[i].is_unit = 0;
    }

    #if defined(_OPENMP) && NUM_THREADS > 1
    int nt = NUM_THREADS;
    #else
    int nt = 1;
    #endif

    // バッチ処理内でそれぞれの入力に対する bmu を準備する．
    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * batch_size);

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
	// 入力をbatch_size毎にまとめてSOMにマップする（bmuを選択する）
	int done = 0; // Mapが完了した入力数
	while(done < num_input) {
		// バッチ用の入力データを準備する．
        clock_gettime(CLOCK_METHOD, &tp1);
        clock_gettime(CLOCK_METHOD, &tp3);
		int batch_size_effective = done + batch_size < num_input ? batch_size : num_input - done;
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
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, num_sorts, num_around, candidates);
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
            for(int c = 0; c < candidates_buffer_size; c++) {
                int id = candidates[i][c].data_num;
                // 無効候補（id < 0）と重複を除去（この後の quick_select_k_answer で除外されるように .dist に最大値を記入）
                if(id < 0) { candidates[i][c].dist = UINT_MAX; continue; }
                if(IS_VISITED(vtbl, id)) { candidates[i][c].data_num = -1; candidates[i][c].dist = UINT_MAX; continue; }
                SET_VISITED(vtbl, id); // 訪問済み
                dist_type d = priority(som->sketch[id], &qs);
                candidates[i][c].dist = d;
            }
            // 上位 num_candidates_by_graycode_filtering 個を確定するために quick_select する．
            quick_select_k_answer(candidates[i], 0, candidates_buffer_size - 1, num_candidates_by_graycode_filtering);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_pre_selection[t] += e_time(&local_tp1, &local_tp2);
            // 【Priorityによる事前選択】Pre-Selection 完了

            // 【準決勝】Semi-Final【Priorityによる事前選択】で候補になったユニットについて，入力との距離を求めて，
            // それぞれの入力に対して，距離が短いもの num_seed_candidates 個の候補を選ぶ．（この候補に対して，SLIDE_REFINEMENT により精密化する） 
            // 【要確認】ここでは，num_candidates_by_graycode_filtering は，100～1000程度で，num_seed_candidates は，5～20 程度であるので，kNN_buffer は使わない方が速くなるかもしれない．
            //          たとえば，候補の配列 candidates をそのまま使用して，dist に記録されている priority をベクトル距離で上書きして，ソートして選択する． 
            clock_gettime(CLOCK_METHOD, &local_tp1);
            // ここでは，実際の距離で選考するので，上の priority による選考時の訪問情報をクリアする．
            CLEAR_VISITED(vtbl);
            // kNN_buffer を空にして準備する．
            make_empty_kNN_buffer(knn[i]);
            // 候補になっている入力との距離を調べて，kNN_buffer に push して，上位を選択する．
            for(int c = 0; c < num_candidates_by_graycode_filtering; c++) {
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

            // 【決勝】各入力に対して Semi-Final で選んだ num_seed_candidates 個の候補に対して，
            // その周辺 refinement_steps を調べて，最終候補を決定する．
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
                const int steps = refinement_steps;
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
//	FREE(input_vec, sizeof(vec_t) * batch_size); 

//    for(int i = 0; i < batch_size; i++) {
//        free_bmu_candidate_buffer(candidates[i]);
//    }

    // スケッチフィルタリングでtop-kを選択するために用いるバッファ
	for(int b = 0; b < batch_size; b++) free_kNN_buffer(knn[b]);
    FREE(knn, sizeof(kNN_buffer *) * batch_size);

    // バッチ処理内でそれぞれの入力に対する bmu（と true_bmu）．
    FREE(bmu, sizeof(bmu_result_t) * batch_size);

    // batch_bmu_candidates に渡すユニットおよび入力のスケッチのGraycode用配列を準備
    FREE(graycode_of_units, sizeof(graycode_with_id_t) * num_units);
    FREE(graycode_of_inputs, sizeof(graycode_with_id_t) * batch_size);

}

// som にデータセットをバッチ形式でマップする．
// データセットのデータはファイルから読み込む．
// フィルタリングは，スケッチを Graycode 順にソートしたものを用いるヒルベルト森（風）の手法を用いる．
// som: SOM（ユニットの ケッチは前もって求めておくこと）
// ds: 入力データセット
// pivot: ここでは，入力のスケッチを求めてGraycodeソートを用いるので，必須
// bmu_idx (出力): データのbmuのidx（グリッド位置idx）の配列
void map_dataset_from_ftr_file(som_t *som, int num_ftr_files, char *dataset_ftr_filename[], pivot_type *pivot, int bmu_idx[], int grid_stride, int refinement_steps) 
{
    fprintf(stderr, "open ftr files at map_dataset_from_ftr_file (filename = %s, num_files = %d)", dataset_ftr_filename[0], num_ftr_files);
    #if defined(_OPENMP) && NUM_THREADS > 1
    int nt = NUM_THREADS;
    #else
    int nt = 1;
    #endif
	struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, BATCH_SIZE); // block_size = BATCH_SIZE とする．
    int num_input = mf->num_data;
    fprintf(stderr, " OK. \nnum_input = %d, block_size = %d\n", num_input, mf->block_size);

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
    static int fc2 = 1;
    if(fc2) {
        fprintf(stderr, "CANDIDATE_BUFFER_SIZE = %d, NUM_AROUND = %d, NUM_SORTS = %d\n", CANDIDATES_BUFFER_SIZE, NUM_AROUND, NUM_SORTS);
//        fprintf(stderr, "Hit <ENter> to continue: ");
//        getchar();
        fc2 = 0;
    }    
    static answer_type *candidates[BATCH_SIZE] = {NULL};
    if(candidates[0] == NULL) {
        for(int i = 0; i < BATCH_SIZE; i++) {
            candidates[i] = MALLOC(sizeof(answer_type) * CANDIDATES_BUFFER_SIZE);
        }
    }
    // batch_bmu_candidates に渡すユニットのスケッチのGraycode用配列を準備
    int num_units = ((H + grid_stride - 1) / grid_stride) * ((W + grid_stride - 1) / grid_stride) ;
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * num_units);
    int chk_num_units = 0;
    for(int y = 0; y < H; y += grid_stride) {
        for(int x = 0; x < W; x += grid_stride) {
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

    // バッチ処理内でそれぞれの入力に対する bmu を受け取るための配列とバッチ内での入力の配列を準備する．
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
		int batch_size_effective = (done + BATCH_SIZE) < num_input ? BATCH_SIZE : (num_input - done);

        fprintf(stderr, "done = %d, batch_size_effective = %d\n", done, batch_size_effective);
        // BATCH_SIZE 個の入力を読込む（直列に）
		for(int i = 0; i < batch_size_effective; i++) {
            struct_ftr_id *ftr_id = get_next_ftr_id_from_multi_ftr(mf, data_num, done + i, num_input);
            input[i] = ftr_id->ftr;
		}
        fprintf(stderr, "prepare input OK\n");

        // 入力のスケッチを求める
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for
        #endif
		for(int i = 0; i < batch_size_effective; i++) {
            graycode_of_inputs[i].code = data_to_sketch(input[i], pivot);
// ここが，これでよいか？　あるいは，done + i かもしれない．
            graycode_of_inputs[i].id = i; // batch_bmu_candidates の中で，バッチ内での入力番号で bmu 候補を書き込む位置を計算しているので「i」が正解（だと思う）
//          graycode_of_inputs[i].id = done + i;
		}
        clock_gettime(CLOCK_METHOD, &tp2);
        cost_preparation_input += e_time(&tp1, &tp2);
        // 入力準備完了
        fprintf(stderr, "compute sketches of input OK\n");

		// ヒルベルト森風のフィルタリングで候補を選ぶ．
        clock_gettime(CLOCK_METHOD, &tp1);
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, NUM_SORTS, NUM_AROUND, candidates);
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
            // それぞれの入力に対して，距離が短いもの num_seed_candidates 個の候補を選ぶ．（この候補に対して，SLIDE_REFINEMENT により精密化する） 
            // 【要確認】ここでは，NUM_K_FOR_BMU は，100～1000程度で，num_seed_candidates は，5～20 程度であるので，kNN_buffer は使わない方が速くなるかもしれない．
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

            // 【決勝】各入力に対して Semi-Final で選んだ num_seed_candidates 個の候補に対して，
            // その周辺 refinement_steps を調べて，最終候補を決定する．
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
                const int steps = refinement_steps;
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

#endif

// データセットの Sketch を求める．
// データセットのデータはファイルから読み込む．
// pivot: 
// sketch (出力): データのsketchの配列．呼び出し元で割り当てておくこと
void make_sketch_of_dataset(struct_multi_ftr *mf, pivot_type *pivot, sketch_type sketch[]) {
//    #if defined(_OPENMP) && NUM_THREADS > 1
//    int nt = NUM_THREADS;
//    #else
//    int nt = 1;
//    #endif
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
//    width *= 2; height *= 2;
    width *= 1.2; height *= 1.2;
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

// ファイルから weight を読み込む。
// Weight が割り当てられていなければ割り当てる。
// Weight が割り当てられていれば、大きさが合えばそのまま使い、
// サイズが異なれば割り当て直す。
// 保存形式は常に uint8 とする。
void load_som_weight(const char *filename, som_t *som) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", filename);
        exit(1);
    }

    int W, H, dim;
    if (fread(&W, sizeof(int), 1, fp) != 1) exit(1);
    if (fread(&H, sizeof(int), 1, fp) != 1) exit(1);
    if (fread(&dim, sizeof(int), 1, fp) != 1) exit(1);

    if (dim != FTR_DIM) {
        fprintf(stderr,
                "invalid som file: grid_x = %d, grid_y = %d, "
                "dim = %d, FTR_DIM = %d\n",
                W, H, dim, FTR_DIM);
        exit(1);
    }

    if (som->weight == NULL) {
        som->grid_x = W;
        som->grid_y = H;
        fprintf(stderr, "new_som_weight: H = %d, W = %d\n", H, W);
        new_som_weight(som);
    }
    else if (som->grid_x != W || som->grid_y != H) {
        free_som_weight(som);
        som->grid_x = W;
        som->grid_y = H;
        new_som_weight(som);
    }

    // 1行分の uint8 データを読み込むバッファ
    unsigned char *buf = MALLOC((size_t)W * FTR_DIM);

    for (int y = 0; y < H; y++) {
        size_t n = (size_t)W * FTR_DIM;

        if (fread(buf, sizeof(unsigned char), n, fp) != n) {
            fprintf(stderr, "failed to read SOM weights at row %d\n", y);
            exit(1);
        }

        // uint8 から som_data_t へ変換
        som_data_t *dst = (som_data_t *)som->weight[y * W];

        for (size_t i = 0; i < n; i++) {
            dst[i] = (som_data_t)buf[i];
        }
    }

    free(buf);

    fprintf(stderr, "load som OK: grid_x = %d, grid_y = %d\n",
            som->grid_x, som->grid_y);

    fclose(fp);
}

/*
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
*/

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

//    const vec_t *w, weights array
//    int y1, int x1, grid position
//    int y2, int x2, ''
//    int W           grid_x
// L2　distance between units (x1, y1) and (x2, y2) 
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

// arr は Gray code 順にソート済み
// n_total = arr の要素数
// candidates[i_input][*] に BMU 候補 id を格納
// sort_num 本目のソートから候補を選んでいるので，candidates に格納する位置をそれに合わせて調整して，マルチスレッドに対応
// arr の中の is_unit == 0，つまり，入力に対して，その前後のユニットをそれぞれ num_around 個をその入力の bmu 候補として抽出する． 
void collect_bmu_candidates_from_sorted_gray_code(graycode_with_id_t *arr, int n, answer_type *candidates[], int sort_num, int num_around)
{
    int max_candidates = 2 * num_around;
    int unit_buff[max_candidates];
    for(int i = 0; i < max_candidates; i++) unit_buff[i] = -1;

    for(int i = 0; i < n; i++) {
        if(arr[i].is_unit) {
            // バッファ全体を左にシフトして最新ユニットIDを追加
            for(int j = 0; j < max_candidates - 1;j++)
                unit_buff[j] = unit_buff[j + 1];
            unit_buff[max_candidates - 1] = arr[i].id;
        } else {
            // 入力の場合は現在のバッファをコピー
            answer_type *c = candidates[arr[i].id] + sort_num * max_candidates;
            for(int j = 0; j < max_candidates; j++) {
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
                          int width, int num_mappings, int num_around,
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
        collect_bmu_candidates_from_sorted_gray_code(arr, total, candidates, m, num_around);
    }
}

work_for_bmu_selection_using_graycode_sort *new_work_for_bmu_selection_using_graycode_sort(
    som_t *som, 
    pivot_type *pivot,
    int batch_size, 
    int grid_stride,
    int num_sorts, 
    int num_around, 
    int num_candidates_by_priority_selection,
    int num_seeds,
    int refinement_steps,
    int num_threads
)
{
    work_for_bmu_selection_using_graycode_sort *work = MALLOC(sizeof(work_for_bmu_selection_using_graycode_sort));
    work->som = som;
    work->pivot = pivot;
    work->batch_size = batch_size;
    work->grid_stride = grid_stride;
    work->num_sorts = num_sorts;
    work->num_around = num_around;
    work->num_candidates_by_priority_selection = num_candidates_by_priority_selection;
    work->num_seeds = num_seeds;
    work->refinement_steps = refinement_steps;
    work->num_threads = num_threads;

    // GIRD-STRIDE法で間引いたユニットの Graycode．入力の Graycode と混ぜてソートするときに用いる．
    work->num_stride_skipped_units = ((som->grid_y + grid_stride - 1)/grid_stride) * ((som->grid_x + grid_stride - 1)/grid_stride);
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * work->num_stride_skipped_units);
    int j = 0;
    for(int y = 0; y < som->grid_y; y += grid_stride) {
        for(int x = 0; x < som->grid_x; x += grid_stride) {
            int id = IDX_OF_Y_X(som->grid_x, y, x);
            graycode_of_units[j++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }
    work->graycode_of_units = graycode_of_units;

    // BMU 候補バッファ（Graycodeソートを用いたフィルタリングで求める候補を格納する配列）
    // Graycodeソートでマップする入力とSOMユニットの重みベクトルを並べて，入力の前後NUM_AROUND個のユニットをBMU候補として選ぶ．
    // GraycodeソートはNUM_SORTS本用いるので，各入力に対して選択する候補数 CANDIDATES_BUFFER_SIZE = 2 * NUM_AROUND * NUM_SORTS
    int num_candidate_by_graycode_filtering = 2 * num_around * num_sorts;
    answer_type **candidates = MALLOC(sizeof(answer_type *) * batch_size);
    for(int i = 0; i < batch_size; i++) {
        candidates[i] = MALLOC(sizeof(answer_type) * num_candidate_by_graycode_filtering);
    }
    work->candidates = candidates;
    work->num_candidates_by_graycode_filtering = num_candidate_by_graycode_filtering;

    // 入力の Graycode を格納する配列
    graycode_with_id_t *graycode_of_input = MALLOC(sizeof(graycode_with_id_t) * batch_size);
    for(int i = 0; i < batch_size; i++) graycode_of_input[i].is_unit = 0;
    work->graycode_of_input = graycode_of_input;

    // ユニットの重複訪問を避けるために訪問済みユニットを記録する
    visited_t **vtbl_pool = MALLOC(sizeof(visited_t*) * num_threads);
    for(int t = 0; t < num_threads; t++) vtbl_pool[t] = new_visited_table(som->grid_y * som->grid_x);
    work->vtbl_pool = vtbl_pool;

    return work;
}

// input のBMUをバッチ処理で求める．バッチサイズは，work->batch_size で指定する．
// 入力数がバッチサイズより大きいときは，この関数内で，バッチ処理を繰り返して，BMUを求める．
// 少ないときには，入力数をバッチサイズとして，複数回に分けて処理する．
// 結果を受け取る配列 bmu は，入力数分の大きさ以上とすること．
// 【手順】
// 1. batch_bmu_candidates で Graycode ソートを利用したヒルベルト森風のバッチ型フィルタリングで，間引きしたユニットから BMU 候補を選択する．
//      間引きしたユニット数は，work->num_stride_skipped_units
//      求めた候補数は， work->num_candidates_by_graycode_filtering（これは，最大数で num_sorts * 2 * num_around，これより少し少ないこともある）
//      ここでの選択基準は，スケッチをグレーコード順に並べたときの，入力の前後にあるユニットを選んでいるので，ハミング距離に相当する．
//      入力とスケッチとの非対称距離の prioriry で候補を選んで，Semi-Final での距離計算回数を減らす．
// 【確認事項】ただし，batch_bmu_candidates で求める候補数がさほど多くないのであれば，Pre-Selection は省いた方が良いかもしれない．
//      これまでの実験で使っているパラメータを見てみると，PUBMED23を用いたANN検索実験のために BMU-BUCKET を作成するときには，
//      NUM_SORTS = 150, NUM_AROUND = 20 としているので，work->num_candidates_by_graycode_filtering = 6000，
//      そこから選択する num_candidates_by_priority_selection = 300 となっているので，Pre-Selection を行う方が良いと思われる．
// 次の 2, 3 は，バッチの入力ごとの for ループを並列処理する．
// 2. Pre-Selection
//      work->num_candidates_by_graycode_filtering 個の候補をスケッチとの非対称距離によって，work->num_candidates_by_priority_selection 個の絞り込む．
// 3. Semi-Final
void select_bmu_using_graycode_sort(
    const som_t *som, 
    ftr_element_type *input[], const int num_input,
    work_for_bmu_selection_using_graycode_sort *work, bmu_result_t bmu[]
)
{
    int done = 0;
    while(done < num_input) {
        // 入力のスケッチを求める．
        int i = 0;
        for(i = 0; i < work->batch_size && done + i < num_input; i++){
            work->graycode_of_input[i].code = data_to_sketch(input[done + i], work->pivot);
            work->graycode_of_input[i].id = done + i;
        }
        int batch_size_effective = i;

        // フィルタリング（Graycodeソートを利用したヒルベルト森風のバッチ型BMU選択）
        batch_bmu_candidates(work->graycode_of_units, work->num_stride_skipped_units, work->graycode_of_input, batch_size_effective,
            PJT_DIM, work->num_sorts, work->num_around, work->candidates);

        // Pre-Selection + Semi-Final 並列化
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        #endif
        for(int i = 0; i < batch_size_effective; i++) {
            #if defined(_OPENMP) && NUM_THREADS > 1
            int t = omp_get_thread_num();
            #else
            int t = 0;
            #endif
            visited_t *vtbl = work->vtbl_pool[t];
            CLEAR_VISITED(vtbl);

            // Pre-Selection: priority を計算して，小さい順に候補を選ぶ．
            struct_query_sketch qs;
            query_type query = { .query_num = done + i, .ftr = input[done + i] };
            set_query_sketch(&qs, &query, work->pivot);
            for(int c = 0; c < work->num_candidates_by_graycode_filtering; c++){
                int id = work->candidates[i][c].data_num;
                if(id < 0 || IS_VISITED(vtbl, id)) { work->candidates[i][c].data_num = -1; work->candidates[i][c].dist = UINT_MAX; continue; }
                SET_VISITED(vtbl, id);
                work->candidates[i][c].dist = priority(som->sketch[id], &qs);
            }
            quick_select_k_answer(work->candidates[i], 0, work->num_candidates_by_graycode_filtering - 1, work->num_candidates_by_priority_selection);

            // Semi-Final: ベクトル距離によって num_seeds 個を選ぶ．この段階での bmu 候補を求めておく．
            // Semi-Finalでは，Pre-Selection で選んだ候補のベクトル距離を調べて，その中の最短距離のものを求めているので，すべて訪問済みする．
            CLEAR_VISITED(vtbl);
            distance_t min_dist = work->candidates[i][0].dist;
            int bmu_idx = work->candidates[i][0].data_num;
            for(int c = 0; c < work->num_candidates_by_priority_selection; c++) {
                int idx = work->candidates[i][c].data_num;
                SET_VISITED(vtbl, idx);
                distance_t d = DISTANCE_FOR_SOM(som->weight[idx], input[done + i], FTR_DIM);
                work->candidates[i][c].dist = d;
                if(d < min_dist) { min_dist = d; bmu_idx = idx; }
                else if(d == min_dist && idx < bmu_idx) { bmu_idx = idx; }
            }
            quick_select_k_answer(work->candidates[i], 0, work->num_candidates_by_priority_selection - 1, work->num_seeds);

            // BMU 決定（決勝）SEED候補の周囲を調べてより距離が近いものを探す．
            for(int c = 0; c < work->num_seeds; c++){
                int cx = IDX_TO_X(som->grid_x, work->candidates[i][c].data_num);
                int cy = IDX_TO_Y(som->grid_x, work->candidates[i][c].data_num);
                const int steps = work->refinement_steps;
                for(int dy = -steps; dy <= steps; dy++) {
                    int y = (cy + dy + som->grid_y) % som->grid_y;
                    for(int dx = -steps; dx <= steps; dx++) {
                        if(dy == 0 && dx == 0) continue;    // 範囲の中央は，SEED候補で訪問済み
                        int x = (cx + dx + som->grid_x) % som->grid_x;
                        int idx = IDX_OF_Y_X(som->grid_x, y, x);
                        if(IS_VISITED(vtbl, idx)) continue;
                        SET_VISITED(vtbl, idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som, y, x), input[done + i], FTR_DIM);
                        if(d < min_dist) { min_dist = d; bmu_idx = idx; }
                        else if(d == min_dist && idx < bmu_idx) { bmu_idx = idx; }
                    }
                }
            }
            bmu[done + i] = (bmu_result_t){ .grid = {.x = IDX_TO_X(som->grid_x, bmu_idx), .y = IDX_TO_Y(som->grid_x, bmu_idx) }, .qe = min_dist };
        }
        done += batch_size_effective;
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

void get_bmu_bkt_header(const char *filename, int *num_data, int *num_units) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", filename); exit(1); }

    if (fread(num_data, sizeof(int), 1, fp) != 1) { 
        fclose(fp);
        fprintf(stderr, "fread error (%s)\n", filename);
        exit(1); 
    }
    if (fread(num_units, sizeof(int), 1, fp) != 1) { 
        fclose(fp);
        fprintf(stderr, "fread error (%s)\n", filename);
        exit(1); 
    }
    fclose(fp);
}
#define BMU_ENTROPY
#ifndef BMU_ENTROPY
void stats_bmu_bkt(const int num_data, const int num_units, const int bkt[]) {
    int num_nonempty_buckets = 0;
    int sum = 0;
    double sum2 = 0;
    for(int u = 0; u < num_units; u++) {
        int num_data_in_bkt = bkt[u + 1] - bkt[u];
        if(num_data_in_bkt > 0) num_nonempty_buckets++;
        sum += num_data_in_bkt;
        sum2 += num_data_in_bkt * num_data_in_bkt;
    }
    if(sum != num_data) {
        printf("num_data (%d) != total data in bkt (%d)\n", num_data, sum);
    }
    double ave = (double)sum / num_units;
    double std = sqrt(sum2 / num_units - ave * ave);
    printf("average number of data in bucket = %.2lf, stdev = %.2lf\n", ave, std);
    ave = (double)sum / num_nonempty_buckets;
    std = sqrt(sum2 / num_nonempty_buckets - ave * ave);
    printf("number of non-empty bucket = %d, average number = %.2lf, stdev = %.2lf\n", num_nonempty_buckets, ave, std);
}
#else
void stats_bmu_bkt(const int num_data, const int num_units, const int bkt[]) {
    int num_nonempty_buckets = 0;
    int sum = 0;
    double sum2 = 0;

    double H = 0.0;  // エントロピー

    for(int u = 0; u < num_units; u++) {
        int num_data_in_bkt = bkt[u + 1] - bkt[u];

        if(num_data_in_bkt > 0) {
            num_nonempty_buckets++;

            // --- エントロピー ---
            double p = (double)num_data_in_bkt / num_data;
            H -= p * log(p);
        }

        sum += num_data_in_bkt;
        sum2 += (double)num_data_in_bkt * num_data_in_bkt;
    }

    if(sum != num_data) {
        printf("num_data (%d) != total data in bkt (%d)\n", num_data, sum);
    }

    double ave = (double)sum / num_units;
    double std = sqrt(sum2 / num_units - ave * ave);
    printf("average number of data in bucket = %.2lf, stdev = %.2lf\n", ave, std);

    ave = (double)sum / num_nonempty_buckets;
    std = sqrt(sum2 / num_nonempty_buckets - ave * ave);
    printf("number of non-empty bucket = %d, average number = %.2lf, stdev = %.2lf\n",
           num_nonempty_buckets, ave, std);

    // --- エントロピー関連 ---
    double H_norm = H / log((double)num_units);   // 正規化エントロピー
    double N_eff = exp(H);                        // 有効ユニット数

    printf("BMU entropy H = %.6f, normalized = %.6f, N_eff = %.2f (%.1lf%%)\n",
           H, H_norm, N_eff, 100.0 * N_eff / num_units);
}
#endif

void save_bmu(const char *filename, bmu_result_t bmu_buff[], int num_data, int w_min, int w_max, int mix_mode, int seed) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", filename); exit(1); }
    if (fwrite(&num_data, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(&w_min,    sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(&w_max,    sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(&mix_mode, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(&seed    , sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }
    if (fwrite(bmu_buff, sizeof(bmu_result_t), num_data, fp) != (size_t)num_data)  { fclose(fp); fprintf(stderr, "fwrite error %s\n", filename); exit(1); }

    fclose(fp);
}

void load_bmu(const char *filename, bmu_result_t bmu_buff[], int num_data, int w_min, int w_max, int mix_mode, int seed) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", filename); exit(1); }

    int file_num_data, file_w_min, file_w_max, file_mix_mode, file_seed;

    if (fread(&file_num_data, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fread error (%s)\n", filename); exit(1); }
    if (fread(&file_w_min,    sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fread error (%s)\n", filename); exit(1); }
    if (fread(&file_w_max,    sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fread error (%s)\n", filename); exit(1); }
    if (fread(&file_mix_mode, sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fread error (%s)\n", filename); exit(1); }
    if (fread(&file_seed,     sizeof(int), 1, fp) != 1) { fclose(fp); fprintf(stderr, "fread error (%s)\n", filename); exit(1); }

    // 互換性チェック
    if (file_num_data != num_data || file_w_min != w_min || file_w_max != w_max || file_mix_mode != mix_mode || file_seed != seed) { 
        fclose(fp);
        fprintf(stderr, "Error: bmu file incompatible (file: number of data = %d, expected: number of data = %d)\n", file_num_data, num_data);
        fprintf(stderr, "Error: bmu file incompatible (file: w_min = %d, w_max = %d, expected: w_mix = %d, w_max = %d)\n", file_w_min, file_w_max, w_min, w_max);
        fprintf(stderr, "Error: bmu file incompatible (file: mix_mode = %d, seed = %d, expected: mix_mode = %d, seed = %d)\n", file_mix_mode, file_seed, mix_mode, seed);
        exit(1); 
    }

    // メモリ確保は呼び出し元で行うこと
    if (fread(bmu_buff, sizeof(bmu_result_t), num_data, fp) != (size_t)num_data) {
        fclose(fp); 
        fprintf(stderr, "cannot fread bmu_idx_sorted (%s)\n", filename);
        exit(1); 
    }
    fclose(fp);
}

void update_te_stats(const int H, const int W, const bmu_result_t *bmu, const bmu_result_t *second_bmu) {
    int bmu_x = bmu->grid.x, bmu_y = bmu->grid.y;
    int second_x = second_bmu->grid.x, second_y = second_bmu->grid.y;
    int dx = abs(bmu_x - second_x);
    dx = dx < (W - dx) ? dx : (W - dx);

    int dy = abs(bmu_y - second_y);
    dy = dy < (H - dy) ? dy : (H - dy);

    #ifdef MEASURE_TE
    int grid_dist = dx > dy ? dx : dy;

    STATS_RECORD.te_total++;
    STATS_RECORD.te_dist_sum += grid_dist;
    if(grid_dist > STATS_RECORD.te_dist_max) STATS_RECORD.te_dist_max = grid_dist;
    if(grid_dist <= MAX_TE_DIST) STATS_RECORD.te_dist_hist[grid_dist]++;
    else STATS_RECORD.te_dist_overflow++;
    if(grid_dist != 1) STATS_RECORD.te_errors++;
    #endif
}
