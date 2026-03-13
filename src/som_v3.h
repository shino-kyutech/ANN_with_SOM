// som 関係のマクロ，データ型，関数プロトタイプ
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "e_time.h"
#include "sketch.h"
#include <float.h>

/*============================
  マクロ設定
==============================*/
#ifndef MAX_GRID_X
#define MAX_GRID_X 200
#endif
#ifndef MAX_GRID_Y
#define MAX_GRID_Y 200
#endif

// データ型切替
#define DATA_DOUBLE 0
#define DATA_FLOAT  1
#define DATA_UINT8  2

#ifndef SOM_DATA_TYPE
#define SOM_DATA_TYPE DATA_DOUBLE
#endif

#if SOM_DATA_TYPE == DATA_DOUBLE
typedef double som_data_t;
#elif SOM_DATA_TYPE == DATA_FLOAT
typedef float som_data_t;
#elif SOM_DATA_TYPE == DATA_UINT8
typedef uint8_t som_data_t;
#else
#error "Unknown SOM_DATA_TYPE"
#endif

// 距離関数切替
#define DIST_L2 0
#define DIST_L1 1
#ifndef SOM_DIST_METHOD
#define SOM_DIST_METHOD DIST_L2
#endif

// 初期化方法切替
#define INIT_RANDOM   0
#define INIT_FROM_DATA 1
#ifndef SOM_INIT_METHOD
#define SOM_INIT_METHOD INIT_FROM_DATA
#endif

#ifndef GRID_STRIDE
    #define GRID_STRIDE_EFFECTIVE 1
#elif GRID_STRIDE <= 1
    #define GRID_STRIDE_EFFECTIVE 1
#else
    #define GRID_STRIDE_EFFECTIVE GRID_STRIDE
#endif

#ifndef NUM_SEED_CANDIDATES
    // 間引いて粗い検索をして最終選考に残す候補数
    #define NUM_SEED_CANDIDATES 4
#endif

#define MIN_REFINEMENT_STEPS ((GRID_STRIDE_EFFECTIVE + 1) / 2)

#if REFINEMENT_STEPS == 0
    #define REFINEMENT_STEPS_EFFECTIVE 0
#elif REFINEMENT_STEPS < MIN_REFINEMENT_STEPS
    #define REFINEMENT_STEPS_EFFECTIVE MIN_REFINEMENT_STEPS
#else
    #define REFINEMENT_STEPS_EFFECTIVE REFINEMENT_STEPS
#endif

// グリッド
typedef struct {
    int x, y;
} grid_t;

// BMU 選択関数の返り値
typedef struct {
    grid_t grid;    // BMU の格子座標
    double qe;      // QE（入力と重みベクトルの距離）（実際には，距離の2乗のまま）
} bmu_result_t;

// 1次元配列を二次元に使うときの添え字計算用マクロ
#define IDX_OF_Y_X(size_x,y,x) ((y) * (size_x) + (x))
#define IDX_TO_Y(size_x,idx) ((idx) / (size_x))
#define IDX_TO_X(size_x,idx) ((idx) % (size_x))

// som や compact_som の重みベクトル（実際は先頭アドレス）を表すマクロ
//#define WEIGHT_OF(som,y,x) ((som)->weight[IDX_OF_Y_X((som)->grid_x,y,x)])
#define SKETCH_OF(som,y,x) (som->sketch[(y) * (som->grid_x) + (x)])
#define WEIGHT_OF(som,y,x) (som->weight[(y) * (som->grid_x) + (x)])
#define INFO_OF(som,y,x) (som->info[(y) * (som->grid_x) + (x)])

typedef som_data_t vec_t[FTR_DIM];
typedef unsigned char compact_som_data_t, compact_vec_t[FTR_DIM];

//    grid_t grid;            // ノードの格子座標（現状では不要だが，将来のため）
//    int selected;           // BMU として選択された回数
//    int num_updated;        // 学習時に更新された回数（実際には学習率が小さくて移動していなくても）
//    int label_count[10];    // BMU として選択した入力のラベルカウンター
//    int unknown_count;      // 未知ラベルカウンター 
//    double sum_qe;          // QE の合計
//    double sum2_qe;         // QE の2乗和
typedef struct {
    grid_t grid;            // ノードの格子座標（現状では不要だが，将来のため）
    int selected;           // BMU として選択された回数
    int num_updated;        // 学習時に更新された回数（実際には学習率が小さくて移動していなくても）
    int label_count[10];    // BMU として選択した入力のラベルカウンター
    int unknown_count;      // 未知ラベルカウンター 
    double sum_qe;          // QE の合計
    double sum2_qe;         // QE の2乗和
} som_info_t;

//  ノード定義（学習時のみ）（som_data_t は double が default）
typedef struct {
    int grid_x;         // SOM の大きさ（幅）
    int grid_y;         // （高さ）
    vec_t *weight;      // 重みベクトル．grid_y * grid_x の大きさで，2次元配列（風）に使用する．
    sketch_type *sketch; // ユニットのスケッチ（使用しないときはNULL）
    som_info_t *info;   // SOM 情報
} som_t;

typedef struct {
    int epochs;     // 学習するエポック数
    int num_inputs; // 各エポックでの入力数
    double eta0;    // 初期学習率
    double sigma0;  // 初期近傍幅
} SOMStage;

// 関数プロトタイプ

void print_som_info(som_t *som);
som_t *new_som(int size_x, int size_y);
void new_som_weight(som_t *som);
void free_som_weight(som_t *som);
void new_som_info(som_t *som);
void free_som_info(som_t *som);
void init_som(struct_dataset *ds, som_t *som);
void free_som(som_t *som);
void reset_som_info(som_t *som);

void copy_vec_to_uint8(ftr_element_type *u, vec_t v);
double distance(const vec_t v1, const ftr_element_type *v2, int dim);
double ea_distance(const vec_t v1, const ftr_element_type *v2, double limit, int dim);
bmu_result_t select_bmu_naive(som_t *som, ftr_element_type *input);
bmu_result_t select_bmu(som_t *som, ftr_element_type *input);
void select_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, som_t *som);
bmu_result_t select_bmu_by_sketch(som_t *som, ftr_element_type *input, pivot_type *pivot);
void expand_som(som_t *som);
void update_neighbors(som_t *som, grid_t bmu, ftr_element_type *input, double eta, double sigma, pivot_type *pivot);

void shuffle_weights(som_t *som);

void som_train(
    som_t *som,					// SOM構造体（ユニット重みを含む）
    work_for_mixing_data *work,	// 学習データ生成の作業域
    rng_t *rng_state,            // 乱数 state
    pivot_type *pivot,			// スケッチのピボット
    SOMStage schedule		// 学習スケジュール（エポック数，初期学習率，初期シグマ）
//    learning_stats *log_stats 	// ログ出力先（QE, BMU, 死んだユニットなど）
);
void reset_stats(SOMStage schedule, int grid_x, int grid_y);
void print_stats(void);
void save_label_map_ppm(const char *filename, const int *label, int width, int height);
void save_bmu_freq_map_ppm(const char *filename, const som_t *som);
void save_som_weight(const char *filename, const som_t *som);
void load_som_weight(const char *filename, som_t *som);
//void save_compact_som(const char *filename, const compact_som_t *compact_som);
//void save_som_as_compact_som(const char *filename, const som_t *som);
//compact_som_t *load_compact_som(const char *filename);
void save_som_info(const char *filename, const som_t *som);
void load_som_info(const char *filename, som_t *som);
void reset_bmu_selected(som_t *som);
void reset_som_info_selected(som_info_t *som_info, int size_x, int size_y);
void print_som_info_selected(som_info_t *som_info, int size_x, int size_y);

// 実行時統計用
//  SOMStage schedule;                      // スケジュール（エポック数，入力数，初期学習率，初期シグマ）
//  int num_units;                          // 総ユニット数（grid_x * grid_y）
//  int num_updated_units;                 // 学習時に更新されたユニット数，スケッチ数
//  int num_updated_sketches;              // 学習時に更新されたユニット数，スケッチ数
//  double sum_qe, sum2_qe;                 // input と bmu の距離と2乗の総和（平均と標準偏差を求めるため）
//  int num_live_units;                   // dead ユニット数
//  int enable_distance_computation_count;  // これが 1 のときに，距離計算回数をカウントする．
//  int distance_computation_count;         // 距離計算回数
//  int true_bmu_correctly_selected_by_sketch; // sketch filteringで真のbmuが選ばれた回数（8近傍補正前）
//  int true_bmu_correctly_selected;         // 真のbmuが選ばれた回数（補正後も含む）
//  double cost_bmu, cost_update;    // bmu 選択コスト，update コスト
typedef struct {
    SOMStage schedule;                      // スケジュール（エポック数，入力数，初期学習率，初期シグマ）
    int num_units;                          // 総ユニット数（grid_x * grid_y）
    int num_updated_units;                 // 学習時に更新されたユニット数，スケッチ数
    int num_updated_sketches;              // 学習時に更新されたユニット数，スケッチ数
    double sum_qe, sum2_qe;                 // input と bmu の距離と2乗の総和（平均と標準偏差を求めるため）
    int num_live_units;                     // live ユニット数（総ユニット数からこれを引けば，dead ユニット数が求められる．
    int enable_distance_computation_count;  // これが 1 のときに，距離計算回数をカウントする．
    long long distance_computation_count;         // 距離計算回数
    int true_bmu_correctly_selected_by_sketch;   // sketch filteringで真のbmuが選ばれた回数（8近傍補正前）
    int true_bmu_correctly_selected;             // 真のbmuが選ばれた回数（補正後も含む）
    double cost_bmu, cost_filtering, cost_update;    // bmu 選択コスト，update コスト
    #ifdef MEASURE_TE
    #define MAX_TE_DIST 128
    int te_errors;
    long long te_total;                 /* TE計測回数 */
    long long te_dist_sum;              /* 距離合計（平均用） */
    long long te_dist_max;              /* 最大距離 */
    long long te_dist_hist[MAX_TE_DIST + 1];
    long long te_dist_overflow;         /* MAX_TE_DIST超え */
    #endif
} learning_stats;

#ifdef ENABLE_STATS
extern learning_stats STATS_RECORD;
#endif

// Map の滑らかさ等を見るための関数
typedef struct {
    double mean;
    double stddev;
    double min;
    double max;
    double cv;
    size_t count_over_2sigma;
    size_t total;
} Stats;

double L2_distance(const vec_t *w, int y1, int x1, int y2, int x2, int W);
Stats compute_neighbor_stats(const vec_t *w, int H, int W);
void print_neighbor_stats(Stats *s);

void print_bmu_histogram_bar(som_t *som, int bins);
