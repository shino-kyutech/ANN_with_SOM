// som 関係のマクロ，データ型，関数プロトタイプ
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <stdatomic.h>
#include "parm.h"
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
typedef double som_data_t, distance_t;
#define DIST_MAX DBL_MAX
#elif SOM_DATA_TYPE == DATA_FLOAT
typedef float som_data_t;
typedef double distance_t;
#define DIST_MAX DBL_MAX
#elif SOM_DATA_TYPE == DATA_UINT8
#ifndef MNIST
typedef ftr_element_type som_data_t;
#else
typedef unsigned char som_data_t;
#endif
typedef int distance_t;
#define DIST_MAX INT_MAX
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
#elif GRID_STRIDE < 0
    #define GRID_STRIDE_EFFECTIVE GRID_STRIDE
#elif GRID_STRIDE <= 1
    #define GRID_STRIDE_EFFECTIVE 1
#else
    #define GRID_STRIDE_EFFECTIVE GRID_STRIDE
#endif

#ifndef NUM_SEED_CANDIDATES
    // 間引いて粗い検索をして最終選考に残す候補数
    #define NUM_SEED_CANDIDATES 4
#endif

//#define MIN_REFINEMENT_STEPS ((GRID_STRIDE_EFFECTIVE + 1) / 2)
#define MIN_REFINEMENT_STEPS 1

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
//    #ifdef MNIST
//    int label_count[10];    // BMU として選択した入力のラベルカウンター
//    int unknown_count;      // 未知ラベルカウンター 
//    #endif
//    double sum_qe;          // QE の合計
//    double sum2_qe;         // QE の2乗和
typedef struct {
    grid_t grid;            // ノードの格子座標（現状では不要だが，将来のため）
    int selected;           // BMU として選択された回数
    int num_updated;        // 学習時に更新された回数（実際には学習率が小さくて移動していなくても）
    #ifdef MNIST
    int label_count[10];    // BMU として選択した入力のラベルカウンター
    int unknown_count;      // 未知ラベルカウンター 
    #endif
    double sum_qe;          // QE の合計
    double sum2_qe;         // QE の2乗和
} som_info_t;

//    int grid_x;         // SOM の大きさ（幅）
//    int grid_y;         // （高さ）
//    vec_t *weight;      // 重みベクトル．grid_y * grid_x の大きさで，2次元配列（風）に使用する．
//    sketch_type *sketch; // ユニットのスケッチ（使用しないときはNULL）
//    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
//    struct_bucket *bkt;
//    struct_que_c2_n *que;
//    #endif
//    som_info_t *info;   // SOM 情報
//  SOM構造体定義（学習時のみ，som_data_t は double または float にすること）
typedef struct {
    int grid_x;         // SOM の大きさ（幅）
    int grid_y;         // （高さ）
    vec_t *weight;      // 重みベクトル．grid_y * grid_x の大きさで，2次元配列（風）に使用する．
    sketch_type *sketch; // ユニットのスケッチ（使用しないときはNULL）
    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
    struct_bucket *bkt;
    struct_que_c2_n *que;
    #endif
    som_info_t *info;   // SOM 情報
} som_t;

//    int epochs;     // 学習するエポック数
//    int num_inputs; // 各エポックでの入力数
//    double eta0;    // 初期学習率
//    double sigma0;  // 初期近傍幅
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

#ifdef ENABLE_STATS
#define DISTANCE_FOR_SOM(v1, v2, dim) (STATS_RECORD.enable_distance_computation_count ? atomic_fetch_add(&STATS_RECORD.distance_computation_count, 1) : 0, distance(v1, v2, dim))
#else
#define DISTANCE_FOR_SOM(v1, v2, dim) distance(v1, v2, dim)
#endif

#ifdef INPUT_BMU_FILE
extern bmu_result_t pre_true_bmu;
#endif

distance_t distance(const vec_t v1, const ftr_element_type *v2, int dim);
double ea_distance(const vec_t v1, const ftr_element_type *v2, double limit, int dim);
bmu_result_t select_bmu_naive(const som_t *som, ftr_element_type *input);
bmu_result_t select_bmu(const som_t *som, ftr_element_type *input, int grid_stride, int num_seed_candidates, int refinement_steps);
bmu_result_t select_bmu_by_shrinking_grid_stride(
	const som_t *som, ftr_element_type *input, int input_num, 
	int grid_stride, int num_seed_candidates, int refinement_steps, 
    pivot_type *pivot, int num_k);
bmu_result_t select_bmu_by_slide_refinement(
    const som_t *som, const ftr_element_type *input, 
    const answer_type candidates[], const int num_seed_candidates, 
    int refinement_steps, bmu_result_t *second_bmu
);
void refine_seeds(const som_t *som, const ftr_element_type *input, answer_type candidates[], const int num_seed_candidates, int refinement_steps);
#ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
struct_bucket *new_bucket_for_som(som_t *som, int grid_stride);
#endif
void select_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, const som_t *som, int grid_stride);
void select_candidates_by_sketch_filtering(
    const som_t *som, ftr_element_type *input, const pivot_type *pivot, 
    int grid_stride, int num_candidates, answer_type candidates[], 
    int refinement_steps, bmu_result_t true_bmu);
void select_seed_candidates(const som_t *som, ftr_element_type *input, answer_type candidates[], int num_candidates, int num_seed_candidates);
bmu_result_t select_bmu_by_sketch(
    const som_t *som, ftr_element_type *input, pivot_type *pivot, 
    int grid_stride, int num_candiadtes, int num_seed_candidates, int refinement_steps
);
void expand_som(som_t *som);
void update_neighbors(som_t *som, grid_t bmu, ftr_element_type *input, double eta, double sigma, pivot_type *pivot);

void shuffle(int a[], int n, int m);

void shuffle_weights(som_t *som);

void som_train(
    som_t *som,					// SOM構造体（ユニット重みを含む）
    work_for_mixing_data *work,	// 学習データ生成の作業域
    rng_t *rng_state,            // 乱数 state
    pivot_type *pivot,			// スケッチのピボット
    SOMStage schedule,		    // 学習スケジュール（エポック数，初期学習率，初期シグマ）
    int grid_stride,            // GRID-STRIDE法のSTRIDE
    int num_candidates,         // スケッチフィルタリングで求める候補数
    int num_seed_candidates,    // SEED候補数
    int refinement_steps
);

//    sketch_type code;     // 30ビットスケッチの graycode
//    int id;               // 元のID（ユニット番号 or 入力番号）
//    char is_unit;         // true = SOMユニット, false = 入力
typedef struct {
    sketch_type code;     // 30ビットスケッチの graycode
    int id;               // 元のID（ユニット番号 or 入力番号）
    char is_unit;         // true = SOMユニット, false = 入力
} graycode_with_id_t;

typedef struct {
unsigned long long *bittbl;
int size;
} visited_t;

//  som_t *som;
//  pivot_type *pivot;
//  int batch_size;
//  int grid_stride;
//  int refinement_steps;
//  int num_sorts;
//  int num_around;
//  int num_seeds;
//  int num_stride_skipped_units;
//  int candidate_buffer_size;
//  kNN_buffer **knn;
//  answer_type **candidates;
//  graycode_with_id_t *graycode_of_units;
//  graycode_with_id_t *graycode_of_input;
//  visited_t **vtbl_pool;
typedef struct {
    som_t *som;
    pivot_type *pivot;
    int batch_size;                             // 一括処理する入力数
    int grid_stride;                            // 最初にSOMのユニットを間引く間隔
    int num_stride_skipped_units;               // 間引き後のユニット数
    int num_sorts;                              // Graycodeフィルタリングで使用するGraycodeソートの本数
    int num_around;                             // 各Graycodeソートから入力の前後いくつを候補にするかを指定．
    int num_candidates_by_graycode_filtering;   // Graycodeフィルタリングで求める候補数
    int num_candidates_by_priority_selection;   // Graycodeフィルタリングで求めた候補からスケッチフィルタリングで絞り込む候補数
    int num_seeds;                              // スケッチフィルタリングで求めた候補に対して，ベクトル距離によって選択するSEED候補数
    int refinement_steps;                       // SEED候補の周辺を精査するときの範囲（SEED候補の上下左右の範囲）
    int num_threads;                            // スレッド数
    answer_type **candidates;
    graycode_with_id_t *graycode_of_units;
    graycode_with_id_t *graycode_of_input;
    visited_t **vtbl_pool;
} work_for_bmu_selection_using_graycode_sort;

sketch_type sketch_to_graycode(sketch_type sketch, int width, const unsigned char index_order[]);
void shuffle_index_order(unsigned char index_order[], int width, int seed);
int cmp_graycode_with_id_t(const void *a, const void *b);
void collect_bmu_candidates_from_sorted_gray_code(graycode_with_id_t *arr, int n, answer_type *candidates[], int sort_num, int num_around);
void batch_bmu_candidates(graycode_with_id_t *units, int num_units,
                          graycode_with_id_t *inputs, int num_inputs,
                          int width, int num_mappings, int num_around,
                          answer_type *candidates[]);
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
);

// input のBMUをバッチ処理で求める．バッチサイズは，work->batch_size で指定する．
// 入力数がバッチサイズより大きいときは，この関数内で，バッチ処理を繰り返して，BMUを求める．
// 少ないときには，入力数をバッチサイズとして，複数回に分けて処理する．
// 結果を受け取る配列 bmu は，入力数分の大きさ以上とすること．
void select_bmu_using_graycode_sort(
    const som_t *som, 
    ftr_element_type *input[], const int num_input,
    work_for_bmu_selection_using_graycode_sort *work, bmu_result_t bmu[]
);

// som に入力データをバッチ形式でマップする．
// som: SOM
// work: 入力を受け取るための作業域（合成データを作る）
// num_input: 入力データ総数
// pivot: スケッチフィルタリングを用いるときのピボット．使わないときは NULL
void map_data_batch(som_t *som, work_for_mixing_data *w, int num_input, pivot_type *pivot);
void map_data_batch_using_graycode_sort(som_t *som, work_for_mixing_data *work, int num_input, pivot_type *pivot);
void map_dataset(som_t *som, struct_dataset *ds, pivot_type *pivot, int bmu_idx[], int batch_size, 
    int grid_stride, int refinement_steps, int num_candidates_by_graycode_filtering, int num_seed_candidates, int num_sorts, int num_around
);
void map_dataset_from_ftr_file(som_t *som, int num_ftr_files, char *ftr_filename[], pivot_type *pivot, int bmu_idx[], int grid_stride, int refinement_steps);
void make_sketch_of_dataset(struct_multi_ftr *mf, pivot_type *pivot, sketch_type sketch[]);
void save_sketch(char *sketch_file, sketch_type sketch[], int num_data);
void load_sketch(char *sketch_file, sketch_type sketch[], int expected_num_data);
void reset_stats(SOMStage schedule, int grid_x, int grid_y);
void print_stats(void);
#ifdef MNIST
void save_label_map_ppm(const char *filename, const int *label, int width, int height);
#endif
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
    int num_updated_units;                  // 学習時に更新されたユニット数，スケッチ数
    long long num_updated_sketches;         // 学習時に更新されたユニット数，スケッチ数
    double sum_qe, sum2_qe;                 // input と bmu の距離と2乗の総和（平均と標準偏差を求めるため）
    int num_live_units;                     // live ユニット数（総ユニット数からこれを引けば，dead ユニット数が求められる．
    int enable_distance_computation_count;  // これが 1 のときに，距離計算回数をカウントする．
    atomic_size_t distance_computation_count;         // 距離計算回数
    long long priority_computation_count;   // Priority（スケッチによる射影距離）計算回数
    long long sketch_computation_count;     // スケッチを計算した回数
    int true_bmu_correctly_selected_by_sketch;   // sketch filteringで真のbmuが選ばれた回数（8近傍補正前）
    int true_bmu_selected_within_refinement_steps_by_sketch;   // sketch filteringで真のbmuが REFINEMENT_STEPS 以内に選ばれた回数
    int true_bmu_correctly_selected;             // 真のbmuが選ばれた回数（補正後も含む）
    double cost_bmu, cost_filtering, cost_priority, cost_update;    // bmu 選択コスト，フィルタリングコスト，priority コスト，update コスト
    double cost_seed_selection, cost_slide_refinement;
    double cost_set_query; // query_sketch 作成コスト
    double cost_1st; // 多段GS法における第1段のコスト
    double cost_gs_subsampling; 
    double cost_top_k_selection;
    double cost_dist_1st_stage;
    double cost_ms_refinement;
    long long num_visited_units_at_slide_refinement; 
    #ifdef MEASURE_TE
    #define MAX_TE_DIST 128
    int te_errors;
    long long te_total;                 /* TE計測回数 */
    long long te_dist_sum;              /* 距離合計（平均用） */
    long long te_dist_max;              /* 最大距離 */
    long long te_dist_hist[MAX_TE_DIST + 1];
    long long te_dist_overflow;         /* MAX_TE_DIST超え */
    #endif

    long long num_visited_8;
    long long num_improved_8;
    long long num_tie_updated_8;

    int grid_stride;
    int num_k;
    int num_seed_candidates;
    int refinement_steps;

    #ifdef INDIVISUAL_COST
    #ifndef NUM_TEST
    #define NUM_TEST 10000;
    #endif
    double trial_cost_bmu[NUM_TEST]; 
    double trial_cost_1st[NUM_TEST]; // 多段GS法の第1段目のコスト
    double trial_cost_top_k_selection[NUM_TEST];
    double trial_cost_dist_1st_stage[NUM_TEST];
    double trial_cost_ms_refinement[NUM_TEST];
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
void print_unit_length_stats(som_t *som);

void print_bmu_histogram_bar(som_t *som, int bins);

visited_t *new_visited_table(int size);
void free_visited_table(visited_t *vtbl);

#define CLEAR_VISITED(tbl) (memset(tbl->bittbl, 0, WORD_SIZE * NUM_WORDS(tbl->size)))
#define SET_VISITED(tbl, idx) (write_bit_expanded(idx, 1, tbl->bittbl))
#define IS_VISITED(tbl, idx) (bit_check_expanded(tbl->bittbl, idx))

void quick_partial_sort(graycode_with_id_t arr[], int i, int j);
void radix_sort_graycode(graycode_with_id_t arr[], int n);

void build_bmu_bkt(const int *bmu_idx, int num_data, int num_units, int *bmu_idx_sorted, int *bkt);
void save_bmu_bkt(const char *filename, int num_data, int num_units, const int *bmu_idx_sorted, const int *bkt);
void load_bmu_bkt(const char *filename, int expected_num_data, int expected_num_units, int *bmu_idx_sorted, int *bkt);
void get_bmu_bkt_header(const char *filename, int *num_data, int *num_units);
void stats_bmu_bkt(const int num_data, const int num_units, const int bkt[]);

void save_bmu(const char *filename, bmu_result_t bmu_buff[], int num_data, int w_min, int w_max, int mix_mode, int seed);
void load_bmu(const char *filename, bmu_result_t bmu_buff[], int num_data, int w_min, int w_max, int mix_mode, int seed);

void update_te_stats(const int H, const int W, const bmu_result_t *bmu, const bmu_result_t *second_bmu);
