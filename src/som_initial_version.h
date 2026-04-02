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

#if REFINEMENT_STEPS < MIN_REFINEMENT_STEPS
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
#define WEIGHT_OF(som,y,x) ((som)->weight[IDX_OF_Y_X((som)->grid_x,y,x)])

typedef som_data_t vec_t[FTR_DIM];
typedef unsigned char compact_vec_t[FTR_DIM];

//  ノード定義（学習時のみ）（som_data_t は double が default）
typedef struct {
    int grid_x;     // SOM の大きさ（幅）
    int grid_y;     // （高さ）
    vec_t *weight; // 重みベクトル．grid_y * grid_x の大きさで，2次元配列（風）に使用する．
} som_t;

// コンパクト版（ftr_element_type = uint8（MNISTの場合））ノード定義
// 学習済み SOM を保存するときに用いる．
// テストデータでマップを作るときもこれを使用する．
typedef struct {
    int grid_x;
    int grid_y;
    compact_vec_t *weight;
} compact_som_t;

typedef struct {
    grid_t grid;            // ノードの格子座標（現状では不要だが，将来のため）
    int selected;           // BMU として選択された回数
    int label_count[10];    // BMU として選択した入力のラベルカウンター
    int unknown_count;      // 未知ラベルカウンター 
    double sum_qe;          // QE の合計
    double sum2_qe;         // QE の2乗和
} som_info_t;

// 距離関数（非対称，v1 は som_data_t で double や float，v2 は ftr_ele,ent_type で unsigned char）
// （注意）スケッチやSMAPで使用する距離関数（dist_L1, dist_L2）とは別
// Compact_Node を使うときの距離関数は，スケッチ用のもの（dist_L1, dist_L2 など）を使うこと．
//typedef struct {
//    int epochs;     // このサイズで学習するエポック数
//    double eta0;    // 初期学習率
//    double sigma0;  // 初期近傍幅
//} SOMStage;


// 関数プロトタイプ
som_t *new_som(int size_x, int size_y);
void free_som(som_t *som);
som_info_t *new_som_info(int grid_x, int grid_y);
void reset_som_info(som_info_t *som_info, int grid_x, int grid_y);
void free_som_info(som_info_t *som_info, int grid_x, int grid_y);
compact_som_t *new_compact_som(int size_x, int size_y);
void free_compact_som(compact_som_t *compact_som);
void copy_som_to_compact_som(som_t *som, compact_som_t *compact_som);
double distance(const vec_t v1, const compact_vec_t v2, int dim);
double ea_distance(const vec_t v1, const compact_vec_t v2, double limit, int dim);
double distance_uint8(const compact_vec_t v1, const compact_vec_t v2, int dim);
double ea_distance_uint8(const compact_vec_t v1, const compact_vec_t v2, double limit, int dim);
/*
double distance(const som_data_t *v1, const ftr_element_type *v2, int dim);
double ea_distance(const som_data_t *v1, const ftr_element_type *v2, double limit, int dim);
double distance_uint8(const unsigned char *v1, const ftr_element_type *v2, int dim);
double ea_distance_uint8(const unsigned char *v1, const ftr_element_type *v2, double limit, int dim);
*/
void init_som(struct_dataset *ds, som_t *som);
bmu_result_t select_bmu(som_t *som, ftr_element_type *input);
bmu_result_t select_bmu_compact(compact_som_t *compact_som, ftr_element_type *input);
#ifdef PIVOT_FILE
// PIVOT_FILEが定義されているときは，スケッチのpriorityを用いたフィルタリングによる ANN-BMU 選択を行う．
typedef struct {
    sketch_type *sketch;
    int size_x, size_y;
} sketch_of_som;

// sketch_of_som の [y][x] に相当する相当する sketch を表すマクロ
#define SKETCH_OF_SOM(sos,y,x) (sos->sketch[(y) * (sos->size_x) + (x)])
//#ifdef USE_UINT8_SOM
//#define DATA_TO_SKETCH(sketch,pivot)
// 【廃止】sketch_of_som の [y][x] に相当する相当する配列添え字を表すマクロとその逆に y と x を取り出すマクロ（sosに限らず使える汎用を使うこと）
// #define IDX_OF_SKETCH_OF_SOM(sos,y,x) ((y) * (sos->size_x) + (x))
// #define IDX_TO_Y(sos,idx) ((idx) / sos->size_x)
// #define IDX_TO_X(sos,idx) ((idx) % sos->size_x)
sketch_of_som *new_sketch_of_som(int size_y, int size_x);
void free_sketch_of_som(sketch_of_som *sos);
void select_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, sketch_of_som *sos);
#ifdef GRID_STRIDE
void select_even_bmu_candidates(kNN_buffer *knn, struct_query_sketch *qs, sketch_of_som *sos);
#endif
bmu_result_t select_bmu_by_sketch(som_t *precise_som, compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pv, ftr_element_type *input);
bmu_result_t select_bmu_by_sketch_using_precise_som(som_t *precise_som, compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pv, ftr_element_type *input);
//grid_t select_bmu_sketch_v2(compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pv, ftr_element_type *input, int visited[][MAX_GRID_X], double dist_table[][MAX_GRID_X]);
//grid_t select_bmu_sketch_v3(compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pv, ftr_element_type *input);
bmu_result_t refine_bmu_compact(bmu_result_t current, som_t *precise_som, compact_som_t *compact_som, ftr_element_type *input);
//grid_t refine_bmu_compact_v2(double *dist, grid_t current, compact_som_t *compact_som, ftr_element_type *input, int visited[][MAX_GRID_X], double disy_table[][MAX_GRID_X]);
//grid_t refine_bmu_compact_v3(double *dist, grid_t current, compact_som_t *compact_som, ftr_element_type *input, char visited[]);
void modify_som_and_compact_som(som_t *som, compact_som_t *compact_som, sketch_of_som *sos, pivot_type *pivot, grid_t bmu, ftr_element_type *input, double eta, double sigma);
#endif
som_t *expand_som(som_t *som);
void modify_som(som_t *som, grid_t bmu, ftr_element_type *input, double eta, double sigma);
void save_label_map_ppm(const char *filename, const int *label, int width, int height);
void save_som(const char *filename, const som_t *som);
som_t *load_som(const char *filename);
void save_compact_som(const char *filename, const compact_som_t *som);
compact_som_t *load_compact_som(const char *filename);
void save_som_info(const char *filename, const som_info_t *som_info, int grid_x, int grid_y);
som_info_t *load_som_info(const char *filename, int grid_x, int grid_y);
void reset_bmu_selected(som_t *som, compact_som_t *compact_som);
void reset_som_info_selected(som_info_t *som_info, int size_x, int size_y);
void print_som_info_selected(som_info_t *som_info, int size_x, int size_y);

// 実行時統計用
#ifdef ENABLE_STATS
extern int num_modified_units, num_modified_sketches;   // 学習時に更新されたユニット数，スケッチ数
extern double sum_qe, sum2_qe;                          // input と bmu の距離と2乗の総和（平均と標準偏差を求めるため）
extern double sum_qe_compact, sum2_qe_compact;          // compact_som 用
extern double sum_qe_sketch, sum2_qe_sketch;            // sketch による ANN_BMU 用
extern int count_dead_units;                            // dead ユニット数
extern int distance_computation_count;                  // 距離計算回数
extern int enable_distance_count;                       // 距離計算回数をカウントするかどうかのフラグ
#endif
#ifdef REPORT_ANN_BMU
extern int bmu_correctly_selected_by_sketch;        // sketch filteringで正しいbmuが選ばれた回数（8近傍補正前）
extern int bmu_correctly_selected;                  // 正しいbmuが選ばれた回数（補正後も含む）
extern int true_bmu_correctly_selected_by_sketch;   // sketch filteringで真のbmuが選ばれた回数（8近傍補正前）
extern int true_bmu_correctly_selected;             // 真のbmuが選ばれた回数（補正後も含む）
extern int bmu_refined;                             // 8近傍補正で改良された回数（補正しても，正解でない場合も含む）
extern int bmu_exp, bmu_exp2;                       // bmu検索回数．8近傍展開回数とその2乗の合計（平均と標準偏差を求めるため）
#endif
