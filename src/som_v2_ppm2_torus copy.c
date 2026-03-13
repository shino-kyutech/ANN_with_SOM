// v2_ppm2_torus: トーラスに対応させる．
// v2_ppm2: ?
// v2_ppm: マップをppm画像で出力する．
// v2: 可変に合わせたスケジュール

// v1: 可変（ほぼ倍倍と大きくする）マップサイズ
// GRID_X => MAX_GRID_X 最大横軸サイズ
// GRID_Y => MAX_GRID_Y 最大縦軸サイズ
// 現在のマップサイズは，大域変数 grid_x, gdir_y で表す．
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "e_time.h"

/*============================
  マクロ設定
==============================*/
#ifndef MAX_GRID_X
#define MAX_GRID_X 10
#endif
#ifndef MAX_GRID_Y
#define MAX_GRID_Y 10
#endif
// #define FTR_DIM 784          // MNIST 28x28
// 訓練例数
#ifndef NUM_SAMPLES 
#define NUM_SAMPLES 1000
#endif
// テストデータ数
#ifndef NUM_TEST
#define NUM_TEST 1000
#endif

// データ型切替
#define DATA_DOUBLE 0
#define DATA_UINT8  1
#ifndef SOM_DATA_TYPE
#define SOM_DATA_TYPE DATA_DOUBLE
//#define SOM_DATA_TYPE DATA_UINT8
#endif

#if SOM_DATA_TYPE == DATA_DOUBLE
typedef double som_data_t;
#elif SOM_DATA_TYPE == DATA_UINT8
typedef uint8_t som_data_t;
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

/*============================
  ノード定義
==============================*/
typedef struct {
    som_data_t weight[FTR_DIM];
    int x;
    int y;
    int selected;
    int label_count[10];
} Node;
#if SOM_DATA_TYPE == DATA_DOUBLE
//  コンパクト（ftr_element_type = uint8（MNISTの場合））ノード定義
typedef struct {
    unsigned char weight[FTR_DIM];
    int x;
    int y;
    int selected;
    int label_count[10];
} Compact_Node;
#endif

/*============================
  グローバル変数
==============================*/
// SOM 本体
Node som[MAX_GRID_Y][MAX_GRID_X];
#if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
// 学習済み SOM with uint8 weights
Compact_Node compact_som[MAX_GRID_Y][MAX_GRID_X];
#endif 
int grid_x, grid_y;

#define EARLY_ABORT
/*============================
  距離関数（非対称，v1 は som_data_t で double や float，v2 は ftr_ele,ent_type で unsigned char）
==============================*/
#ifdef EARLY_ABORT
double ea_distance(const som_data_t *v1, const ftr_element_type *v2, double limit, int dim) {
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
    return dist;
}
#endif

double distance(const som_data_t *v1, const ftr_element_type *v2, int dim) {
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
    return dist;
}

#if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
#ifdef EARLY_ABORT
double ea_distance_uint8(const unsigned char *v1, const ftr_element_type *v2, double limit, int dim) {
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
    return dist;
}
#endif

double distance_uint8(const unsigned char *v1, const ftr_element_type *v2, int dim) {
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
    return dist;
}
#endif

/*============================
  グリッド距離（ユークリッド）
==============================*/
#ifndef TOROIDAL_SOM
static inline double grid_distance(int x1, int y1, int x2, int y2) {
    double dx = (double)(x1 - x2);
    double dy = (double)(y1 - y2);
    return sqrt(dx*dx + dy*dy);
}
#else
static inline int torus_dist_1d(int a, int b, int size)
{
    int d = abs(a - b);
    return (d < size - d) ? d : (size - d);
}
static inline double grid_distance(int x1, int y1, int x2, int y2) {
    int dx = torus_dist_1d(x1, x2, grid_x);
    int dy = torus_dist_1d(y1, y2, grid_y);
    return sqrt((double)(dx*dx + dy*dy));
}
#endif

/*============================
  SOM初期化
==============================*/
void init_som(struct_dataset *ds, int num_samples) {
    // srandom((unsigned int)time(NULL));
    srandom((unsigned int)SEED);
    for (int y = 0; y < grid_y; y++) {
        for (int x = 0; x < grid_x; x++) {
            som[y][x].x = x;
            som[y][x].y = y;
            som[y][x].selected = 0;
            for(int i = 0; i < 10; i++) {
                som[y][x].label_count[i] = 0;
            }

#if SOM_INIT_METHOD == INIT_RANDOM
            for (int i = 0; i < FTR_DIM; i++) {
                som[y][x].weight[i] = (som_data_t)(random() % 256);
            }
#elif SOM_INIT_METHOD == INIT_FROM_DATA
            int idx = random() % ds->num_data;
            for (int i = 0; i < FTR_DIM; i++) {
                som[y][x].weight[i] = (som_data_t)ds->ftr_id[idx].ftr[i];
            }
#endif
        }
    }
}

typedef struct {
    int x, y;
} grid_t;

double cost_bmu = 0, total_cost_bmu = 0;
int count_bmu = 0;

#if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
grid_t select_bmu_uint8(ftr_element_type *input) {
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);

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
        for (int y = 0; y < grid_y; y++) {
            for (int x = 0; x < grid_x; x++) {
                #ifdef EARLY_ABORT
                double d = ea_distance_uint8(compact_som[y][x].weight, input, local_min_dist, FTR_DIM);
                #else
                double d = distance_uint8(compact_som[y][x].weight, input, FTR_DIM);
                #endif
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
    for (int y = 0; y < grid_y; y++) {
        for (int x = 0; x < grid_x; x++) {
            #ifdef EARLY_ABORT
            double d = ea_distance_uint8(som[y][x].weight, input, min_dist, FTR_DIM);
            #else
            double d = distance_uint8(som[y][x].weight, input, FTR_DIM);
            #endif
            if (d < min_dist) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
    #endif

    clock_gettime(CLOCK_METHOD, &tp2);
    cost_bmu += e_time(&tp1, &tp2);
    count_bmu++;

    return (grid_t){bmu_x, bmu_y};
}
#endif
// --- BMU探索（全数探索） ---
grid_t select_bmu(ftr_element_type *input) {
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);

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
        for (int y = 0; y < grid_y; y++) {
            for (int x = 0; x < grid_x; x++) {
                #ifdef EARLY_ABORT
                double d = ea_distance(som[y][x].weight, input, local_min_dist, FTR_DIM);
                #else
                double d = distance(som[y][x].weight, input, FTR_DIM);
                #endif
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
    for (int y = 0; y < grid_y; y++) {
        for (int x = 0; x < grid_x; x++) {
            #ifdef EARLY_ABORT
            double d = ea_distance(som[y][x].weight, input, min_dist, FTR_DIM);
            #else
            double d = distance(som[y][x].weight, input, FTR_DIM);
            #endif
            if (d < min_dist) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
    #endif

    clock_gettime(CLOCK_METHOD, &tp2);
    cost_bmu += e_time(&tp1, &tp2);
    count_bmu++;

    return (grid_t){bmu_x, bmu_y};
}

// --- SOM の
// --- SOM のサイズ変更 grid_ = 2 * grid_ - 1 
void expand_som(void) {
    for(int x = grid_x -1; x >= 0; x--) {
        for(int y = grid_y - 1; y >= 0; y--) {
            som[2 * y][2 * x] = som[y][x];
            som[2 * y][2 * x].y = 2 * y;
            som[2 * y][2 * x].x = 2 * x;
        }
    }
    fprintf(stderr, "expand 1st stage OK\n");
    // 横補間 (2y, 2x+1)
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x - 1; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                som[2 * y][2 * x + 1].weight[i] = (som[2 * y][2 * x].weight[i] + som[2 * y][2 * x + 2].weight[i]) * 0.5;
            }
            som[2 * y][2 * x + 1].y = 2 * y;
            som[2 * y][2 * x + 1].x = 2 * x + 1;
        }
    }
    fprintf(stderr, "expand 2nd stage OK\n");
    // 縦補間 (2y+1, 2x)
    for(int y = 0; y < grid_y - 1; y++) {
        for(int x = 0; x < grid_x; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                som[2 * y + 1][2 * x].weight[i] = (som[2 * y][2 * x].weight[i] + som[2 * y + 2][2 * x].weight[i]) * 0.5;
            }
            som[2 * y + 1][2 * x].y = 2 * y + 1;
            som[2 * y + 1][2 * x].x = 2 * x;
        }
    }
    fprintf(stderr, "expand 3rd stage OK\n");
    // 中央 (2y+1, 2x+1)
    for(int y = 0; y < grid_y - 1; y++) {
        for(int x = 0; x < grid_x - 1; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                som[2 * y + 1][2 * x + 1].weight[i] = (som[2 * y + 1][2 * x].weight[i] + som[2 * y + 1][2 * x + 2].weight[i]) * 0.5;
            }
            som[2 * y + 1][2 * x + 1].y = 2 * y + 1;
            som[2 * y + 1][2 * x + 1].x = 2 * x + 1;
        }
    }
    grid_y = 2 * grid_y - 1;
    grid_x = 2 * grid_x - 1;
}

typedef struct {
//  int size;       // SOM の一辺のノード数
    int epochs;     // このサイズで学習するエポック数
    double eta0;    // 初期学習率
    double sigma0;  // 初期近傍幅
} SOMStage;

#if defined(NUM_STAGES) && NUM_STAGES == 6
/*
// 6ステージ: 9 -> 17 -> 33 -> 65 -> 129 -> 257
SOMStage schedule[] = {
    {200, 0.6, 4.0},     // 初期粗い学習 (9×9)
    {400, 0.5, 4.5},     // 9 -> 17
    {800, 0.3, 5.5},     // 17 -> 33
    {1600, 0.2, 6.5},    // 33 -> 65
    {3200, 0.15, 7.5},   // 65 -> 129（軽め）
    {6400, 0.08, 9.0}    // 129 -> 257（本命）
};
*/
// 6ステージ: 中間版（軽すぎず重すぎず）
SOMStage schedule[] = {
    {500, 0.6, 4.0},   // 9×9：初期種作り
    {1000, 0.5, 4.5},   // 17×17
    {1000, 0.3, 5.5},   // 33×33
    {1000, 0.2, 6.5},   // 65×65
    {1600, 0.15, 7.5}, // 129×129
    {3200, 0.08, 9.0}  // 257×257（仕上げ）
};
/*
// 6ステージ: 9 -> 17 -> 33 -> 65 -> 129 -> 257
// 軽量版
SOMStage schedule[] = {
    {50,  0.6, 4.0},   // 9×9：種を作るだけ
    {80,  0.5, 4.5},   // 17×17
    {120, 0.3, 5.5},   // 33×33
    {200, 0.2, 6.5},   // 65×65
    {300, 0.15, 7.5},  // 129×129
    {500, 0.08, 9.0}   // 257×257（仕上げ）
};
*/
#elif defined(NUM_STAGES) && NUM_STAGES == 5
// 5ステージで129×129を目指す場合の例
// 各ステージ: {学習サンプル数, 学習率, σ}
SOMStage schedule[] = {
    {300, 0.6, 4.0},    // 初期粗い学習 (9×9)
    {600, 0.5, 4.5},    // 第1拡張: 9 -> 17
    {1200, 0.3, 5.5},   // 第2拡張: 17 -> 33
    {2400, 0.2, 6.5},   // 第3拡張: 33 -> 65
    {4800, 0.1, 8.0}    // 第4拡張: 65 -> 129, 完全局所更新
};
#else
// 9 -> 17 -> 33 -> 65 の段階スケジュール
// サイズは，初期値とexpandで決まるので，省いた
SOMStage schedule[] = {
    {500, 0.5, 4.5},    // 初期粗い学習
    {1000, 0.3, 5.0},  // 第1拡張、局所化開始
    {2000, 0.2, 6.5},  // 第2拡張、精密化中心
    {4000, 0.1, 8.0}   // 第3拡張、完全局所更新
};
#endif

int num_stages = sizeof(schedule)/sizeof(schedule[0]);

// 指数減衰関数
double exp_decay(double start, int iter, int max_iter) {
    return start * exp(- (double)iter / (double)max_iter);
}
// 直線減衰関数
double lin_decay(double start, int iter, int max_iter) {
    return start * (1.0 - (double)iter / (double)max_iter);
}
// double eta = eta_start * (1.0 - (double)epoch / num_epochs);

double cost_mod = 0, total_cost_mod = 0;
// BMU およびその周辺を更新する．etaは学習率，sigmaは周辺の大きさを決める基準
#ifndef TOROIDAL_SOM
void modify_som(grid_t bmu, ftr_element_type *input, double eta, double sigma) {
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    // --- ノード更新範囲を限定 ---
    int radius = (int)(3.0 * sigma); // ガウス関数のほぼ収束範囲
    int y_min = (bmu.y - radius < 0) ? 0 : bmu.y - radius;
    int y_max = (bmu.y + radius >= grid_y) ? grid_y-1 : bmu.y + radius;
    int x_min = (bmu.x - radius < 0) ? 0 : bmu.x - radius;
    int x_max = (bmu.x + radius >= grid_x) ? grid_x-1 : bmu.x + radius;

    // --- ノード更新 ---
    for (int y = y_min; y <= y_max; y++) {
        for (int x = x_min; x <= x_max; x++) {
            double gd = grid_distance(bmu.x, bmu.y, x, y);
            double h = exp(-(gd*gd)/(2*sigma*sigma));
            double effect = eta * h;

            if (effect < 1e-6) continue; // 更新不要

            for (int i = 0; i < FTR_DIM; i++) {
                #if SOM_DATA_TYPE == DATA_DOUBLE
                    som[y][x].weight[i] += effect * (input[i] - som[y][x].weight[i]);
                #else
                    val = (double)som[y][x].weight[i] + effect * ((double)input[i] - (double)som[y][x].weight[i]);
                    som[y][x].weight[i] = val < 0 ? 0 : (val > 255 ? 255 : (int)val);
                #endif
            }
        }
    }
    clock_gettime(CLOCK_METHOD, &tp2);
    cost_mod += e_time(&tp1, &tp2);
}
#else
static inline int mod(int a, int n)
{
    int r = a % n;
    return (r < 0) ? r + n : r;
}

void modify_som(grid_t bmu, ftr_element_type *input, double eta, double sigma)
{
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);

//  int radius = (int)(3.0 * sigma); // ガウスほぼ収束範囲
//  トーラスでは，半径が大きすぎるとダメなので，辺の半分で止める．

    int max_rx = grid_x / 2;
    int max_ry = grid_y / 2;

    int radius = (int)(3.0 * sigma);
    if (radius > max_rx) radius = max_rx;
    if (radius > max_ry) radius = max_ry;

    double inv_2sigma2 = 1.0 / (2.0 * sigma * sigma);

    for (int dy = -radius; dy <= radius; dy++) {
        int y = mod(bmu.y + dy, grid_y);

        for (int dx = -radius; dx <= radius; dx++) {
            int x = mod(bmu.x + dx, grid_x);

            // --- トーラス距離 ---
            int tdx = torus_dist_1d(bmu.x, x, grid_x);
            int tdy = torus_dist_1d(bmu.y, y, grid_y);
            double gd2 = (double)(tdx*tdx + tdy*tdy);

            double h = exp(-gd2 * inv_2sigma2);
            double effect = eta * h;

            if (effect < 1e-6) continue;

            for (int i = 0; i < FTR_DIM; i++) {
                som[y][x].weight[i]
                    += effect * (input[i] - som[y][x].weight[i]);
            }
        }
    }

    clock_gettime(CLOCK_METHOD, &tp2);
    cost_mod += e_time(&tp1, &tp2);
}
#endif

void reset_test(void) {
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            for(int label = 0; label < 10; label++) {
                som[y][x].label_count[label] = 0;
            }
        }
    }
}

// ラベルマップをPPMにして保存する

typedef struct {
    unsigned char r, g, b;
} rgb_t;

/* 0–9 用カラー */
static const rgb_t label_color[10] = {
    {255,   0,   0},   // 0 red
    {  0, 255,   0},   // 1 green
    {  0,   0, 255},   // 2 blue
    {255, 255,   0},   // 3 yellow
    {255,   0, 255},   // 4 magenta
    {  0, 255, 255},   // 5 cyan
    {255, 128,   0},   // 6 orange
    {128,   0, 255},   // 7 purple
    {128,  64,   0},   // 8 brown
    {128, 255, 128}    // 9 light green
};

void save_label_map_ppm(
    const char *filename,
    const int *label,   // size = width * height
    int width,
    int height
) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) {
        perror("fopen");
        return;
    }

    /* P6 binary PPM */
    #ifndef TOROIDAL_SOM
    fprintf(fp, "P6\n%d %d\n255\n", width, height);
    #else
    int w = width, h = height;
    width *= 2; height *= 2;
    fprintf(fp, "P6\n%d %d\n255\n", width, height);
    #endif

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            #ifdef TOROIDAL_SOM
            int v = label[(y % h) * w + (x % w)];
            #else
            int v = label[y * width + x];
            #endif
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

void save_som(const char *filename /*, float ***map, int width, int height, int dim*/) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) exit(1);

    // 幅・高さ・次元を先頭に保存
    fwrite(&grid_x, sizeof(int), 1, fp);
    fwrite(&grid_y, sizeof(int), 1, fp);
    int dim = FTR_DIM;
    fwrite(&dim, sizeof(int), 1, fp);

    // マップの重みを順番に保存
    for (int i = 0; i < grid_y; i++) {
        for (int j = 0; j < grid_x; j++) {
            fwrite(som[i][j].weight, sizeof(som_data_t), dim, fp);
        }
    }

    fclose(fp);
}

void load_som(const char *filename /*, int *width, int *height, int *dim */) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", filename);
        exit(1);
    }

    if(fread(&grid_x, sizeof(int), 1, fp) != 1) exit(1);
    if(fread(&grid_y, sizeof(int), 1, fp) != 1) exit(1);
    int dim;
    if(fread(&dim, sizeof(int), 1, fp) != 1) exit(1);
    if(grid_x <= 0 || grid_x > MAX_GRID_X || grid_y <= 0 || grid_y > MAX_GRID_Y || dim != FTR_DIM) {
        fprintf(stderr, "invalid som file: grid_x = %d, grid_y = %d, dim = %d, FTR_DIM = %d, MAX_GRID_X = %d, MAX_GRID_Y = %d\n", dim, grid_x, grid_y, FTR_DIM, MAX_GRID_X, MAX_GRID_Y);
        exit(1);
    }

    for (int i = 0; i < grid_y; i++) {
        for (int j = 0; j < grid_x; j++) {
            if(fread(som[i][j].weight, sizeof(som_data_t), dim, fp) != dim) exit(1);
        }
    }

    fprintf(stderr, "load som OK: grid_x = %d, grid_y = %d\n", grid_x, grid_y);
    fclose(fp);
}

// - BMUとして選ばれた回数をリセット
void reset_bmu_selected(void) {
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            som[y][x].selected = 0;
        }
    }
}

// - BMUとして選ばれた回数の表示
void print_bmu_selected(void) {
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            printf("%d,", som[y][x].selected);
        }
        printf("\n");
    }
}

#if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
void print_bmu_selected_uint8(void) {
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            printf("%d,", compact_som[y][x].selected);
        }
        printf("\n");
    }
}
#endif

/*============================
  メイン関数
==============================*/

int main(int argc, char *argv[]) {
    // 1) データ読み込み（複数の ftr ファイルからの読込みに対応）
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_train, *ds_test; // uchar のデータをそのまま読み込んだもの．
	ds_train = read_dataset_n(num_ftr_files - 1, ftr_filename); // 最後の ftr ファイルは test データ
    fprintf(stderr, "read dataset for train OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 2], ds_train->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *ds_label_ref = make_label_reference(ds_train);
    fprintf(stderr, "make_label_reference for dataset OK\n");
    // ラベルごとのデータ数を確認して，合計をチェック
    int chk_sum = 0;
    for(int i = 0; i < 10; i++) {
        fprintf(stderr, "number of data whose label is %d = %5d\n", i, ds_label_ref[i].num);
        chk_sum += ds_label_ref[i].num;
    }
    fprintf(stderr, "total number = %d\n", chk_sum);

    ds_test = read_dataset_n(1, ftr_filename + num_ftr_files - 1); // 最後の ftr ファイルは test データ
    fprintf(stderr, "read dataset for test OK: %s, number of test data = %d\n", ftr_filename[num_ftr_files - 1], ds_test->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *test_label_ref = make_label_reference(ds_test);
    fprintf(stderr, "make_label_reference for test dataset OK\n");
    // ラベルごとのデータ数を確認して，合計をチェック
    for(int i = 0; i < 10; i++) {
        fprintf(stderr, "number of test data whose label is %d = %5d\n", i, test_label_ref[i].num);
        chk_sum += test_label_ref[i].num;
    }
    fprintf(stderr, "total number = %d\n", chk_sum);

    printf("NUM_SAMPLES = %d, NUM_TEST = %d, MAX_GRID_Y = %d, MAX_GRID_X = %d, SEED = %d\n", NUM_SAMPLES, NUM_TEST, MAX_GRID_Y, MAX_GRID_X, SEED);

    struct timespec tp1, tp2;

    #ifdef INPUT_SOM_FILE
    // このときは，作成済み SOM を読み込んで使用するので，学習はしない．
    fprintf(stderr, "load som ... ");
    clock_gettime(CLOCK_METHOD, &tp1);
    load_som(INPUT_SOM_FILE);
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));
    #else
    // 2) SOM初期化
    #ifdef VARIABLE_RESOLUTION
    grid_x = grid_y = 9;
    #else
    grid_x = MAX_GRID_X;
    grid_y = MAX_GRID_Y;
    #endif
    init_som(ds_train, NUM_SAMPLES);

    // 3) 学習パラメータ
    //int num_epochs = 1000;
    //double eta_start = 0.1;
    // double sigma_start = 2.0;
    //double sigma_start = 0.2 * ((GRID_X + GRID_Y) / 2.0);  // マップの平均幅の20%
    // #define sigma_start (0.2 * ((grid_x + grid_y) / 2.0))

// ============================
// 改良版 学習ループ
// - BMU周辺だけ更新
// - 更新不要は h*eta が小さい場合スキップ
// ============================

    #ifdef NUM_STAGES
    if(NUM_STAGES < num_stages) {
        num_stages = NUM_STAGES;
    }
    #endif
    for (int stage = 0; stage < num_stages; stage++) {
//      int size = schedule[stage].size;
        int epochs = schedule[stage].epochs;
        double eta0 = schedule[stage].eta0;
        double sigma0 = schedule[stage].sigma0;

        int num_used = 0; // 学習に使った入力数．これが全データ数を超えるので，実際には，ds_train->num_data での mod を取る必要あり
            // stage 内の学習ループ（NUM_SAMPLES 個の入力）が終わるたびに，更新しておく．
        if (stage > 0) {
            // 前段階の SOM から拡張
            expand_som();
        }
        reset_bmu_selected();
        printf("=== Stage %d: size = (%d, %d), epochs = %d, eta0=%.3f, sigma0=%.3f ===\n",
               stage, grid_x, grid_y, epochs, eta0, sigma0);

        for (int e = 0; e < epochs; e++) {
            double eta = exp_decay(eta0, e, epochs); // 学習率減衰
            double sigma = exp_decay(sigma0, e, epochs); // 近傍幅減衰

            // ここで NUM_SAMPLES 個の入力を学習させる．
            // これまでに，学習に使った入力数は，num_used に記録しておくので，
            // このループで sample_idx 番目の入力は，全体では num_used + sample_idx 番目となる．
            // ただし，一般には，全データ数を超えるので，実際には，ds_train->num_data での mod を取っている．
            // ループ終了後に num_used の更新を忘れないように．
            for (int sample_idx = 0; sample_idx < NUM_SAMPLES; sample_idx++) {
                #ifdef USE_SYNTHETIC_DATA_ONLY
                #ifdef USE_PRE_ALLOCATED_FTR_ID
                struct_ftr_id ftr_id;
                struct_ftr_id *synthetic_ftr_id = make_mixed_data(&ftr_id, ds_train, ds_label_ref, 9, 1);
                ftr_element_type *input = synthetic_ftr_id->ftr;
                #else
                struct_ftr_id *synthetic_ftr_id = make_mixed_data(ds_train, ds_label_ref, 9, 1);
                ftr_element_type *input = synthetic_ftr_id->ftr;
                #endif
                #else
                int idx = (num_used + sample_idx) % ds_train->num_data;
                ftr_element_type *input = ds_train->ftr_id[idx].ftr;
                #endif
                // --- BMU探索（全数探索） ---
                grid_t bmu = select_bmu(input);
                // BMU 選択回数をカウントアップ（selectd の部分は，SOM 拡張での修正が必要かもしれない）
                som[bmu.y][bmu.x].selected++;

                // --- ノード更新 ---
                modify_som(bmu, input, eta, sigma);
                #ifdef USE_SYNTHETIC_DATA_ONLY
                #ifndef USE_PRE_ALLOCATED_FTR_ID
                FREE(synthetic_ftr_id, sizeof(struct_ftr_id));
                #endif
                #endif
            } // sample loop
            num_used += NUM_SAMPLES;
        }
        printf("cost for bmu = %.4lf (%.4lf (microsec/bmu)), cost for modifing som = %.4lf\n", cost_bmu,(double)1000000 * cost_bmu / count_bmu, cost_mod);
        print_bmu_selected();
        total_cost_bmu += cost_bmu;
        total_cost_mod += cost_mod;
        cost_bmu = cost_mod = count_bmu = 0;
    }

    printf("total cost = %.4lf (for bmu = %.4lf, for modifing som = %.4lf)\n", total_cost_bmu + total_cost_mod, total_cost_bmu, total_cost_mod);
//  print_bmu_selected();
    #endif

    clock_gettime(CLOCK_METHOD, &tp1);

    #if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
    // 学習済みでは，weight を uint8 で表した compact_som を用いる．
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                compact_som[y][x].weight[i] = som[y][x].weight[i]; 
            }
            for(int i = 0; i < 10; i++) {
                compact_som[y][x].label_count[i] = 0; 
            }
            compact_som[y][x].selected = 0;
            compact_som[y][x].y = y;
            compact_som[y][x].x = x;
        }
    }
    #endif

    // 5) 学習結果の利用（テストデータをマップしてラベルをカウントしてみる）
    fprintf(stderr, "using learned SOM, test ... \n");
    for(int i = 0; i < NUM_TEST; i++) {
        static int first = 1;
        #ifdef USE_SYNTHETIC_DATA_ONLY
            #ifdef USE_PRE_ALLOCATED_FTR_ID
                struct_ftr_id ftr_id;
                struct_ftr_id *synthetic_ftr_id = make_mixed_data(&ftr_id, ds_test, test_label_ref, 9, 1);
            #else
                struct_ftr_id *synthetic_ftr_id = make_mixed_data(ds_test, test_label_ref, 9, 1);
            #endif
            #if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
                if(first) {
                    fprintf(stderr, "uint8 weights\n");
                    first = 0;
                }
                grid_t bmu = select_bmu_uint8(synthetic_ftr_id->ftr);
                compact_som[bmu.y][bmu.x].label_count[synthetic_ftr_id->data_id.label]++;
            #else
                if(first) {
                    fprintf(stderr, "double weights\n");
                    first = 0;
                }
                grid_t bmu = select_bmu(synthetic_ftr_id->ftr);
                som[bmu.y][bmu.x].label_count[synthetic_ftr_id->data_id.label]++;
            #endif
            #ifndef USE_PRE_ALLOCATED_FTR_ID
                FREE(synthetic_ftr_id, sizeof(struct_ftr_id));
            #endif
        #else
            #if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
                grid_t bmu = select_bmu_uint8(ds_test->ftr_id[i].ftr);
                compact_som[bmu.y][bmu.x].label_count[synthetic_ftr_id->data_id.label]++;
            #else
                grid_t bmu = select_bmu(ds_test->ftr_id[i].ftr);
                som[bmu.y][bmu.x].label_count[ds_test->ftr_id[i].data_id.label]++;
            #endif
        #endif
        if(i % (NUM_TEST / 100) == 0) {
            fprintf(stderr, "TEST %4d%%\r", i * 100 / NUM_TEST);
        }
    }
    clock_gettime(CLOCK_METHOD, &tp2);
    double cost_test = e_time(&tp1, &tp2);
    printf("cost for test = %.4lf\n", cost_test);

    // 最頻ラベル
    printf("most frequent labels\n");
    int label_map[grid_x * grid_y];
    int j = 0;
    int total_max_count = 0, total_count = 0;
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            int max_label = 0, max_count = 0;
            for(int label = 0; label < 10; label++) {
                #if SOM_DATA_TYPE == DATA_DOUBLE && defined(USE_COMPACT_SOM)
                    if(compact_som[y][x].label_count[label] > max_count) {
                        max_label = label;
                        max_count = compact_som[y][x].label_count[label];
                    }
                    total_count += compact_som[y][x].label_count[label];
                #else
                    if(som[y][x].label_count[label] > max_count) {
                        max_label = label;
                        max_count = som[y][x].label_count[label];
                    }
                    total_count += som[y][x].label_count[label];
                #endif
            }
            if(max_count > 0) {
//                printf("%1d ", max_label);
                label_map[j++] = max_label;
                total_max_count += max_count;
            } else {
//                printf("* ");
                label_map[j++] = -1;
            }
        }
//        printf("\n");
    }

    printf("total_max_count = %d, total_count = %d, correct classification rate = %.2lf%%\n", total_max_count, total_count, (double)total_max_count / total_count);
    #ifdef OUTPUT_PPM_FILE
    save_label_map_ppm(OUTPUT_PPM_FILE, label_map, grid_x, grid_y);
    #endif

    #ifdef OUTPUT_SOM_FILE
    save_som(OUTPUT_SOM_FILE);
    #endif

    return 1;

/*
    // 最頻ラベルの頻度
    printf("===================\n");
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            int max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som[y][x].label_count[label] > max_count) {
                    max_count = som[y][x].label_count[label];
                }
            }
            printf("%1d ", max_count);
        }
        printf("\n");
    }

    // 5) 学習結果の利用（訓練データから合成したデータをマップに追加してラベルをカウントしてみる）
    reset_test();
    for(int i = 0; i < NUM_TEST; i++) {
        struct_ftr_id *ftr_id = make_mixed_data(ds_train, ds_label_ref, 49, 1);
        grid_t bmu = select_bmu(ftr_id->ftr);
        som[bmu.y][bmu.x].label_count[ftr_id->data_id.label]++;
        FREE(ftr_id, sizeof(struct_ftr_id));
    }

    // - クラスタリング結果の保存など
    // 最頻ラベル
    printf("most frequent labels\n");
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            int max_label = 0, max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som[y][x].label_count[label] > max_count) {
                    max_label = label;
                    max_count = som[y][x].label_count[label];
                }
            }
            if(max_count > 0) {
                printf("%1d ", max_label);
            } else {
                printf("* ");
            }
        }
        printf("\n");
    }

    // - クラスタリング結果の保存など
    // 最頻ラベルの頻度
    printf("===================\n");
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            int max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som[y][x].label_count[label] > max_count) {
                    max_count = som[y][x].label_count[label];
                }
            }
            printf("%1d ", max_count);
        }
        printf("\n");
    }

    reset_test();
    for(int i = 0; i < NUM_TEST; i++) {
        struct_ftr_id *ftr_id = make_mixed_data(ds_train, ds_label_ref, 9, 1);
        grid_t bmu = select_bmu(ftr_id->ftr);
        som[bmu.y][bmu.x].label_count[ftr_id->data_id.label]++;
        FREE(ftr_id, sizeof(struct_ftr_id));
    }

    // - クラスタリング結果の保存など
    // 最頻ラベル
    printf("most frequent labels\n");
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            int max_label = 0, max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som[y][x].label_count[label] > max_count) {
                    max_label = label;
                    max_count = som[y][x].label_count[label];
                }
            }
            if(max_count > 0) {
                printf("%1d ", max_label);
            } else {
                printf("* ");
            }
        }
        printf("\n");
    }

    // - クラスタリング結果の保存など
    // 最頻ラベルの頻度
    printf("===================\n");
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            int max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som[y][x].label_count[label] > max_count) {
                    max_count = som[y][x].label_count[label];
                }
            }
            printf("%1d ", max_count);
        }
        printf("\n");
    }

    return 0;
*/
}


