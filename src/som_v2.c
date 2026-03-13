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

/*============================
  グローバル変数
==============================*/
// SOM 本体
Node som[MAX_GRID_Y][MAX_GRID_X];
int grid_x, grid_y;

/*============================
  距離関数（非対称，v1 は som_data_t で double や float，v2 は ftr_ele,ent_type で unsigned char）
==============================*/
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

/*============================
  グリッド距離（ユークリッド）
==============================*/
double grid_distance(int x1, int y1, int x2, int y2) {
    double dx = (double)(x1 - x2);
    double dy = (double)(y1 - y2);
    return sqrt(dx*dx + dy*dy);
}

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

// --- BMU探索（全数探索） ---
grid_t select_bmu(ftr_element_type *input) {
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    int bmu_x = 0, bmu_y = 0;
    double min_dist = 1e30;
    for (int y = 0; y < grid_y; y++) {
        for (int x = 0; x < grid_x; x++) {
            double d = distance(som[y][x].weight, input, FTR_DIM);
            if (d < min_dist) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
    clock_gettime(CLOCK_METHOD, &tp2);
    cost_bmu += e_time(&tp1, &tp2);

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

// 9 -> 17 -> 33 -> 65 の段階スケジュール
// サイズは，初期値とexpandで決まるので，省いた
SOMStage schedule[] = {
/*  {9, 500, 0.5, 4.5},    // 初期粗い学習
    {17, 1000, 0.3, 5.0},  // 第1拡張、局所化開始
    {33, 2000, 0.2, 6.5},  // 第2拡張、精密化中心
    {65, 4000, 0.1, 8.0}   // 第3拡張、完全局所更新
*/
    {500, 0.5, 4.5},    // 初期粗い学習
    {1000, 0.3, 5.0},  // 第1拡張、局所化開始
    {2000, 0.2, 6.5},  // 第2拡張、精密化中心
    {4000, 0.1, 8.0}   // 第3拡張、完全局所更新
};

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
                som[y][x].weight[i] += effect * (input[i] - som[y][x].weight[i]);
            }
        }
    }
    clock_gettime(CLOCK_METHOD, &tp2);
    cost_mod += e_time(&tp1, &tp2);
}

void reset_test(void) {
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            for(int label = 0; label < 10; label++) {
                som[y][x].label_count[label] = 0;
            }
        }
    }
}

/*============================
  メイン関数
==============================*/

int main(int argc, char *argv[]) {
    // 1) データ読み込み（複数の ftr ファイルからの読込みに対応）
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_train, *ds_test; // uchar のデータをそのまま読み込んだもの．
	ds_train = read_dataset_n(num_ftr_files - 1, ftr_filename); // 最後のftrファイルはtest
    fprintf(stderr, "read dataset for train OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 2], ds_train->num_data);
    ref_list *ds_label_ref = make_label_reference(ds_train);
    fprintf(stderr, "make_label_reference for dataset OK\n");
    int chk_sum = 0;
    for(int i = 0; i < 10; i++) {
        fprintf(stderr, "number of data whose label is %d = %5d\n", i, ds_label_ref[i].num);
        chk_sum += ds_label_ref[i].num;
    }
    fprintf(stderr, "total number = %d\n", chk_sum);
	ds_test = read_dataset_n(1, ftr_filename + num_ftr_files - 1); // 最後のftrファイルはtest
    fprintf(stderr, "read dataset for test OK: %s, number of test data = %d\n", ftr_filename[num_ftr_files - 1], ds_test->num_data);

    // uint8_t raw_data[NUM_SAMPLES][FTR_DIM];  // ファイルから読み込む ds_train に読み込んでいる．

    printf("NUM_SAMPLES = %d, NUM_TEST = %d, MAX_GRID_Y = %d, MAX_GRID_X = %d, SEED = %d\n", NUM_SAMPLES, NUM_TEST, MAX_GRID_Y, MAX_GRID_X, SEED);

    // 訓練例やテストデータそのものはdoubleにする必要はない．（∵動かさない）
    /*
    som_data_t train_data[NUM_SAMPLES][FTR_DIM];
    for (int i = 0; i < NUM_SAMPLES; i++) {
        for (int j = 0; j < FTR_DIM; j++) {
            train_data[i][j] = (som_data_t)ds_train->ftr_id[i].ftr[j];
        }
    }
    */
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
                int idx = (num_used + sample_idx) % ds_train->num_data;
                ftr_element_type *input = ds_train->ftr_id[idx].ftr;

                // --- BMU探索（全数探索） ---
                grid_t bmu = select_bmu(input);
                // BMU 選択回数をカウントアップ（selectd の部分は，SOM 拡張での修正が必要かもしれない）
                som[bmu.y][bmu.x].selected++;

                // --- ノード更新 ---
                modify_som(bmu, input, eta, sigma);
            } // sample loop
            num_used += NUM_SAMPLES;
        }
        printf("cost for bmu = %.4lf, cost for modifing som = %.4lf\n", cost_bmu, cost_mod);
        total_cost_bmu += cost_bmu;
        total_cost_mod += cost_mod;
        cost_bmu = cost_mod = 0;
    }

    printf("total cost = %.4lf (for bmu = %.4lf, for modifing som = %.4lf)\n", total_cost_bmu + total_cost_mod, total_cost_bmu, total_cost_mod);

    // - BMUマップの表示
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            printf("%d,", som[y][x].selected);
        }
        printf("\n");
    }


    // 5) 学習結果の利用（テストデータをマップしてラベルをカウントしてみる）
    for(int i = 0; i < NUM_TEST; i++) {
        grid_t bmu = select_bmu(ds_test->ftr_id[i].ftr);
        som[bmu.y][bmu.x].label_count[ds_test->ftr_id[i].data_id.label]++;
    }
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
}


