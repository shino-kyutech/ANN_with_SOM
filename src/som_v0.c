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
#ifndef GRID_X
#define GRID_X 10
#endif
#ifndef GRID_Y
#define GRID_Y 10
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
  グローバルSOMマップ
==============================*/
Node som[GRID_Y][GRID_X];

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
    for (int y = 0; y < GRID_Y; y++) {
        for (int x = 0; x < GRID_X; x++) {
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

// --- BMU探索（全数探索） ---
grid_t select_bmu(ftr_element_type *input) {
    int bmu_x = 0, bmu_y = 0;
    double min_dist = 1e30;
    for (int y = 0; y < GRID_Y; y++) {
        for (int x = 0; x < GRID_X; x++) {
            double d = distance(som[y][x].weight, input, FTR_DIM);
            if (d < min_dist) {
                min_dist = d;
                bmu_x = x;
                bmu_y = y;
            }
        }
    }
    return (grid_t){bmu_x, bmu_y};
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
	ds_test = read_dataset_n(1, ftr_filename + num_ftr_files - 1); // 最後のftrファイルはtest
    fprintf(stderr, "read dataset for test OK: %s, number of test data = %d\n", ftr_filename[num_ftr_files - 1], ds_test->num_data);

    // uint8_t raw_data[NUM_SAMPLES][FTR_DIM];  // ファイルから読み込む ds_train に読み込んでいる．

    printf("NUM_SAMPLES = %d, NUM_TEST = %d, GRID_Y = %d, GRID_X = %d, SEED = %d\n", NUM_SAMPLES, NUM_TEST, GRID_Y, GRID_X, SEED);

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
    init_som(ds_train, NUM_SAMPLES);

    // 3) 学習パラメータ
    int num_epochs = 1000;
    double eta_start = 0.1;
    // double sigma_start = 2.0;
    double sigma_start = 0.2 * ((GRID_X + GRID_Y) / 2.0);  // マップの平均幅の20%

/*
    // 4) 学習ループ
    for (int epoch = 0; epoch < num_epochs; epoch++) {
        double eta = eta_start * (1.0 - (double)epoch / num_epochs);
        double sigma = sigma_start * (1.0 - (double)epoch / num_epochs);

        for (int sample_idx = 0; sample_idx < NUM_SAMPLES; sample_idx++) {
            som_data_t *input = dataset[sample_idx];

            // --- BMU探索（全数探索） ---
            int bmu_x = 0, bmu_y = 0;
            double min_dist = 1e30;
            for (int y = 0; y < GRID_Y; y++) {
                for (int x = 0; x < GRID_X; x++) {
                    double d = distance(som[y][x].weight, input, FTR_DIM);
                    if (d < min_dist) {
                        min_dist = d;
                        bmu_x = x;
                        bmu_y = y;
                    }
                }
            }

            // --- 重み更新 ---
            for (int y = 0; y < GRID_Y; y++) {
                for (int x = 0; x < GRID_X; x++) {
                    double gd = grid_distance(bmu_x, bmu_y, x, y);
                    double h = exp(-(gd*gd)/(2*sigma*sigma));
                    for (int i = 0; i < FTR_DIM; i++) {
                        som[y][x].weight[i] += eta * h * (input[i] - som[y][x].weight[i]);
                    }
                }
            }
        } // sample loop

        // ここで途中経過の出力やログも可能
        if (epoch % 100 == 0)
            printf("Epoch %d completed\n", epoch);
    } // epoch loop
*/

// ============================
// 改良版 学習ループ
// - BMU周辺だけ更新
// - 更新不要は h*eta が小さい場合スキップ
// ============================
    struct timespec tp1, tp2, tp3;
    clock_gettime(CLOCK_METHOD, &tp1);

	for (int epoch = 0; epoch < num_epochs; epoch++) {
	    double eta = eta_start * (1.0 - (double)epoch / num_epochs);
	    double sigma = sigma_start * (1.0 - (double)epoch / num_epochs);

	    for (int sample_idx = 0; sample_idx < NUM_SAMPLES; sample_idx++) {
//	        som_data_t *input = train_data[sample_idx];
            int idx = (sample_idx + epoch * NUM_SAMPLES) % ds_train->num_data;
            ftr_element_type *input = ds_train->ftr_id[idx].ftr;
//            if(sample_idx == 0) {
//                printf("epoch = %d, sample_idx = %d, idx = %d\n", epoch, sample_idx, idx);
//            }
	        // --- BMU探索（全数探索） ---
            grid_t bmu = select_bmu(input);
            // BMU 選択回数をカウントアップ
            som[bmu.y][bmu.x].selected++;

	        // --- ノード更新範囲を限定 ---
	        int radius = (int)(3.0 * sigma); // ガウス関数のほぼ収束範囲
	        int y_min = (bmu.y - radius < 0) ? 0 : bmu.y - radius;
	        int y_max = (bmu.y + radius >= GRID_Y) ? GRID_Y-1 : bmu.y + radius;
	        int x_min = (bmu.x - radius < 0) ? 0 : bmu.x - radius;
	        int x_max = (bmu.x + radius >= GRID_X) ? GRID_X-1 : bmu.x + radius;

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
	    } // sample loop

	    if (epoch % 100 == 0)
	        printf("Epoch %d completed, eta=%.5f, sigma=%.3f\n", epoch, eta, sigma);
	} // epoch loop

    // - BMUマップの表示
    for(int y = 0; y < GRID_Y; y++) {
        for(int x = 0; x < GRID_X; x++) {
            printf("%8d", som[y][x].selected);
        }
        printf("\n");
    }

    clock_gettime(CLOCK_METHOD, &tp2);

    // 5) 学習結果の利用（テストデータをマップしてラベルをカウントしてみる）
    for(int i = 0; i < NUM_TEST; i++) {
        grid_t bmu = select_bmu(ds_test->ftr_id[i].ftr);
        som[bmu.y][bmu.x].label_count[ds_test->ftr_id[i].data_id.label]++;
    }

    clock_gettime(CLOCK_METHOD, &tp3);

    double learning_cost = e_time(&tp1, &tp2);
    double test_cost = e_time(&tp3, &tp3);
    printf("learning cost = %.4lf, test cost = %.4lf\n", learning_cost, test_cost);

    // - クラスタリング結果の保存など
    // 最頻ラベル
    printf("most frequent labels\n");
    for(int y = 0; y < GRID_Y; y++) {
        for(int x = 0; x < GRID_X; x++) {
            int max_label = 0, max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som[y][x].label_count[label] > max_count) {
                    max_label = label;
                    max_count = som[y][x].label_count[label];
                }
            }
            if(max_count > 0) {
                printf("%3d", max_label);
            } else {
                printf("%8d", -1);
            }
        }
        printf("\n");
    }

    // - クラスタリング結果の保存など
    // 最頻ラベルの頻度
    for(int y = 0; y < GRID_Y; y++) {
        for(int x = 0; x < GRID_X; x++) {
            int max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som[y][x].label_count[label] > max_count) {
                    max_count = som[y][x].label_count[label];
                }
            }
            printf("%4d", max_count);
        }
        printf("\n");
    }

    return 0;
}


