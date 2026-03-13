// som_train: SOM を学習し，ファイル（.som）に出力する．
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "e_time.h"
#include "som.h"
#include "sketch.h"

typedef struct {
//  int size;       // SOM の一辺のノード数
    int epochs;     // このサイズで学習するエポック数
    double eta0;    // 初期学習率
    double sigma0;  // 初期近傍幅
} SOMStage;

//#if defined(NUM_STAGES) && NUM_STAGES == 6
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
    {100, 0.6, 4.0},   // 9×9：初期種作り
    {200, 0.5, 4.5},   // 17×17
    {400, 0.3, 5.5},   // 33×33
    {800, 0.2, 6.5},   // 65×65
    {1600, 0.15, 7.5}, // 129×129
    {3200, 0.08, 9.0}  // 257×257（仕上げ）
};
/*
// 6ステージ: 9 -> 17 -> 33 -> 65 -> 129 -> 257y:\SOM\script\eight.c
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
/*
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
*/
/*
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
*/
int num_stages = sizeof(schedule)/sizeof(schedule[0]);

// 指数減衰関数
double exp_decay(double start, int iter, int max_iter) {
    return start * exp(- (double)iter / (double)max_iter);
}
// 直線減衰関数
/*
double lin_decay(double start, int iter, int max_iter) {
    return start * (1.0 - (double)iter / (double)max_iter);
}
*/

int main(int argc, char *argv[]) {
    // 1) 学習データ読込み（複数の ftr ファイルからの読込みに対応）
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_train, *ds_test; // uchar のデータをそのまま読込んだもの．
	ds_train = read_dataset_n(num_ftr_files - 1, ftr_filename); // 最後の ftr ファイルは test データ
    fprintf(stderr, "read dataset for train OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 2], ds_train->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *ds_label_ref = make_label_reference(ds_train);
    fprintf(stderr, "make_label_reference for dataset OK\n");
    // ラベルごとのデータ数を確認して，合計をチェック
//    int chk_sum = 0;
//    for(int i = 0; i < 10; i++) {
//        fprintf(stderr, "number of data whose label is %d = %5d\n", i, ds_label_ref[i].num);
//        chk_sum += ds_label_ref[i].num;
//    }
//    fprintf(stderr, "total number = %d\n", chk_sum);

    // テストデータ読込み
    ds_test = read_dataset_n(1, ftr_filename + num_ftr_files - 1); // 最後の ftr ファイルは test データ
    fprintf(stderr, "read dataset for test OK: %s, number of test data = %d\n", ftr_filename[num_ftr_files - 1], ds_test->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *test_label_ref = make_label_reference(ds_test);
    fprintf(stderr, "make_label_reference for test dataset OK\n");
    // ラベルごとのデータ数を確認して，合計をチェック
//    for(int i = 0; i < 10; i++) {
//        fprintf(stderr, "number of test data whose label is %d = %5d\n", i, test_label_ref[i].num);
//        chk_sum += test_label_ref[i].num;
//    }
//    fprintf(stderr, "total number = %d\n", chk_sum);

    printf("NUM_SAMPLES = %d, NUM_TEST = %d, MAX_GRID_Y = %d, MAX_GRID_X = %d, SEED = %d\n", NUM_SAMPLES, NUM_TEST, MAX_GRID_Y, MAX_GRID_X, SEED);

    #ifdef PIVOT_FILE
    // ピボットを読込む
    #if defined(PARTITION_TYPE_QBP)
	pivot_type *pivot = new_pivot(QBP);
	#elif defined(PARTITION_TYPE_PQBP)
	pivot_type *pivot = new_pivot(PQBP);
	#endif
	read_pivot(PIVOT_FILE, pivot);
	fprintf(stderr, "read pivot OK\n");
    #endif

    struct timespec tp1, tp2;

    int grid_x, grid_y;

    // 2) SOM初期化
    som_t *som = new_som();
    // ANN によるBMU選択を行う際に，近傍補正で double の重みを持っている som を使うかどうか
    #ifdef REFINE_BY_PRECISE_SOM
    som_t *precise_som = som;
    #else
    som_t *precise_som = NULL;
    #endif
    #ifdef VARIABLE_RESOLUTION
    grid_x = grid_y = 9;
    #else
    grid_x = MAX_GRID_X;
    grid_y = MAX_GRID_Y;
    #endif
    init_som(ds_train, som, grid_x, grid_y);

    // compact_som（スケッチで用いる weight が uint8 のもの）
    compact_som_t *compact_som = new_compact_som();
    sketch_of_som *sos; // ここでは宣言のみ．

    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            for(int i = 0; i < 10; i++) {
                compact_som->node[y][x].label_count[i] = 0; 
            }
            compact_som->node[y][x].selected = 0;
            compact_som->node[y][x].grid = (grid_t){y, x};
        }
    }

    #ifdef USE_SYNTHETIC_DATA_ONLY
    // 合成データを使う準備をする．合成比は，固定しないで，ある範囲でランダムに選ぶようにした方がよい．
    // 固定合成比とするには，W1_MIN = W1_MAX とすればよい．
    fprintf(stderr, "mixing weight w1 : 1 (%d <= w1 <= %d)\n", W1_MIN, W1_MAX);
    work_for_mixing_data *work_train = new_work_for_mixing_data(ds_train, ds_label_ref, W1_MIN, W1_MAX);
    #endif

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
    double total_cost_bmu = 0, total_cost_mod = 0;
    double total_cost_exp = 0;
    for (int stage = 0; stage < num_stages; stage++) {
        int epochs = schedule[stage].epochs;
        double eta0 = schedule[stage].eta0;
        double sigma0 = schedule[stage].sigma0;

        #ifdef COMPARE_BMU_METHODS
        bmu_correctly_selected = 0;
        bmu_correctly_selected_by_sketch = 0;
        true_bmu_correctly_selected_by_sketch = 0;    // sketch filteringで真のbmuが選ばれた回数（8近傍補正前）
        true_bmu_correctly_selected = 0;              // 真のbmuが選ばれた回数（補正後も含む）
        #endif

        int switch_ANN_at = 3; // ここのステージで ANN を用いる BMU 選択に切り替える
        int num_used = 0; // 学習に使った入力数．これが全データ数を超えるので，実際には，ds_train->num_data での mod を取る必要あり
        double cost_exp = 0;
        if (stage > 0) {
            // 前段階の SOM から拡張
            clock_gettime(CLOCK_METHOD, &tp1);
            expand_som(som);
            clock_gettime(CLOCK_METHOD, &tp2);
            cost_exp = e_time(&tp1, &tp2);
            grid_x = som->grid_x; grid_y = som->grid_y;
            #ifdef PIVOT_FILE
            // swithc_ANN_at ステージ以降は，weight を uint8 で表した compact_som を使って，スケッチによって BMU 選択を行う．
            if(stage >= switch_ANN_at) {
                // 通常のSOM（double の重み）を compact_som（uint8 の重み）にコピーする．
                clock_gettime(CLOCK_METHOD, &tp1);
                compact_som->grid_x = grid_x; compact_som->grid_y = grid_y;
                for(int y = 0; y < grid_y; y++) {
                    for(int x = 0; x < grid_x; x++) {
                        for(int i = 0; i < FTR_DIM; i++) {
                            double w = som->node[y][x].weight[i] + 0.5;
                            compact_som->node[y][x].weight[i] = w < 0 ? 0 : (w > 255 ? 255 : (int)w); 
                        }
                        for(int i = 0; i < 10; i++) {
                            compact_som->node[y][x].label_count[i] = 0; 
                        }
                        compact_som->node[y][x].selected = 0;
                        compact_som->node[y][x].grid = (grid_t){y, x};
                    }
                }
                // SOM ユニットのスケッチを求める（拡張前のスケッチは再計算しなくてもいいが，重複は4分の1程度なので，とりあえず放置）
                fprintf(stderr, "compute sketches for SOM weights ... ");
                sos = new_sketch_of_som(grid_y, grid_x);
                for(int y = 0; y < grid_y; y++) {
                    for(int x = 0; x < grid_x; x++) {
                        SKETCH_OF_SOM(sos, y, x) = data_to_sketch(compact_som->node[y][x].weight, pivot);
                    }
                }
                fprintf(stderr, "OK\n");
                clock_gettime(CLOCK_METHOD, &tp2);
                cost_exp += e_time(&tp1, &tp2);
                // ANN を使うステージでは，sigma0を小さくしてみる．
                sigma0 /= 2;
            }
            #else
            // ANN を使わない場合でも，公平のため，sigma0 を小さくしている．
            if(stage >= switch_ANN_at) sigma0 /= 2;
            #endif
        }
        // stage 内の学習ループ（epochs * NUM_SAMPLES 個の入力）が終わるたびに，初期化しておく．
        reset_bmu_selected(som, NULL); // compact_som は，expand した直後に設定済みなので reset 不要
        printf("=== Stage %d: size = (%d, %d), epochs = %d, eta0 = %.3f, sigma0 = %.3f, cost_expansion = %.4lf  ===\n",
               stage, grid_x, grid_y, epochs, eta0, sigma0, cost_exp);
        total_cost_exp += cost_exp;
        #ifdef PIVOT_FILE
        if(stage >= switch_ANN_at)
            printf("   NUM_K_FOR_BMU = %d, REFINE_STEPS = %d\n", NUM_K_FOR_BMU, REFINE_STEPS);
        #endif

        double cost_bmu = 0, cost_mod = 0;
        int count_bmu = 0;
        int count_dead_states = grid_y * grid_x; 
        #ifdef ENABLE_STATS
        num_modified_units = num_modified_sketches = 0;
        bmu_selection_count = 0;
        sum_qe = sum2_qe = 0;
        #endif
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
                struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work_train);
                ftr_element_type *input = synthetic_ftr_id->ftr;
                #else
                int idx = (num_used + sample_idx) % ds_train->num_data;
                ftr_element_type *input = ds_train->ftr_id[idx].ftr;
                #endif
                clock_gettime(CLOCK_METHOD, &tp1);
                // --- BMU探索（最終ステージ以外は全数探索，最終ステージではスケッチによる探索） ---
                grid_t bmu;
                #ifdef PIVOT_FILE
                if(stage >= switch_ANN_at) {
                    // swicth_ANN_at 以降は，スケッチによるBMU選択を行う．
                    bmu = select_bmu_by_sketch(precise_som, compact_som, sos, pivot, input);
                } else {
                    // サイズが小さいうちは，ANN は使わない（かえって遅くなる）．
                    bmu = select_bmu(som, input);
                }
                #else
                bmu = select_bmu(som, input);
                #endif
                clock_gettime(CLOCK_METHOD, &tp2);
                cost_bmu += e_time(&tp1, &tp2);
                count_bmu++;
                // BMU 選択回数をカウントアップ（selectd の部分は，SOM 拡張での修正が必要かもしれない）
                if(som->node[bmu.y][bmu.x].selected == 0) count_dead_states--;
                som->node[bmu.y][bmu.x].selected++;
                #ifdef PIVOT_FILE
                if(stage >= switch_ANN_at)
                    compact_som->node[bmu.y][bmu.x].selected++;
                #endif

                // --- ノード更新 ---
                clock_gettime(CLOCK_METHOD, &tp1);
                #ifdef PIVOT_FILE
                if(stage >= switch_ANN_at) {
                    modify_som_and_compact_som(som, compact_som, sos, pivot, bmu, input, eta, sigma);
                } else {
                    modify_som(som, bmu, input, eta, sigma);
                }
                #else
                modify_som(som, bmu, input, eta, sigma);
                #endif
                clock_gettime(CLOCK_METHOD, &tp2);
                cost_mod += e_time(&tp1, &tp2);

                #ifdef USE_SYNTHETIC_DATA_ONLY
                #ifndef USE_PRE_ALLOCATED_FTR_ID
                FREE(synthetic_ftr_id, sizeof(struct_ftr_id));
                #endif
                #endif
            } // sample loop
            num_used += NUM_SAMPLES;
        }
        printf("cost for bmu = %.4lf (%.4lf (microsec/bmu)), cost for modifing som = %.4lf\n", cost_bmu,(double)1000000 * cost_bmu / count_bmu, cost_mod);
        printf("cost for expansion = %.4lf\n", total_cost_exp);
        #ifdef COMPARE_BMU_METHODS
        if(stage >= switch_ANN_at) {
            int refined_by_neighbors = bmu_correctly_selected - bmu_correctly_selected_by_sketch;
            printf("number of inputs = %d, correctly selected bmu's = %d (%.2lf%%), bmu's by sketches = %d (%.2lf%%), refined bmu's = %d (%.2lf%%)\n", 
                epochs * NUM_SAMPLES, bmu_correctly_selected, 100.0 * bmu_correctly_selected / (epochs * NUM_SAMPLES),
                bmu_correctly_selected_by_sketch, 100.0 * bmu_correctly_selected_by_sketch / (epochs * NUM_SAMPLES),
                refined_by_neighbors, 100.0 * refined_by_neighbors / (epochs * NUM_SAMPLES));
            refined_by_neighbors = true_bmu_correctly_selected - true_bmu_correctly_selected_by_sketch;
            printf("number of inputs = %d, correctly selected true bmu's = %d (%.2lf%%), true bmu's by sketches = %d (%.2lf%%), refined true bmu's = %d (%.2lf%%)\n", 
                epochs * NUM_SAMPLES, true_bmu_correctly_selected, 100.0 * true_bmu_correctly_selected / (epochs * NUM_SAMPLES),
                true_bmu_correctly_selected_by_sketch, 100.0 * true_bmu_correctly_selected_by_sketch / (epochs * NUM_SAMPLES),
                refined_by_neighbors, 100.0 * refined_by_neighbors / (epochs * NUM_SAMPLES));
        }
        #endif
        #ifdef ENABLE_STATS
        printf("number of modified units = %d (%.2lf), number of modified sketches = %d (%.2lf)\n", 
            num_modified_units, (double)num_modified_units / (epochs * NUM_SAMPLES), num_modified_sketches, (double)num_modified_sketches / (epochs * NUM_SAMPLES));
        double ave_qe = sum_qe / bmu_selection_count;
        double std_qe = sqrt(fabs(sum2_qe / bmu_selection_count - ave_qe * ave_qe));
        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_states, 100.0 * count_dead_states / grid_y / grid_x);
        #endif
        #ifdef PRINT_BMU_SELECTED
        print_bmu_selected(som, NULL);
        #endif
        total_cost_bmu += cost_bmu;
        total_cost_mod += cost_mod;
    }

    printf("total cost = %.4lf (for bmu = %.4lf, for modifing som = %.4lf)\n", total_cost_bmu + total_cost_mod, total_cost_bmu, total_cost_mod);

    #ifdef USE_SYNTHETIC_DATA_ONLY
    work_for_mixing_data *work_test = new_work_for_mixing_data(ds_test, test_label_ref, 9, 9);
    #endif

    clock_gettime(CLOCK_METHOD, &tp1);

    // 5) 学習結果の利用（テストデータをマップしてラベルをカウントしてみる）
    // テストでは，weight を uint8 で表した compact_som を使って，スケッチによって BMU 選択を行う．

    #ifndef PIVOT_FILE
    // ANN を用いないで学習しているときには，compact_som をここで準備する．
    compact_som->grid_x = grid_x; compact_som->grid_y = grid_y;
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            for(int i = 0; i < FTR_DIM; i++) {
                double w = som->node[y][x].weight[i] + 0.5;
                compact_som->node[y][x].weight[i] = w < 0 ? 0 : (w > 255 ? 255 : (int)w); 
            }
            for(int i = 0; i < 10; i++) {
                compact_som->node[y][x].label_count[i] = 0; 
            }
            compact_som->node[y][x].selected = 0;
            compact_som->node[y][x].grid = (grid_t){y, x};
        }
    }
    #endif

    fprintf(stderr, "using learned SOM, test ... \n");
    for(int i = 0; i < NUM_TEST; i++) {
        // bmu = select_bmu_by_sketch(precise_som, compact_som, sos, pivot, input);
        #ifdef USE_SYNTHETIC_DATA_ONLY
            struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work_test);
            #ifdef TEST_BY_ANN_BMU_SELECTION
            grid_t bmu = select_bmu_by_sketch(NULL, compact_som, sos, synthetic_ftr_id->ftr);
            #else
            grid_t bmu = select_bmu_compact(compact_som, synthetic_ftr_id->ftr);
            #endif
            compact_som->node[bmu.y][bmu.x].label_count[synthetic_ftr_id->data_id.label]++;
        #else
            grid_t bmu = select_bmu_compact(compact_som, ds_test->ftr_id[i].ftr);
            compact_som->node[bmu.y][bmu.x].label_count[ds_test->ftr_id[i].data_id.data_num]++;
        #endif
        if(i % (NUM_TEST / 100) == 0) {
            fprintf(stderr, "TEST %4d%%\r", i * 100 / NUM_TEST);
        }
    }
    clock_gettime(CLOCK_METHOD, &tp2);
    double cost_test = e_time(&tp1, &tp2);
    printf("cost for test = %.4lf (%.2lf (millisec/test))\n", cost_test, 1000 * cost_test / NUM_TEST);
    printf("cost for mixing data = %.4lf\n", work_test->mixing_cost);

    // 最頻ラベル
    #ifdef PRINT_MOST_FREQUENT_LABELS
    printf("most frequent labels\n");
    #endif
    #ifdef OUTPUT_PPM_FILE
    int label_map[grid_x * grid_y];
    int j = 0;
    #endif
    int total_max_count = 0, total_count = 0;
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            #ifdef OUTPUT_PPM_FILE
            int max_label = 0;
            #endif
            int max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(compact_som->node[y][x].label_count[label] > max_count) {
                    #ifdef OUTPUT_PPM_FILE
                    max_label = label;
                    #endif
                    max_count = compact_som->node[y][x].label_count[label];
                }
                total_count += compact_som->node[y][x].label_count[label];
            }
            if(max_count > 0) {
                #ifdef OUTPUT_PPM_FILE
                label_map[j++] = max_label;
                #endif
                total_max_count += max_count;
                #ifdef PRINT_MOST_FREQUENT_LABELS
                printf("%d ", max_label);
                #endif
            } else {
                #ifdef OUTPUT_PPM_FILE
                label_map[j++] = -1;
                #endif
                #ifdef PRINT_MOST_FREQUENT_LABELS
                printf("* ");
                #endif
            }
        }
        #ifdef PRINT_MOST_FREQUENT_LABELS
        printf("\n");
        #endif
    }

    printf("total_max_count = %d, total_count = %d, correct classification rate = %.2lf%%\n", total_max_count, total_count, 100.0 * total_max_count / total_count);
    #ifdef OUTPUT_PPM_FILE
    save_label_map_ppm(OUTPUT_PPM_FILE, label_map, grid_x, grid_y);
    #endif

    #ifdef OUTPUT_SOM_FILE
    save_compact_som(OUTPUT_SOM_FILE, compact_som);
    #endif

    return 0;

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


