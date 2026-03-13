// v2: SOM を学習して，ファイルに保存する．ユニットの重みベクトルは uint8 で保存する．
// 学習およびテストで合成データを使用する（生データのオプションを廃止）
// 学習で使用する BMU 選択法のオプション：
// #ifndef PIVOT_FILE // ピボットが指定されていない
//      double の重みベクトルだけを使用する．（ANN-BMU 選択はしない）
// #else
//      uint8 の重みベクトルを用いた ANN-BMU 選択 ＋ double の重みベクトルを用いた近傍補正
// 学習途中の様子をステージ毎に表示する
//   ENABLE_STATS: Modified, QE および Dead
//      Modified 更新されたユニット数（スケッチ数）        
//      QE（Quantization Error，入力とBMUベクトルの距離）の平均と標準偏差を出力する
//      Deadユニット（一度もBMUに選ばれなかったもの）数とSOM総ユニット数に対する割合（％）
//   REPORT_ANN_BMU:      ANN-BMU 選択の正答率
// v1 の学習済みSOMでマップやppmを作るオプションは廃止．別アプリに移行
//     =>   som_test    保存したSOMを用いたテスト，マップを画像として出力（ppm）

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "rng.h"
#include "ftr.h"
#include "e_time.h"
#include "som.h"
#include "sketch.h"

typedef struct {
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
// 9ステージ: 513^2 や 1025^2 を目指して
SOMStage schedule[] = {
    {100, 0.6, 4.0},   // 9×9：初期種作り
    {200, 0.5, 4.5},   // 17×17
    {400, 0.3, 5.5},   // 33×33
    {800, 0.2, 6.5},   // 65×65
    {1600, 0.15, 3.75}, // 129×129 {1600, 0.15, 7.5} のsigma0を半分
    {3200, 0.08, 3.0},  // 257×257 {3200, 0.08, 9.0}（仕上げ） のsigma0を3分の1
//    {800,  0.05, 2.5},  // 513×513
//    {0,  0.05, 2.5},  // 513×513
    {6400,  0.05, 2.5},  // 513×513
    {12800, 0.03, 2.0},  // 1025×1025
    {1600, 0.02, 1.5}   // 2049×2049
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
    #if defined(_OPENMP) && NUM_THREADS > 1
    omp_set_num_threads(NUM_THREADS);
    #endif
    // 学習データ読込み（複数の ftr ファイルからの読込みに対応）
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_train;
	ds_train = read_dataset_n(num_ftr_files, ftr_filename);
    fprintf(stderr, "read dataset for train OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 2], ds_train->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *ds_label_ref = make_label_reference(ds_train);
    fprintf(stderr, "make_label_reference for dataset OK\n");

    #ifdef PIVOT_FILE
    // ピボット読込み
    #if defined(PARTITION_TYPE_QBP)
	pivot_type *pivot = new_pivot(QBP);
	#elif defined(PARTITION_TYPE_PQBP)
	pivot_type *pivot = new_pivot(PQBP);
	#endif
	read_pivot(PIVOT_FILE, pivot);
	fprintf(stderr, "read pivot OK\n");
    #endif

    struct timespec tp1, tp2;

    #if SOM_DATA_TYPE == DATA_DOUBLE
    fprintf(stderr, "SOM_DATA_TYPE = double, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_FLOAT
    fprintf(stderr, "SOM_DATA_TYPE = float, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_UINT8
    fprintf(stderr, "SOM_DATA_TYPE = uint8, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #else
    #error "Unknown SOM_DATA_TYPE"
    #endif

    // SOM初期化
    int grid_x = 9, grid_y = 9;
    som_t *som = new_som(grid_x, grid_y);
    init_som(ds_train, som);

    #ifdef PIVOT_FILE
    // compact_som（スケッチで用いる weight が uint8 のもの）
    compact_som_t *compact_som = new_compact_som(grid_x, grid_y);
    sketch_of_som *sos = NULL; // ここでは宣言のみ．
    #endif

    // 合成データを使う準備をする．合成比は，固定しないで，ある範囲でランダムに選ぶようにした方がよい．
    // 固定合成比とするには，W1_MIN = W1_MAX とすればよい．
    fprintf(stderr, "mixing weight w1 : 1 (%d <= w1 <= %d)\n", W1_MIN, W1_MAX);
    work_for_mixing_data *work_train = new_work_for_mixing_data(ds_train, ds_label_ref, W1_MIN, W1_MAX);
    set_mode_of_mixing_data(work_train, 0);
    set_rng_for_mixing_data(work_train, SEED);

// ============================
// 改良版 学習ループ
// - BMU周辺だけ更新
// - 更新不要は h*eta が小さい場合スキップ
// ============================

    #ifdef NUM_STAGES
    if(NUM_STAGES < num_stages) num_stages = NUM_STAGES;
    #endif

    double total_cost_bmu = 0, total_cost_mod = 0;  // BMU 選択コスト，周辺ユニットの更新コストの合計
    for(int stage = 0; stage < num_stages; stage++) {
        int epochs = schedule[stage].epochs;
        double eta0 = schedule[stage].eta0;
        double sigma0 = schedule[stage].sigma0;

        int switch_ANN_at = 3; // ここのステージで ANN-BMU 選択に切り替える

        if(stage > 0) {
            // 前段階の SOM から拡張
            som = expand_som(som);
            // 大きくなっているので，再設定
            grid_x = som->grid_x; grid_y = som->grid_y;
            #ifdef PIVOT_FILE
            // swithc_ANN_at ステージ以降は，weight を uint8 で表した compact_som を使って，スケッチによって BMU 選択を行う．
            if(stage >= switch_ANN_at) {
                // 通常のSOM（double の重み）を compact_som（uint8 の重み）にコピーする．
                if(compact_som != NULL) free_compact_som(compact_som);
                compact_som = new_compact_som(grid_x, grid_y);
                copy_som_to_compact_som(som, compact_som);
                // SOM ユニットのスケッチを求める（拡張前のスケッチも再計算するが，重複は4分の1程度なので，とりあえず放置）
                if(sos != NULL) free_sketch_of_som(sos);
                sos = new_sketch_of_som(grid_y, grid_x);
                for(int y = 0; y < grid_y; y++) {
                    for(int x = 0; x < grid_x; x++) {
                        SKETCH_OF_SOM(sos, y, x) = data_to_sketch(WEIGHT_OF(compact_som, y, x), pivot);
                    }
                }
            }
            #endif
        }
        // stage 内の学習2重ループでは，grid_x, grid_y が大きくなっているので，som_infoを新規設定しておく．
        som_info_t *som_info = new_som_info(grid_x, grid_y);
        printf("=== Stage %d: size = (%d, %d), epochs = %d, eta0 = %.3f, sigma0 = %.3f ===\n",
               stage, grid_x, grid_y, epochs, eta0, sigma0);
        #ifdef PIVOT_FILE
        if(stage >= switch_ANN_at)
            printf("   NUM_K_FOR_BMU = %d, GRID_STRIDE = %d, GRID_STRIDE_EFFECTIVE = %d, REFINEMENT_STEPS = %d, REFINEMENT_STEPS_EFFECTIVE = %d\n", 
                NUM_K_FOR_BMU, GRID_STRIDE, GRID_STRIDE_EFFECTIVE, REFINEMENT_STEPS, REFINEMENT_STEPS_EFFECTIVE);
        #endif

        #ifdef ENABLE_STATS
        num_modified_units = num_modified_sketches = 0;
        sum_qe = sum2_qe = 0;
        sum_qe_compact = sum2_qe_compact = 0;
        sum_qe_sketch = sum2_qe_sketch = 0;
        count_dead_units = grid_y * grid_x; 
        #endif
        #ifdef REPORT_ANN_BMU
        bmu_correctly_selected = 0;                 // 正しいbmuが選ばれた回数（補正後も含む）
        bmu_correctly_selected_by_sketch = 0;       // sketch filteringで正しいbmuが選ばれた回数（8近傍補正前）
        true_bmu_correctly_selected_by_sketch = 0;  // sketch filteringで真のbmuが選ばれた回数（8近傍補正前）
        true_bmu_correctly_selected = 0;            // 真のbmuが選ばれた回数（補正後も含む）
        bmu_refined = 0;                            // 8近傍補正で改良された回数（補正しても，正解でない場合も含む）
        bmu_exp = bmu_exp2 = 0;                     // 8近傍展開回数とその2乗の合計（平均と標準偏差を求めるため）
        #endif

        use_system("VmSize");

        double cost_bmu = 0, cost_mod = 0;
        int count_bmu = 0;                          // bmu選択回数
        for (int e = 0; e < epochs; e++) {
            double eta = exp_decay(eta0, e, epochs); // 学習率減衰
            double sigma = exp_decay(sigma0, e, epochs); // 近傍幅減衰
            // ここで NUM_SAMPLES 個の入力を学習させる．データはすべて合成データを使用．
            for (int sample_idx = 0; sample_idx < NUM_SAMPLES; sample_idx++) {
                struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work_train);
                ftr_element_type *input = synthetic_ftr_id->ftr;
                // BMU 選択
                bmu_result_t bmu;
                clock_gettime(CLOCK_METHOD, &tp1);
                #ifdef PIVOT_FILE
                if(stage >= switch_ANN_at) {
                    // swicth_ANN_at 以降は，スケッチによる ANN-BMU 選択を行う．
                    bmu = select_bmu_by_sketch(som, compact_som, sos, pivot, input);
                } else {
                    // サイズが小さいステージでは，ANN は使わない（かえって遅くなる）．
                    bmu = select_bmu(som, input);
                }
                #else
                bmu = select_bmu(som, input);
                #endif
                clock_gettime(CLOCK_METHOD, &tp2);
                cost_bmu += e_time(&tp1, &tp2);
                count_bmu++;

                // som_info（BMU に選ばれた回数）をカウントアップ
                int bmu_idx = IDX_OF_Y_X(grid_x,bmu.grid.y,bmu.grid.x);
                som_info[bmu_idx].selected++;
                if(som_info[bmu_idx].selected == 1) count_dead_units--;

                // --- ノード更新 ---
                clock_gettime(CLOCK_METHOD, &tp1);
                #ifdef PIVOT_FILE
                if(stage >= switch_ANN_at) {
                    modify_som_and_compact_som(som, compact_som, sos, pivot, bmu.grid, input, eta, sigma);
                } else {
                    modify_som(som, bmu.grid, input, eta, sigma);
                }
                #else
                modify_som(som, bmu, input, eta, sigma);
                #endif
                clock_gettime(CLOCK_METHOD, &tp2);
                cost_mod += e_time(&tp1, &tp2);
            } // sample loop
        }
        printf("epochs = %d, NUM_SAMPLES = %d, count_bmu = %d\n", epochs, NUM_SAMPLES, count_bmu);
        printf("cost for bmu = %.4lf (%.4lf (microsec/bmu)), cost for modifing som = %.4lf\n", cost_bmu,(double)1000000 * cost_bmu / count_bmu, cost_mod);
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
        #ifdef ENABLE_STATS
        printf("number of modified units = %d (%.2lf), number of modified sketches = %d (%.2lf)\n", 
            num_modified_units, (double)num_modified_units / (epochs * NUM_SAMPLES), num_modified_sketches, (double)num_modified_sketches / (epochs * NUM_SAMPLES));
        double ave_qe;
        double std_qe;
        #ifndef PIVOT_FILE
        ave_qe = sum_qe / count_bmu;
        std_qe = sqrt(fabs(sum2_qe / count_bmu - ave_qe * ave_qe));
        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
        #else
        if(stage < switch_ANN_at) {
            ave_qe = sum_qe / count_bmu;
            std_qe = sqrt(fabs(sum2_qe / count_bmu - ave_qe * ave_qe));
            printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
        } else {
//        ave_qe = sum_qe_compact / count_bmu;
//        std_qe = sqrt(fabs(sum2_qe_compact / count_bmu - ave_qe * ave_qe));
//        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
            ave_qe = sum_qe_sketch / count_bmu;
            std_qe = sqrt(fabs(sum2_qe_sketch / count_bmu - ave_qe * ave_qe));
            printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
        }
        #endif
        #endif
        #ifdef PRINT_BMU_SELECTED
        print_bmu_selected(som, NULL);
        #endif
        total_cost_bmu += cost_bmu;
        total_cost_mod += cost_mod;
        if(som_info != NULL) free_som_info(som_info, grid_x, grid_y);

    }

    printf("total cost = %.4lf (for bmu = %.4lf, for modifing som = %.4lf)\n", total_cost_bmu + total_cost_mod, total_cost_bmu, total_cost_mod);

    #ifdef OUTPUT_SOM_FILE
    save_compact_som(OUTPUT_SOM_FILE, compact_som);
    #endif

    return 0;
}


