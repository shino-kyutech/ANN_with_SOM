// v8: バージョン統合後ライブラリ som.h, som.c に対応
// v5: DEEP1BおよびPUBMED23に対応
// v4: 学習済みSOMを読込んで追加学習させる機能を追加
//    学習済みSOMは，uint8の重みベクトルで保存している．
//    読込むときには，SOOM_DATA_TYPE で指定した型の重みベクトルに変換して使用する．
//    学習時には，float または double の重みを指定すること．
//    マクロ定数で，保存済み SOM が格納されたファイル名を INPUT_SOM_FILE で与える．
//    追加学習時には，サイズ拡張は行わないで，1ステージのみ実施する．
//    そのスケジュールは，.h で与えたもののでステージ番号 NUM_STAGES（0 から数える）で指定する．
// v3: 学習中は，doubleかfloatの重みベクトルのみを使用し，
//     スケッチを求めるための uint8 の重みベクトルを保持しない．
// 学習を関数化する．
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
#include SCHEDULE_FILE

int num_stages = sizeof(schedule)/sizeof(schedule[0]);

int main(int argc, char *argv[]) {
    #if defined(_OPENMP) && NUM_THREADS > 1
    omp_set_num_threads(NUM_THREADS);
    #endif
    // 学習データ読込み（複数の ftr ファイルからの読込みに対応）
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_train;
	ds_train = read_dataset_n(num_ftr_files, ftr_filename);
    fprintf(stderr, "read dataset for train OK: %s, ... , %s, total number of train dataset(s) = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 1], ds_train->num_data);
    #ifdef MNIST
    // ラベル別に参照できるように ref_list を作る．
    ref_list *ds_label_ref = make_label_reference(ds_train);
    fprintf(stderr, "make_label_reference for dataset OK\n");
    #else
    // ラベル情報がないデータセットでは ref_list を NULL にする．
    ref_list *ds_label_ref = NULL;
    fprintf(stderr, "make_label_reference is set to be NULL\n");
    #endif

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
    pivot_type *piv = NULL;     // 使用するときに pivot を代入する．

    // ANN-BMU のパラメータ
    printf("   NUM_K_FOR_BMU = %d, GRID_STRIDE = %d, GRID_STRIDE_EFFECTIVE = %d, REFINEMENT_STEPS = %d, REFINEMENT_STEPS_EFFECTIVE = %d, NUM_SEED_CANDIDATES = %d\n", 
                NUM_K_FOR_BMU, GRID_STRIDE, GRID_STRIDE_EFFECTIVE, REFINEMENT_STEPS, REFINEMENT_STEPS_EFFECTIVE, NUM_SEED_CANDIDATES);
    int grid_stride = GRID_STRIDE_EFFECTIVE;
    int num_candidates_by_filtering = NUM_K_FOR_BMU;
    int num_seeds = NUM_SEED_CANDIDATES;
    int refinement_steps = REFINEMENT_STEPS_EFFECTIVE;

    #if SOM_DATA_TYPE == DATA_DOUBLE
    fprintf(stderr, "SOM_DATA_TYPE = double, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_FLOAT
    fprintf(stderr, "SOM_DATA_TYPE = float, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_UINT8
    fprintf(stderr, "SOM_DATA_TYPE = uint8, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #else
    #error "Unknown SOM_DATA_TYPE"
    #endif

    // 学習済み SOM を使用するかどうかに応じて，som を準備する．
    int grid_x, grid_y;
    #ifdef INPUT_SOM_FILE
    // 作成済み SOM を読み込んでテストする．マップを作る．
    fprintf(stderr, "load som ... ");
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    som_t *som = new_som(0, 0); // weight と info は割り当てない．
    load_som_weight(INPUT_SOM_FILE, som); // ファイルから読み込むときに，weight は割り当てる．
    #ifdef INPUT_SOM_INFO_FILE
    load_som_info(INPUT_SOM_INFO_FILE, som);
    #else
    new_som_info(som);
    #endif
    grid_x = som->grid_x; grid_y = som->grid_y;
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));
    #else
    // SOM初期化
    grid_x = 9, grid_y = 9;
    som_t *som = new_som(grid_x, grid_y);
    init_som(ds_train, som);
    #endif

    // 合成データを使う準備をする．合成比は，固定しないで，ある範囲でランダムに選ぶようにした方がよい．
    // 固定合成比とするには，W1_MIN = W1_MAX とすればよい．
    fprintf(stderr, "mixing weight w1 : 1 (%d <= w1 <= %d)\n", W1_MIN, W1_MAX);
    work_for_mixing_data *work_train = new_work_for_mixing_data(ds_train, ds_label_ref, W1_MIN, W1_MAX);
    set_mode_of_mixing_data(work_train, 0);     // 同ラベルのデータから合成する．
    set_rng_for_mixing_data(work_train, SEED);  // 乱数の初期化

// ============================
// 改良版 学習ループ
// - BMU周辺だけ更新
// - 更新不要は h*eta が小さい場合スキップ
// ============================

    // num_stages = スケジュールファイル（.h）に定義されているステージ数．
    #ifdef NUM_STAGES
    if(NUM_STAGES < num_stages) num_stages = NUM_STAGES;
    #endif

    // 新規学習のときは，Stage 0, Stage 1, ... , で num_stages 個のステージを実行する．
    int start_stage = 0, final_stage = num_stages - 1;
    #ifdef INPUT_SOM_FILE
    // 追加学習のときは，実行するステージは一つだけで，NUM_STAGES個のステージの最終ステージ．
    start_stage = final_stage = num_stages - 1;
    #endif

    rng_t rng_state;
    rng_seed(&rng_state, (SEED + 1) * (SEED + 3)); // 乱数器（合成データとは，独立）
    #ifdef PIVOT_FILE
    int switch_ANN_at = 4; // ここのステージで ANN-BMU 選択に切り替える
    #endif
//    learning_stats log_stats = {0};

    double total_cost_bmu = 0, total_cost_update = 0;  // BMU 選択コスト，周辺ユニットの更新コストの合計
    printf("start stage = %d, final stage = %d\n", start_stage, final_stage);
    for(int stage = start_stage; stage <= final_stage; stage++) {
        #ifndef INPUT_SOM_FILE
        // 新規学習のときしか expand はしない
        if(stage > 0) {
            // 前段階の SOM から拡張．スケッチを持っているときは，expand_som で開放する．
            expand_som(som);
            // 大きくなっているので，再設定
            grid_x = som->grid_x; grid_y = som->grid_y;
            #ifdef PIVOT_FILE
            // swithc_ANN_at ステージ以降は，weight を uint8 で表した compact_som を使って，スケッチによって BMU 選択を行う．
            if(stage >= switch_ANN_at) {
                piv = pivot;
                // SOM ユニットのスケッチを求める（拡張前のスケッチも再計算するが，重複は4分の1程度なので，とりあえず放置）
                som->sketch = MALLOC(sizeof(sketch_type) * grid_y * grid_x);
                for(int y = 0; y < grid_y; y++) {
                    for(int x = 0; x < grid_x; x++) {
                        #if SOM_DATA_TYPE == DATA_DOUBLE
                        SKETCH_OF(som, y, x) = data_to_sketch_double(WEIGHT_OF(som, y, x), pivot);
                        #elif SOM_DATA_TYPE == DATA_FLOAT
                        SKETCH_OF(som, y, x) = data_to_sketch_float(WEIGHT_OF(som, y, x), pivot);
                        #elif SOM_DATA_TYPE == DATA_UINT8
                        SKETCH_OF(som, y, x) = data_to_sketch(WEIGHT_OF(som, y, x), pivot);
                        #endif
                    }
                }
            }
            #endif
        }
        #else
            #ifdef PIVOT_FILE
            // 追加学習時は，PIVOT_FILE が指定されていれば，スケッチを用いた ANN-BMU 選択を用いる．
            piv = pivot;
            som->sketch = MALLOC(sizeof(sketch_type) * grid_y * grid_x);
            for(int y = 0; y < grid_y; y++) {
                for(int x = 0; x < grid_x; x++) {
                    #if SOM_DATA_TYPE == DATA_DOUBLE
                    SKETCH_OF(som, y, x) = data_to_sketch_double(WEIGHT_OF(som, y, x), pivot);
                    #elif SOM_DATA_TYPE == DATA_FLOAT
                    SKETCH_OF(som, y, x) = data_to_sketch_float(WEIGHT_OF(som, y, x), pivot);
                    #elif SOM_DATA_TYPE == DATA_UINT8
                    SKETCH_OF(som, y, x) = data_to_sketch(WEIGHT_OF(som, y, x), pivot);
                    #endif
                }
            }
            #endif
        #endif
        printf("=== Stage %d: size = (%d, %d)\n", stage, grid_x, grid_y);
        Stats st = compute_neighbor_stats(som->weight, grid_y, grid_x);
        printf("Before: "); print_neighbor_stats(&st);
        #ifdef PIVOT_FILE
        if(stage >= switch_ANN_at)
            printf("   NUM_K_FOR_BMU = %d, GRID_STRIDE = %d, GRID_STRIDE_EFFECTIVE = %d, NUM_SEED_CAODIDATES = %d, REFINEMENT_STEPS = %d, REFINEMENT_STEPS_EFFECTIVE = %d\n", 
                NUM_K_FOR_BMU, GRID_STRIDE, GRID_STRIDE_EFFECTIVE, NUM_SEED_CANDIDATES, REFINEMENT_STEPS, REFINEMENT_STEPS_EFFECTIVE);
        #endif
        use_system("VmSize");
        som_train(som, work_train, &rng_state, piv, schedule[stage], grid_stride, num_candidates_by_filtering, num_seeds, refinement_steps);
        print_stats();
        print_som_info(som);
        Stats st2 = compute_neighbor_stats(som->weight, grid_y, grid_x);
        printf("After:  "); print_neighbor_stats(&st2);
        print_unit_length_stats(som);
        total_cost_bmu += STATS_RECORD.cost_bmu;
        total_cost_update += STATS_RECORD.cost_update;
    }

    printf("total cost = %.4lf (for bmu = %.4lf, for updating som = %.4lf)\n", total_cost_bmu + total_cost_update, total_cost_bmu, total_cost_update);

    #ifdef OUTPUT_SOM_FILE
    save_som_weight(OUTPUT_SOM_FILE, som);
    #endif
    #ifdef OUTPUT_SOM_INFO_FILE
    save_som_info(OUTPUT_SOM_INFO_FILE, som);
    #endif

    free_work_for_mixing_data(work_train);
    free_som(som);
    #ifdef PIVOT_FILE
    free_pivot(pivot);
    #endif
    free_dataset(ds_train);
    return 0;
}


