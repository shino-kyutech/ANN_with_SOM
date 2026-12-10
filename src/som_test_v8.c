// v8: SOM用ライブラリ統合対応（som.h, som.c）
// v7: MNIST 以外（PUBMED23, DEEP1B, ... ) 対応
//     学習（som_train_vxx.c）やライブラリ（som_vxx.c, som_vxx.h）は，v5 なので注意
// v6: バッチ処理（スケッチのGraycode順ソートを用いるヒルベルト森（風）のフィルタリングを使用）
// v5: スケッチフィルタリングに列挙法を用いるオプションを設けた．
// ただし，列挙法のフィルタリングではシングルスレッドのみを用いること．ENUMERATION_BY_SINGLE_THREAD_ONLY を定義しておくこと．
// v4: マップにバッチ処理モードを設けた．
// v2: 学習済み保存SOMをloadし，それにテストデータを与えてマップを作る．
//   som_train_v2 としたので，それに伴う関数群やマクロ制御に対応するように．
// ただし，BMU検索を，通常の全数走査かスケッチを用いた近似NN検索によるBMU選択を用いる（オプションで切替）

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "ftr.h"
#include "rng.h"
#include "e_time.h"
#include "som.h"
#include "sketch.h"
#include "bit_op.h"

#ifdef INPUT_BMU_FILE
bmu_result_t pre_true_bmu;   // 事前に求めておいた BMU を代入しておいて，select_bmu や select_bmu_by_sketch での評価で使用する．
#endif

int main(int argc, char *argv[]) {
    // 1) テストデータ読み込み（複数の ftr ファイルからの読込みに対応）
    // （注意）MNISTの提供の学習用データ:    mnist_00.ftr, ... , mnist_05.ftr （各10,000件）
    //                   テスト用データ:    mnist_06.ftr （10,000件）
    //    学習用データから合成したデータ:    mnist_07.ftr, ... , mnist_99.ftr （各10,000件）
    // 実行時には，これらから連続する複数（一つでも可）のファイルのデータから合成してテストデータとして用いる．

    #if SOM_DATA_TYPE == DATA_DOUBLE
    fprintf(stderr, "SOM_DATA_TYPE = double, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_FLOAT
    fprintf(stderr, "SOM_DATA_TYPE = float, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_UINT8
    fprintf(stderr, "SOM_DATA_TYPE = uint8, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #else
    #error "Unknown SOM_DATA_TYPE"
    #endif

    #if defined(_OPENMP) && NUM_THREADS > 1
    omp_set_num_threads(NUM_THREADS);
    #endif
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_test; // uchar のデータをそのまま読み込んだもの．
	ds_test = read_dataset_n(num_ftr_files, ftr_filename); // すべｔの ftr ファイルを test データとして読み込む．
    fprintf(stderr, "read dataset for test OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 1], ds_test->num_data);
    #ifdef MNIST
    // ラベル別に参照できるように ref_list を作る．
    ref_list *label_ref = make_label_reference(ds_test);
    fprintf(stderr, "make_label_reference OK\n");
    #else
    // ラベル情報がないデータセットでは ref_list を NULL にする．
    ref_list *label_ref = NULL;
    fprintf(stderr, "make_label_reference is set to be NULL\n");
    #endif
    fprintf(stderr, "mixing weight w1 : 1 (%d <= w1 <= %d)\n", W1_MIN, W1_MAX);
    work_for_mixing_data *work_test = new_work_for_mixing_data(ds_test, label_ref, W1_MIN, W1_MAX);
    #ifdef MNIST
    fprintf(stderr, "mixing mode = %d: %s\n", MIX_MODE, (MIX_MODE == 0 ? "same label" : (MIX_MODE == 1 ? "diffent label" : "any label")));
    set_mode_of_mixing_data(work_test, MIX_MODE); // mix data with same label
    #endif
    set_rng_for_mixing_data(work_test, SEED);

    struct timespec tp1, tp2;
    int grid_x, grid_y, W, H;
    // 作成済み SOM を読み込んでテストする．マップを作る．
    fprintf(stderr, "load som ... ");
    clock_gettime(CLOCK_METHOD, &tp1);
    som_t *som = new_som(0, 0); // weight と info は割り当てない．
    load_som_weight(INPUT_SOM_FILE, som); // ファイルから読み込むときに，weight は割り当てる．
    new_som_info(som);
    grid_x = W = som->grid_x; grid_y = H = som->grid_y;
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

    #ifdef SHUFFLE_WEIGHTS
    fprintf(stderr, "SHUFFLE WEIGHTS ");
    shuffle_weights(som);
    fprintf(stderr, "OK\n");
    #endif

    Stats s = compute_neighbor_stats(som->weight, grid_y, grid_x);
    print_neighbor_stats(&s);

    #ifdef INPUT_SOM_INFO_FILE
    // 保存されたテスト後情報（BMU選択回数，ラベル頻度）を読込んで，追加テストする
    fprintf(stderr, "load som info ... ");
    load_som_info(INPUT_SOM_INFO_FILE, som);
    int num_last_selected = 0, num_last_live_units = 0;
    for(int y = 0; y < H; y++) 
        for(int x = 0; x < W; x++) {
            num_last_selected += INFO_OF(som, y, x).selected;
            num_last_live_units += INFO_OF(som, y, x).selected > 0;
        }
    fprintf(stderr, "OK. number of inputs of last training = %d, number of dead units = %d (%.2lf%%)\n", 
        num_last_selected, H * W - num_last_live_units, 100.0 * (H * W - num_last_live_units) / (H * W));
    #endif

    #ifdef INPUT_BMU_FILE
    bmu_result_t *input_bmu = MALLOC(sizeof(bmu_result_t) * NUM_TEST);
    load_bmu(INPUT_BMU_FILE, input_bmu, NUM_TEST, W1_MIN, W1_MAX, MIX_MODE, SEED);
    #endif

    pivot_type *pivot = NULL;
    int num_k = 0;
    #ifdef PIVOT_FILE
        num_k = NUM_K_FOR_BMU;
        #if defined(PARTITION_TYPE_QBP)
        pivot = new_pivot(QBP);
        #elif defined(PARTITION_TYPE_PQBP)
        pivot = new_pivot(PQBP);
        #endif
        read_pivot(PIVOT_FILE, pivot);
        fprintf(stderr, "read pivot OK\n");

        fprintf(stderr, "compute sketches for SOM weights ... ");
        som->sketch = MALLOC(sizeof(sketch_type) * grid_y * grid_x);
        #if defined(_OPENMP) && NUM_THREADS > 1
        #pragma omp parallel for
        #endif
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
        fprintf(stderr, "OK\n");
        #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
            make_bitcnt_tbl(8);
            fprintf(stderr, "make bucket for sketches of som ... ");
            som->bkt = new_bucket_for_som(som, GRID_STRIDE_EFFECTIVE);
            som->que = MALLOC(sizeof(struct_que_c2_n));
            fprintf(stderr, "OK\n");
            int num_ne = 0;
            double sum_bs = 0, sum2_bs = 0;
            int num_sk = (1ULL << PJT_DIM);
            printf("number of all sketches = %d (PJT_DIM = %d)\n", num_sk, PJT_DIM);
            int chk_num_sk = 0;
            for(sketch_type sk = 0; sk < (1ULL << PJT_DIM); sk++) {
                int bs = som->bkt->bkt[sk + 1] - som->bkt->bkt[sk];
                chk_num_sk += bs;
                sum_bs += bs; sum2_bs += (double) bs * bs;
                num_ne += (bs != 0);
            }
            double ave_bs = sum_bs / num_ne;
            double std_bs = sqrt(sum2_bs / num_ne - ave_bs * ave_bs);
            printf("number of nonempty buckets = %d, ave of nonempty bucket size = %.2lf, stdev = %.2lf, chk_num_sk = %d\n", num_ne, ave_bs, std_bs, chk_num_sk);
        #endif
    #endif

    #if NUM_TEST > 0 
        clock_gettime(CLOCK_METHOD, &tp1);
        // 5) 学習結果の利用（テストデータをマップしてラベルをカウントしてみる）
        fprintf(stderr, "using learned SOM, test ... \n");
        #ifdef ENABLE_STATS
        SOMStage schedule = {.epochs = 1, .num_inputs = NUM_TEST, .eta0 = 0, .sigma0 = 0};
        reset_stats(schedule, W, H);
        STATS_RECORD.enable_distance_computation_count = 1;
        #endif
        #ifdef INPUT_SOM_INFO_FILE
        STATS_RECORD.num_live_units = num_last_live_units;
        #endif

        #ifndef BATCH_SIZE

        #ifdef OUTPUT_BMU_FILE
        // 求めたBMUをファイルに出力するので，
        bmu_result_t *bmu_buff = MALLOC(sizeof(bmu_result_t) * NUM_TEST);
        #endif

        for(int i = 0; i < NUM_TEST; i++) {
            struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work_test);
            struct timespec tp3, tp4;
            clock_gettime(CLOCK_METHOD, &tp3);
            #ifdef INPUT_BMU_FILE
            pre_true_bmu = input_bmu[i];
            #endif
            bmu_result_t bmu;
            if(GRID_STRIDE_EFFECTIVE < -1) {
                bmu = select_bmu_by_shrinking_grid_stride(som, synthetic_ftr_id->ftr, i, - GRID_STRIDE_EFFECTIVE, 
                    NUM_SEED_CANDIDATES, REFINEMENT_STEPS_EFFECTIVE, pivot, num_k);
            } else if(pivot != NULL) {
                bmu = select_bmu_by_sketch(som, synthetic_ftr_id->ftr, pivot, GRID_STRIDE_EFFECTIVE, num_k, NUM_SEED_CANDIDATES, REFINEMENT_STEPS_EFFECTIVE);
            } else {
                bmu = select_bmu(som, synthetic_ftr_id->ftr, GRID_STRIDE_EFFECTIVE, NUM_SEED_CANDIDATES, REFINEMENT_STEPS_EFFECTIVE);
            }
            clock_gettime(CLOCK_METHOD, &tp4);
            STATS_RECORD.cost_bmu += e_time(&tp3, &tp4);
            #ifdef OUTPUT_BMU_FILE
            bmu_buff[i] = bmu;
            #endif
            // bmu の info（BMU に選ばれた回数やQE）を記録
            int bmu_idx = IDX_OF_Y_X(W, bmu.grid.y, bmu.grid.x);
            som->info[bmu_idx].selected++;
            if(som->info[bmu_idx].selected == 1) STATS_RECORD.num_live_units++;
            som->info[bmu_idx].sum2_qe += bmu.qe;
            som->info[bmu_idx].sum_qe += sqrt(bmu.qe);
            #ifdef MNIST
            if(synthetic_ftr_id->data_id.label < 10) {
                som->info[bmu_idx].label_count[synthetic_ftr_id->data_id.label]++;
            } else {
                som->info[bmu_idx].unknown_count++;
            }
            #endif
            if(NUM_TEST >= 100 && i % (NUM_TEST / 100) == 0) {
                fprintf(stderr, "TEST %4d%%\r", i * 100 / NUM_TEST);
            }
        }
        #else
        map_data_batch_using_graycode_sort(som, work_test, NUM_TEST, pivot);
        #endif
        print_stats();
        clock_gettime(CLOCK_METHOD, &tp2);
        double cost_test = e_time(&tp1, &tp2);
        #ifdef PIVOT_FILE
        printf("NUM_K_FOR_BMU = %d, ", NUM_K_FOR_BMU);
        #endif
        printf("GRID_STRIDE = %d, GRID_STRIDE_EFFECTIVE = %d, REFINEMENT_STEPS = %d, REFINEMENT_STEPS_EFFECTIVE = %d\n", 
                GRID_STRIDE, GRID_STRIDE_EFFECTIVE, REFINEMENT_STEPS, REFINEMENT_STEPS_EFFECTIVE);
        printf("NUM_SEED_CANDIDATES = %d, REFINEMENT_STEPS = %d, ", NUM_SEED_CANDIDATES, REFINEMENT_STEPS);
        #ifdef BATCH_SIZE
        printf("BATCH SIZE = %d, NUM_SORTS = %d, NUM_AROUND = %d\n", BATCH_SIZE, NUM_SORTS, NUM_AROUND);
        #endif
        printf("cost for test = %.4lf (%.2lf (millisec/test))\n", cost_test, 1000 * cost_test / NUM_TEST);
        printf("cost for mixing data = %.4lf\n", work_test->mixing_cost);
    #elif !defined(INPUT_SOM_INFO_FILE)
        #error "INPUT_SOM_INFO_FILE should be defined when NUM_TEST == 0"
    #else
    {
        int num_test = 0;
        int count_dead_units = 0;
        int unknown_count = 0;
        double sum_qe = 0, sum2_qe = 0;
        for(int y = 0; y < grid_y; y++) {
            for(int x = 0; x < grid_x; x++) {
                num_test += som->info[IDX_OF_Y_X(grid_x,y,x)].selected;
                count_dead_units += (som->info[IDX_OF_Y_X(grid_x,y,x)].selected == 0);
                unknown_count += som->info[IDX_OF_Y_X(grid_x,y,x)].unknown_count;
                sum_qe += som->info[IDX_OF_Y_X(grid_x,y,x)].sum_qe;
                sum2_qe += som->info[IDX_OF_Y_X(grid_x,y,x)].sum2_qe;
            }
        }
        double ave_qe = sum_qe / num_test;
        double std_qe = sqrt(fabs(sum2_qe / num_test - ave_qe * ave_qe));
        printf("number of test = %d\n", num_test);
        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
    }
    #endif
/*
    // BMU 選択頻度の統計
    double sum_selected = 0, sum2_selected = 0;
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            sum_selected += som_info[IDX_OF_Y_X(grid_x,y,x)].selected;
            sum2_selected += som_info[IDX_OF_Y_X(grid_x,y,x)].selected * som_info[IDX_OF_Y_X(grid_x,y,x)].selected;
        }
    }
    int num_active_units = grid_x * grid_y - count_dead_units;
    double ave_selected = sum_selected / num_active_units;
    double std_selected = sqrt(fabs(sum2_selected / num_active_units - ave_selected * ave_selected));
    printf("averege number of non-dead selected = %.2lf (std = %.2lf)\n", ave_selected, std_selected);
*/
//#define PRINT_MOST_FREQUENT_LABELS
#ifdef MNIST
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
                if(INFO_OF(som, y, x).label_count[label] > max_count) {
                    #ifdef OUTPUT_PPM_FILE
                    max_label = label;
                    #endif
                    max_count = INFO_OF(som, y, x).label_count[label];
                }
                total_count += INFO_OF(som, y, x).label_count[label];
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
/*
            if(som->info[IDX_OF_Y_X(grid_x,y,x)].unknown_count) {
                if(som->info[IDX_OF_Y_X(grid_x,y,x)].unknown_count > max_count) {
                    #ifdef OUTPUT_PPM_FILE
                    max_label = 10; // unknown
                    #endif
                    max_count = som->info[IDX_OF_Y_X(grid_x,y,x)].unknown_count;
                }
                total_count += som->info[IDX_OF_Y_X(grid_x,y,x)].unknown_count;
            }
*/

    printf("total_max_count = %d, total_count = %d, correct classification rate = %.2lf%%\n", total_max_count, total_count, 100.0 * total_max_count / total_count);
    print_som_info(som);
    #ifdef OUTPUT_PPM_FILE
    save_label_map_ppm(OUTPUT_PPM_FILE, label_map, grid_x, grid_y);
    #endif
#endif

    #ifdef HEATMAP_PPM_FILE
    save_bmu_freq_map_ppm(HEATMAP_PPM_FILE, som);
    #endif

    #ifdef OUTPUT_SOM_INFO_FILE
    save_som_info(OUTPUT_SOM_INFO_FILE, som);
    #endif

    #ifdef OUTPUT_BMU_FILE
    save_bmu(OUTPUT_BMU_FILE, bmu_buff, NUM_TEST, W1_MIN, W1_MAX, MIX_MODE, SEED);
    #endif
//    print_bmu_histogram_bar(som, 50);

    free_dataset(ds_test);
    free_work_for_mixing_data(work_test);
    free_som(som);
    #ifdef MNIST
    free_label_reference(label_ref);
    #endif
    #ifdef PIVOT_FILE
    free_pivot(pivot);
    #endif

    return 0;
}


