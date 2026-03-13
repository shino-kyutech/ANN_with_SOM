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

int main(int argc, char *argv[]) {
    // 1) テストデータ読み込み（複数の ftr ファイルからの読込みに対応）
    // （注意）MNISTの提供の学習用データ:    mnist_00.ftr, ... , mnist_05.ftr （各10,000件）
    //                   テスト用データ:    mnist_06.ftr （10,000件）
    //    学習用データから合成したデータ:    mnist_07.ftr, ... , mnist_99.ftr （各10,000件）
    // 実行時には，これらから連続する複数（一つでも可）のファイルのデータから合成してテストデータとして用いる．

    #if defined(_OPENMP) && NUM_THREADS > 1
    omp_set_num_threads(NUM_THREADS);
    #endif
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_test; // uchar のデータをそのまま読み込んだもの．
	ds_test = read_dataset_n(num_ftr_files, ftr_filename); // すべｔの ftr ファイルを test データとして読み込む．
    fprintf(stderr, "read dataset for test OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 1], ds_test->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *label_ref = make_label_reference(ds_test);
    fprintf(stderr, "make_label_reference OK\n");
    fprintf(stderr, "mixing weight w1 : 1 (%d <= w1 <= %d)\n", W1_MIN, W1_MAX);
    work_for_mixing_data *work_test = new_work_for_mixing_data(ds_test, label_ref, W1_MIN, W1_MAX);
    fprintf(stderr, "mixing mode = %d: %s\n", MIX_MODE, (MIX_MODE == 0 ? "same label" : (MIX_MODE == 1 ? "diffent label" : "any label")));
    set_mode_of_mixing_data(work_test, MIX_MODE); // mix data with same label
    set_rng_for_mixing_data(work_test, SEED);

    struct timespec tp1, tp2;
    int grid_x, grid_y;
    // 作成済み SOM を読み込んでテストする．マップを作る．
    fprintf(stderr, "load som ... ");
    clock_gettime(CLOCK_METHOD, &tp1);
    compact_som_t *compact_som = load_compact_som(INPUT_SOM_FILE);
    grid_x = compact_som->grid_x; grid_y = compact_som->grid_y;
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

    #ifdef INPUT_SOM_INFO_FILE
    // 保存されたテスト後情報（BMU選択回数，ラベル頻度）を読込んで，追加テストする
    fprintf(stderr, "load som info ... ");
    som_info_t *som_info = load_som_info(INPUT_SOM_INFO_FILE, grid_x, grid_y);
    fprintf(stderr, "OK\n");
    #else
    som_info_t *som_info = new_som_info(grid_x, grid_y);
    #endif

    #ifdef PIVOT_FILE
	#if defined(PARTITION_TYPE_QBP)
	pivot_type *pivot = new_pivot(QBP);
	#elif defined(PARTITION_TYPE_PQBP)
	pivot_type *pivot = new_pivot(PQBP);
	#endif
	read_pivot(PIVOT_FILE, pivot);
	fprintf(stderr, "read pivot OK\n");

    fprintf(stderr, "compute sketches for SOM weights ... ");
    sketch_of_som *sos = new_sketch_of_som(grid_y, grid_x);
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            SKETCH_OF_SOM(sos, y, x) = data_to_sketch(WEIGHT_OF(compact_som,y,x), pivot);
        }
    }
    fprintf(stderr, "OK\n");
    #endif

    #if NUM_TEST > 0 
        clock_gettime(CLOCK_METHOD, &tp1);
        // 5) 学習結果の利用（テストデータをマップしてラベルをカウントしてみる）
        fprintf(stderr, "using learned SOM, test ... \n");
        #ifdef REPORT_ANN_BMU
        bmu_correctly_selected = 0;
        bmu_correctly_selected_by_sketch = 0;
        #endif
        #if defined(PIVOT_FILE) && defined(ENABLE_STATS)
        num_modified_units = num_modified_sketches = 0;
        sum_qe = sum2_qe = 0;
        sum_qe_compact = sum2_qe_compact = 0;
        sum_qe_sketch = sum2_qe_sketch = 0;
        #endif
        #ifdef ENABLE_STATS
        enable_distance_count = 1;
        distance_computation_count = 0;
        double sum_dc = 0, sum2_dc = 0;
        #endif
        count_dead_units = grid_y * grid_x; 
        for(int i = 0; i < NUM_TEST; i++) {
            struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work_test);
            #ifdef ENABLE_STATS
            if(enable_distance_count) distance_computation_count = 0;
            #endif
            #ifdef PIVOT_FILE
            bmu_result_t bmu = select_bmu_by_sketch(NULL, compact_som, sos, pivot, synthetic_ftr_id->ftr);
            #else
            bmu_result_t bmu = select_bmu_compact(compact_som, synthetic_ftr_id->ftr);
            #endif
            #ifdef ENABLE_STATS
            if(enable_distance_count) {
                sum_dc += distance_computation_count;
                sum2_dc += (double)distance_computation_count * distance_computation_count;
            }
            #endif
            int info_idx = IDX_OF_Y_X(grid_x, bmu.grid.y, bmu.grid.x);
            if(synthetic_ftr_id->data_id.label < 10) {
                som_info[info_idx].label_count[synthetic_ftr_id->data_id.label]++;
            } else {
                som_info[info_idx].unknown_count++;
            }
            som_info[info_idx].selected++;
            som_info[info_idx].sum_qe += sqrt(bmu.qe);
            som_info[info_idx].sum2_qe += bmu.qe;
            if(som_info[info_idx].selected == 1) count_dead_units--;
            if(i % (NUM_TEST / 100) == 0) {
                fprintf(stderr, "TEST %4d%%\r", i * 100 / NUM_TEST);
            }
        }
        clock_gettime(CLOCK_METHOD, &tp2);
        double cost_test = e_time(&tp1, &tp2);
        #ifdef PIVOT_FILE
        printf("NUM_K_FOR_BMU = %d, ", NUM_K_FOR_BMU);
        #endif
        printf("GRID_STRIDE = %d, GRID_STRIDE_EFFECTIVE = %d, REFINEMENT_STEPS = %d, REFINEMENT_STEPS_EFFECTIVE = %d\n", 
                GRID_STRIDE, GRID_STRIDE_EFFECTIVE, REFINEMENT_STEPS, REFINEMENT_STEPS_EFFECTIVE);
        printf("NUM_SEED_CANDIDATES = %d, REFINEMENT_STEPS = %d, ", NUM_SEED_CANDIDATES, REFINEMENT_STEPS);

        printf("cost for test = %.4lf (%.2lf (millisec/test))\n", cost_test, 1000 * cost_test / NUM_TEST);
        printf("cost for mixing data = %.4lf\n", work_test->mixing_cost);

        #ifdef ENABLE_STATS
        double ave_qe;
        double std_qe;
        double ave_dc = sum_dc / NUM_TEST;
        double std_dc = sqrt(fabs(sum2_dc / NUM_TEST - ave_dc * ave_dc));
        printf("average of nubmer od distance computation = %.2lf (%.2lf)\n", ave_dc, std_dc);
        #ifndef PIVOT_FILE
        ave_qe = sum_qe_compact / NUM_TEST;
        std_qe = sqrt(fabs(sum2_qe_compact / NUM_TEST - ave_qe * ave_qe));
        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
        #else
        ave_qe = sum_qe_sketch / NUM_TEST;
        std_qe = sqrt(fabs(sum2_qe_sketch / NUM_TEST - ave_qe * ave_qe));
        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
        #endif

        #ifdef REPORT_ANN_BMU
        int num_refined = bmu_correctly_selected - bmu_correctly_selected_by_sketch;
        printf("number of test = %d, num_seed_caondidates = %d, correctly selected bmu's = %d (%.2lf%%), refined bmu's = %d (%.2lf%%)\n", 
            NUM_TEST, NUM_SEED_CANDIDATES, bmu_correctly_selected, 100.0 * bmu_correctly_selected / NUM_TEST,
            num_refined, 100.0 * num_refined / NUM_TEST);
        #endif
    //    #ifdef ENABLE_STATS
    //    double ave = (double)bmu_exp / bmu_refined;
    //    double stdev = sqrt((double)bmu_exp2 / bmu_refined - ave * ave); 
    //    printf("average number of refining steps = %.2lf, stdev = %.2lf\n", ave, stdev);
        #endif

    {
        int num_test = 0;
        int count_dead_units = 0;
        int unknown_count = 0;
        double sum_qe = 0, sum2_qe = 0;
        for(int y = 0; y < grid_y; y++) {
            for(int x = 0; x < grid_x; x++) {
                num_test += som_info[IDX_OF_Y_X(grid_x,y,x)].selected;
                count_dead_units += (som_info[IDX_OF_Y_X(grid_x,y,x)].selected == 0);
                unknown_count += som_info[IDX_OF_Y_X(grid_x,y,x)].unknown_count;
                sum_qe += som_info[IDX_OF_Y_X(grid_x,y,x)].sum_qe;
                sum2_qe += som_info[IDX_OF_Y_X(grid_x,y,x)].sum2_qe;
            }
        }
        double ave_qe = sum_qe / num_test;
        double std_qe = sqrt(fabs(sum2_qe / num_test - ave_qe * ave_qe));
        printf("number of test = %d\n", num_test);
        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);
    }
    #elif !defined(INPUT_SOM_INFO_FILE)
        #error "INPUT_SOM_INFO_FILE should be defined when NUM_TEST == 0"
    #else
        int num_test = 0;
        count_dead_units = 0;
        int unknown_count = 0;
        double sum_qe = 0, sum2_qe = 0;
        for(int y = 0; y < grid_y; y++) {
            for(int x = 0; x < grid_x; x++) {
                num_test += som_info[IDX_OF_Y_X(grid_x,y,x)].selected;
                count_dead_units += (som_info[IDX_OF_Y_X(grid_x,y,x)].selected == 0);
                unknown_count += som_info[IDX_OF_Y_X(grid_x,y,x)].unknown_count;
                sum_qe += som_info[IDX_OF_Y_X(grid_x,y,x)].sum_qe;
                sum2_qe += som_info[IDX_OF_Y_X(grid_x,y,x)].sum2_qe;
            }
        }
        double ave_qe = sum_qe / num_test;
        double std_qe = sqrt(fabs(sum2_qe / num_test - ave_qe * ave_qe));
        printf("number of test = %d\n", num_test);
        printf("QE = %.4lf, STD = %.4lf, dead units = %d (%.2lf%%)\n", ave_qe, std_qe, count_dead_units, 100.0 * count_dead_units / grid_y / grid_x);

    #endif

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

    // 最頻ラベル
    #ifdef PRINT_MOST_FREQUENT_LABELS
    printf("most frequent labels\n");
    #endif
    #ifdef OUTPUT_PPM_FILE
    int label_map[grid_x * grid_y];
    int j = 0;
    #endif
    #ifdef OUTPUT_VERY_ACTIVE_PPM_FILE
    int label_map_very_active[grid_x * grid_y]; // selected > ave + 0.5 * sigma
    int j_v = 0;
    #endif
    #ifdef OUTPUT_ACTIVE_PPM_FILE
    int label_map_active[grid_x * grid_y];      // ave - 0.5 * sigme < selected < ave + 0.5 * sigma
    int j_a = 0;
    #endif
    #ifdef OUTPUT_WEAK_PPM_FILE
    int label_map_weak[grid_x * grid_y];        // 0 < selected < ave - 0.5 * sigma
    int j_w = 0;
    #endif
    int total_max_count = 0, total_count = 0;
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            #ifdef OUTPUT_PPM_FILE
            int max_label = 0;
            #endif
            int max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(som_info[IDX_OF_Y_X(grid_x,y,x)].label_count[label] > max_count) {
                    #ifdef OUTPUT_PPM_FILE
                    max_label = label;
                    #endif
                    max_count = som_info[IDX_OF_Y_X(grid_x,y,x)].label_count[label];
                }
                total_count += som_info[IDX_OF_Y_X(grid_x,y,x)].label_count[label];
            }
            if(som_info[IDX_OF_Y_X(grid_x,y,x)].unknown_count) {
                if(som_info[IDX_OF_Y_X(grid_x,y,x)].unknown_count > max_count) {
                    #ifdef OUTPUT_PPM_FILE
                    max_label = 10; // unknown
                    #endif
                    max_count = som_info[IDX_OF_Y_X(grid_x,y,x)].unknown_count;
                }
                total_count += som_info[IDX_OF_Y_X(grid_x,y,x)].unknown_count;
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
            #ifdef OUTPUT_WEAK_PPM_FILE
            if(som_info[IDX_OF_Y_X(grid_x,y,x)].selected <= ave_selected - 0.5 * std_selected) {
                if(max_count > 0) {
                    label_map_weak[j_w++] = max_label;
                } else {
                    label_map_weak[j_w++] = -1;
                }
            } else {
                label_map_weak[j_w++] = -1;
            }
            #endif
            #ifdef OUTPUT_ACTIVE_PPM_FILE
            if(som_info[IDX_OF_Y_X(grid_x,y,x)].selected > ave_selected - 0.5 * std_selected && som_info[IDX_OF_Y_X(grid_x,y,x)].selected <= ave_selected + 0.5 * std_selected) {
                if(max_count > 0) {
                    label_map_active[j_a++] = max_label;
                } else {
                    label_map_active[j_a++] = -1;
                }
            } else {
                label_map_active[j_a++] = -1;
            }
            #endif
            #ifdef OUTPUT_VERY_ACTIVE_PPM_FILE
            if(som_info[IDX_OF_Y_X(grid_x,y,x)].selected > ave_selected + 0.5 * std_selected) {
                if(max_count > 0) {
                    label_map_very_active[j_v++] = max_label;
                } else {
                    label_map_very_active[j_v++] = -1;
                }
            } else {
                label_map_very_active[j_v++] = -1;
            }
            #endif
        }
        #ifdef PRINT_MOST_FREQUENT_LABELS
        printf("\n");
        #endif
    }

    printf("total_max_count = %d, total_count = %d, correct classification rate = %.2lf%%\n", total_max_count, total_count, 100.0 * total_max_count / total_count);

    #ifdef OUTPUT_PPM_FILE
    save_label_map_ppm(OUTPUT_PPM_FILE, label_map, grid_x, grid_y);
    #endif
    #ifdef OUTPUT_WEAK_PPM_FILE
    save_label_map_ppm(OUTPUT_WEAK_PPM_FILE, label_map_weak, grid_x, grid_y);
    #endif
    #ifdef OUTPUT_ACTIVE_PPM_FILE
    save_label_map_ppm(OUTPUT_ACTIVE_PPM_FILE, label_map_active, grid_x, grid_y);
    #endif
    #ifdef OUTPUT_VERY_ACTIVE_PPM_FILE
    save_label_map_ppm(OUTPUT_VERY_ACTIVE_PPM_FILE, label_map_very_active, grid_x, grid_y);
    #endif

    #ifdef OUTPUT_SOM_INFO_FILE
    save_som_info(OUTPUT_SOM_INFO_FILE, som_info, grid_x, grid_y);
    #endif

    free_som_info(som_info, grid_x, grid_y);
    free_compact_som(compact_som);
    free_label_reference(label_ref);

    return 0;
}


