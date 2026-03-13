// v1: 学習済み保存SOMをloadし，それにテストデータを与えてマップを作る．
// ただし，BMU検索を，通常の全数走査かスケッチを用いた近似NN検索によるBMU選択を用いる（オプションで切替）

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "e_time.h"
#include "som.h"
#include "sketch.h"

int main(int argc, char *argv[]) {
    // 1) テストデータ読み込み（複数の ftr ファイルからの読込みに対応）
    // （注意）MNISTの提供の学習用データ:    mnist_00.ftr, ... , mnist_05.ftr （各10,000件）
    //                   テスト用データ:    mnist_06.ftr （10,000件）
    //    学習用データから合成したデータ:    mnist_07.ftr, ... , mnist_99.ftr （各10,000件）
    // 実行時には，これらから連続する複数（一つでも可）のファイルのデータから合成してテストデータとして用いる．

	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_test; // uchar のデータをそのまま読み込んだもの．
	ds_test = read_dataset_n(num_ftr_files, ftr_filename); // すべｔの ftr ファイルを test データとして読み込む．
    fprintf(stderr, "read dataset for test OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 1], ds_test->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *label_ref = make_label_reference(ds_test);
    fprintf(stderr, "make_label_reference OK\n");
    // ラベルごとのデータ数を確認して，合計をチェック
    int chk_sum = 0;
    for(int i = 0; i < 10; i++) {
        fprintf(stderr, "number of data whose label is %d = %5d\n", i, label_ref[i].num);
        chk_sum += label_ref[i].num;
    }
    fprintf(stderr, "total number = %d\n", chk_sum);
    fprintf(stderr, "mixing weight w1 : 1 (%d <= w1 <= %d)\n", W1_MIN, W1_MAX);
    work_for_mixing_data *work_test = new_work_for_mixing_data(ds_test, label_ref, W1_MIN, W1_MAX);

    struct timespec tp1, tp2;
    int grid_x, grid_y;
    compact_som_t *compact_som = new_compact_som();
    // 作成済み SOM を読み込んでテストする．マップを作る．
    fprintf(stderr, "load som ... ");
    clock_gettime(CLOCK_METHOD, &tp1);
    load_compact_som(INPUT_SOM_FILE, compact_som);
    grid_x = compact_som->grid_x; grid_y = compact_som->grid_y;
    reset_bmu_selected(NULL, compact_som); // BMUとして選ばれた回数をリセット
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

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
            SKETCH_OF_SOM(sos, y, x) = data_to_sketch(compact_som->node[y][x].weight, pivot);
        }
    }
    fprintf(stderr, "OK\n");
    #endif

    clock_gettime(CLOCK_METHOD, &tp1);

    // 5) 学習結果の利用（テストデータをマップしてラベルをカウントしてみる）
    fprintf(stderr, "using learned SOM, test ... \n");
    #ifdef COMPARE_BMU_METHODS
    bmu_correctly_selected = 0;
    bmu_correctly_selected_by_sketch = 0;
    #endif
    #if defined(PIVOT_FILE) && defined(ENABLE_STATS)
    bmu_cnt = bmu_exp = bmu_exp2 = 0;
    bmu_refined = 0;
    #endif
    for(int i = 0; i < NUM_TEST; i++) {
        struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work_test);
        #ifdef PIVOT_FILE
        grid_t bmu = select_bmu_by_sketch(compact_som, sos, pivot, synthetic_ftr_id->ftr);
        #ifdef ENABLE_STATS
        bmu_cnt++;
        #endif
        #else
        grid_t bmu = select_bmu_compact(compact_som, synthetic_ftr_id->ftr);
        #endif
        compact_som->node[bmu.y][bmu.x].label_count[synthetic_ftr_id->data_id.label]++;
        if(i % (NUM_TEST / 100) == 0) {
            fprintf(stderr, "TEST %4d%%\r", i * 100 / NUM_TEST);
        }
    }
    clock_gettime(CLOCK_METHOD, &tp2);
    double cost_test = e_time(&tp1, &tp2);
    printf("cost for test = %.4lf (%.2lf (millisec/test))\n", cost_test, 1000 * cost_test / NUM_TEST);
    printf("cost for mixing data = %.4lf\n", work_test->mixing_cost);
    #ifdef COMPARE_BMU_METHODS
    printf("number of test = %d, correctly selected bmu's = %d (%.2lf%%), refined bmu's = %d (%.2lf%%)\n", 
        NUM_TEST, bmu_correctly_selected, 100.0 * bmu_correctly_selected / NUM_TEST,
        bmu_correctly_selected_by_sketch, 100.0 * bmu_correctly_selected_by_sketch / NUM_TEST);
    #endif
    #ifdef ENABLE_STATS
    double ave = (double)bmu_exp / bmu_refined;
    double stdev = sqrt((double)bmu_exp2 / bmu_refined - ave * ave); 
    printf("average number of refining steps = %.2lf, stdev = %.2lf\n", ave, stdev);
    #endif

    // 最頻ラベル
    #ifdef PRINT_MOST_FREQUENT_LABELS
    printf("most frequent labels\n");
    #endif
    int label_map[grid_x * grid_y];
    int j = 0;
    int total_max_count = 0, total_count = 0;
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            int max_label = 0;
            int max_count = 0;
            for(int label = 0; label < 10; label++) {
                if(compact_som->node[y][x].label_count[label] > max_count) {
                    max_label = label;
                    max_count = compact_som->node[y][x].label_count[label];
                }
                total_count += compact_som->node[y][x].label_count[label];
            }
            if(max_count > 0) {
                label_map[j++] = max_label;
                total_max_count += max_count;
                #ifdef PRINT_MOST_FREQUENT_LABELS
                printf("%d ", max_label);
                #endif
            } else {
                label_map[j++] = -1;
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
    save_label_map_ppm(OUTPUT_PPM_FILE, label_map, grid_x, grid_y);

    free_compact_som(compact_som);
    free_label_reference(label_ref);

    return 0;
}


