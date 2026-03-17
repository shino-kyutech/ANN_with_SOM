// 保存済みSOMの情報やユニット情報を表示する．
// INPUT_SOM_FILE が与えられていれば，SOM の隣接ユニット間距離の距離の統計を表示する．
// INPUT_SOM_INFO_FILE が与えられていれば，ユニットの選択情報などを表示する．

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "rng.h"
#include "ftr.h"
#include "e_time.h"
#include "som_v5.h"
#include "sketch.h"

int main(void) {
    // 学習済み SOM を使用するかどうかに応じて，som を準備する．
    int grid_x, grid_y;
    som_t *som = new_som(0, 0); // weight と info は割り当てない．

    #ifdef INPUT_SOM_FILE
    // 作成済み SOM を読み込む．
    fprintf(stderr, "load som ... ");
    struct timespec tp1, tp2;
    clock_gettime(CLOCK_METHOD, &tp1);
    load_som_weight(INPUT_SOM_FILE, som); // ファイルから読み込むときに，weight は割り当てる．
    grid_x = som->grid_x; grid_y = som->grid_y;
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));
    Stats st = compute_neighbor_stats(som->weight, grid_y, grid_x);
    printf("Stats of %s:\n", INPUT_SOM_FILE); print_neighbor_stats(&st);
    print_unit_length_stats(som);
    #endif

    #ifdef INPUT_SOM_INFO_FILE
    load_som_info(INPUT_SOM_INFO_FILE, som);
    print_som_info(som);
    #endif

    free_som(som);
    
    return 0;
}


