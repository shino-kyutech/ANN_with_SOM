// v5: このプログラムの初代バージョン（v1, ... , v4 はない）
// データのスケッチを求めてファイルに保存する．
// １．必要なもの
// (2) データセット（.ftr）      　 （複数のftrファイルをmain関数の引数で与える）
// (3) ピボットファイル（.csv）     
// (5) 出力：スケッチファイル名（.sk）

/*
somを読込む．
ピボットを読込む．
データセットを読込む（ここでは，RAMに全部読み込む）．
バッチ型ANN-BMU選択を用いて，全データのBMUを求める．map_dataset
bmu_bktを作る．
bmu_bktを保存する．
*/

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <errno.h>
#include <unistd.h>
#include <sys/resource.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "parm.h"
#include "config.h"
#include "ftr.h"
#include "sketch.h"
#include "quick.h"
#include "bit_op.h"
#include "e_time.h"
#include "som_v5.h"

int main(int argc, char *argv[])
{
	int num_ftr_files = argc - 1;
	char **dataset_ftr_filename = argv + 1;

    fprintf(stderr, "open ftr files (filename = %s, num_files = %d)", dataset_ftr_filename[0], num_ftr_files);
    #ifndef BLOCK_SIZE
    #define BLOCK_SIZE 1000
    #endif
	struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, BATCH_SIZE); // block_size = 1 とする（まとめ読込みはしない）
    int num_data = mf->num_data;
    sketch_type *sketch = MALLOC(sizeof(sketch_type) * num_data);  
    
    // スケッチのためのピボットを準備する．
	char *pivot_file = PIVOT_FILE;
	#if defined(PARTITION_TYPE_QBP)
	pivot_type *pivot = new_pivot(QBP);
	#elif defined(PARTITION_TYPE_PQBP)
	pivot_type *pivot = new_pivot(PQBP);
	#endif
	read_pivot(pivot_file, pivot);
	fprintf(stderr, "read pivot OK: PJT_DIM = %d\n", PJT_DIM);

    char *sketch_file = SKETCH_FILE;
    make_sketch_of_dataset(mf, pivot, sketch);
    save_sketch(sketch_file, sketch, num_data);

    free_pivot(pivot);
    FREE(sketch, sizeof(sketch_type) * num_data);
    close_multi_ftr(mf);

    return 0;
}
