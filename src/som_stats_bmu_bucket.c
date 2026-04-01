// BMU BUCKET を読込んで，統計情報を調べる

#include <stdio.h>
//#include <string.h>
#include <stdlib.h>
//#include <stdint.h>
//#include <errno.h>
//#include <unistd.h>
//#include <sys/resource.h>
//#include <math.h>
//#include <time.h>
//#include <omp.h>
#include "parm.h"
#include "config.h"
//#include "ftr.h"
//#include "sketch.h"
#include "smap.h"
//#include "quick.h"
//#include "bit_op.h"
//#include "e_time.h"
#include "som_v6.h"

int main(int argc, char *argv[])
{
	int num_ftr_files = argc - 1;
    if(num_ftr_files != 1) return 1;
	char *bmu_bkt_file = argv[1];

    // バケット表のヘッダ読み込み（SOMのユニット数を調べる）
    int num_data, num_units;
    get_bmu_bkt_header(bmu_bkt_file, &num_data, &num_units);

    // BMU バケット表を読込む
    int *bmu_idx_sorted = malloc(sizeof(int) * num_data);
    int *bkt = malloc(sizeof(int) * (num_units + 2));
    load_bmu_bkt(bmu_bkt_file, num_data, num_units, bmu_idx_sorted, bkt);

    // BMU-BKT の統計情報を表示する．
    stats_bmu_bkt(num_data, num_units, bkt);
    free(bmu_idx_sorted);
    free(bkt);

    return 0;
}
