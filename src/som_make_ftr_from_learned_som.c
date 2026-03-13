// 学習済み保存SOMをloadし，その重みベクトルを取り出して，FTR形式で保存する．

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
	if(argc != 3) {
		fprintf(stderr, "usage> %s <som_file> <output.ftr>\n", argv[0]);
		return 1;
	}
    char *som_file = argv[1];
    char *ftr_file = argv[2];

    struct timespec tp1, tp2;
    // 作成済み SOM を読み込む．
    compact_som_t *compact_som = new_compact_som();
    fprintf(stderr, "load som from %s ... ", som_file);
    clock_gettime(CLOCK_METHOD, &tp1);
    load_compact_som(som_file, compact_som);
    int grid_x = compact_som->grid_x; 
    int grid_y = compact_som->grid_y;
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

	ftr_header_type header;
	header.element_size = 1;
	header.data_dim = FTR_DIM;
	header.num_data = grid_x * grid_y;
	header.auxi_size = sizeof(auxi_type);

	FILE *fp;
	if((fp = fopen(ftr_file, "wb"))  == NULL) {
		fprintf(stderr, "cannot open ftr_file: file name = %s\n", ftr_file);
		return 1;
	}
	fprintf(stderr, "open ftr_file OK: file name = %s\n", ftr_file);
	fwrite(&header, 1, sizeof(ftr_header_type), fp);  // ヘッダ情報を書き出す

    struct_ftr_id ftr_id;
    ftr_id.data_id.label = 0;
    int data_num = 1000000;
    for (int y = 0; y < grid_y; y++) {
        for(int x = 0; x <grid_x; x++) {
            memcpy(ftr_id.ftr, compact_som->node[y][x].weight, sizeof(ftr_element_type) * FTR_DIM);
            ftr_id.data_id.data_num = data_num;
            if(fwrite(&ftr_id, sizeof(struct_ftr_id), 1, fp) != 1) {
                fprintf(stderr, "fwrite error (ftr_id):data num = %d\n", data_num);
                return -1;
            }
            data_num++;
        }
	}
    fclose(fp);
    fprintf(stderr, "written %d\n", data_num);

    return 0;
}


