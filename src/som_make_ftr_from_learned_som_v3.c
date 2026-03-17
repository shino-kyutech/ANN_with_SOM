// 学習済み保存SOMをloadし，その重みベクトルを取り出して，FTR形式で保存する．

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "e_time.h"
#include "som_v5.h"
#include "rng.h"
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
    som_t *som = new_som(0, 0); // weight や info は割り当てない．
    fprintf(stderr, "load som from %s ... ", som_file);
    clock_gettime(CLOCK_METHOD, &tp1);
    load_som_weight(som_file, som);
    const int W = som->grid_x; 
    const int H = som->grid_y;
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

	ftr_header_type header;
	header.element_size = 1;
	header.data_dim = FTR_DIM;
	header.num_data = W * H;
	header.auxi_size = sizeof(auxi_type);

	FILE *fp;
	if((fp = fopen(ftr_file, "wb"))  == NULL) {
		fprintf(stderr, "cannot open ftr_file: file name = %s\n", ftr_file);
		return 1;
	}
	fprintf(stderr, "open ftr_file OK: file name = %s\n", ftr_file);
	fwrite(&header, 1, sizeof(ftr_header_type), fp);  // ヘッダ情報を書き出す

    struct_ftr_id ftr_id;
    #ifdef MINIST
    ftr_id.data_id.label = 0;
    #endif
    int data_num = 10000000;
    for (int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            memcpy(ftr_id.ftr, WEIGHT_OF(som, y, x), sizeof(vec_t));
            #ifdef MNIST
            ftr_id.data_id.data_num = data_num;
            #else
            ftr_id.data_id = data_num;
            #endif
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


