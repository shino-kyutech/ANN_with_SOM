// FTR形式のデータファイルのヘッダ情報（要素サイズ，次元数，データ数）を表示するプログラム
// （使用例）info_FTR "filename.ftr"
// 
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "config.h"
#include "ftr.h"

int main(int argc, char *argv[])
{
	char *input_ftr_filename = argv[1];
    ftr_header_type header;
    file_handle fh = open_ftr_file(input_ftr_filename, &header);
    print_header(stderr, input_ftr_filename, &header);
    struct_ftr_id ftr_id;
    #ifndef MNIST
    get_ftr_id(fh, &header, 0, &ftr_id);
    auxi_type data_id_0 = ftr_id.data_id;
    get_ftr_id(fh, &header, header.num_data - 1, &ftr_id);
    auxi_type data_id_1 = ftr_id.data_id;
    #endif
    #ifdef DECAF
        printf("data_id[%d] = %lu, data_id[%d] = %lu\n", 0, data_id_0, header.num_data - 1, data_id_1);
    #elif defined(MNIST)
        int data_num;
        int label;
        for(int i = 0; i < 10; i++) {
            get_ftr_id(fh, &header, i, &ftr_id);
            data_num = ftr_id.data_id.data_num;
            label = ftr_id.data_id.label;
            printf("data_id[%d] = %d, label[%d] = %d\n", i, data_num, i, label);
        }
        for(int i = header.num_data - 10; i < header.num_data; i++) {
            get_ftr_id(fh, &header, i, &ftr_id);
            data_num = ftr_id.data_id.data_num;
            label = ftr_id.data_id.label;
            printf("data_id[%d] = %d, label[%d] = %d\n", i, data_num, i, label);
        }
    #else
        printf("data_id[%d] = %u, data_id[%d] = %u\n", 0, data_id_0, header.num_data - 1, data_id_1);
    #endif
    CLOSE(fh);

	return 0;
}
