// MNIST のオリジナルデータから作成した ftr ファイル：
// 学習用   6万件: mnist_00.ftr, mnist_01.ftr, ... , mnist_05.ftr
// テスト用 1万v1: mnist_06.ftr
// これをもとに，合成データを作成して，mnist_07.ftr, ... , mnist_99.ftr を作る．合計で100万件にする．
// 合成比は，9:1 ～ 49:1 からランダムに選ぶ．
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ftr.h"
#include "e_time.h"

//#define USE_SYNTHETIC_DATA_ONLY

/*============================
  メイン関数
==============================*/

int main(int argc, char *argv[]) {
    // 1) 合成元のデータ読み込み（複数の ftr ファイルからの読込みに対応）
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_train = read_dataset_n(num_ftr_files, ftr_filename);
    fprintf(stderr, "read dataset for train OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 1], ds_train->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *ds_label_ref = make_label_reference(ds_train);
    fprintf(stderr, "make_label_reference for dataset OK\n");
    // ラベルごとのデータ数を確認して，合計をチェック
    int chk_sum = 0;
    for(int i = 0; i < 10; i++) {
        fprintf(stderr, "number of data whose label is %d = %5d\n", i, ds_label_ref[i].num);
        chk_sum += ds_label_ref[i].num;
    }
    fprintf(stderr, "total number = %d\n", chk_sum);

    int synthetic_file_size = 10000;
    int offset = ds_train->num_data;
    int start_file_num = 7;
    int final_file_num = 99;
    char output_ftr_filename[50] = "mnist_xx.ftr";
    ftr_header_type header = {sizeof(ftr_element_type), FTR_DIM, 10000, sizeof(auxi_type)};

    int data_num = offset;
    for(int fn = start_file_num; fn <= final_file_num; fn++) {
//        fprintf(stderr, "output ftr = %s\n", output_ftr_filename); getchar();
        output_ftr_filename[6] = '0' + fn / 10;
        output_ftr_filename[7] = '0' + fn % 10;
//        fprintf(stderr, "output ftr = %s\n", output_ftr_filename); getchar();
        FILE *fp = fopen(output_ftr_filename,"wb");
        if(fp == NULL) {
            fprintf(stderr, "cannot fopen %s\n", output_ftr_filename);
        }
        fprintf(stderr, "fopen %s OK\n", output_ftr_filename);

        fwrite(&header, sizeof(ftr_header_type), 1, fp);

        for(int i = 0; i < synthetic_file_size; i++, data_num++) {
            int w = random() % 41 + 9;
            struct_ftr_id *synthetic_ftr_id = make_mixed_data(ds_train, ds_label_ref, w, 1);
            synthetic_ftr_id->data_id.data_num = data_num;
            fwrite(synthetic_ftr_id, sizeof(struct_ftr_id), 1, fp);
            FREE(synthetic_ftr_id, sizeof(struct_ftr_id));
        }
        fclose(fp);
        fprintf(stderr, "written %s\n", output_ftr_filename);
    }

    return 0;
}
