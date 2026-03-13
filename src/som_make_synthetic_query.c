// MNIST のオリジナルデータから作成した ftr ファイル：
// 学習用   6万件: mnist_00.ftr, mnist_01.ftr, ... , mnist_05.ftr
// テスト用 1万v1: mnist_06.ftr
// これをもとに，合成データを作成して，mnist_07.ftr, ... , mnist_99.ftr を作る．合計で100万件にする．
// 合成比は，9:1 ～ 49:1 からランダムに選ぶ．
// AIR でのピボット探索で用いる質問は，元のテストデータ（mnist_06.ftr）から合成して，
// 1000件ずつの mnist_query_00.ftr ～ mnist_query_09.ftr を作る．
// 合成した質問の data_num は，200万から順に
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
	struct_dataset *ds_test = read_dataset_n(num_ftr_files, ftr_filename);
    fprintf(stderr, "read dataset for test OK: %s, ... , %s, total number of test data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 1], ds_test->num_data);
    // ラベル別に参照できるように ref_list を作る．
    ref_list *test_label_ref = make_label_reference(ds_test);
    fprintf(stderr, "make_label_reference for test data OK\n");
    // ラベルごとのデータ数を確認して，合計をチェック
    int chk_sum = 0;
    for(int i = 0; i < 10; i++) {
        fprintf(stderr, "number of test data whose label is %d = %5d\n", i, test_label_ref[i].num);
        chk_sum += test_label_ref[i].num;
    }
    fprintf(stderr, "total number = %d\n", chk_sum);

    int synthetic_file_size = 1000;
    int offset = 2000000;
    int start_file_num = 0;
    int final_file_num = 9;
    char output_ftr_filename[50] = "mnist_query_xx.ftr";
    ftr_header_type header = {sizeof(ftr_element_type), FTR_DIM, 1000, sizeof(auxi_type)};

    int data_num = offset;
    for(int fn = start_file_num; fn <= final_file_num; fn++) {
        output_ftr_filename[12] = '0' + fn / 10;
        output_ftr_filename[13] = '0' + fn % 10;
        FILE *fp = fopen(output_ftr_filename,"wb");
        if(fp == NULL) {
            fprintf(stderr, "cannot fopen %s\n", output_ftr_filename);
        }
        fprintf(stderr, "fopen %s OK\n", output_ftr_filename);

        fwrite(&header, sizeof(ftr_header_type), 1, fp);

        for(int i = 0; i < synthetic_file_size; i++, data_num++) {
            int w = random() % 41 + 9;
            struct_ftr_id *synthetic_ftr_id = make_mixed_data(ds_test, test_label_ref, w, 1);
            synthetic_ftr_id->data_id.data_num = data_num;
            fwrite(synthetic_ftr_id, sizeof(struct_ftr_id), 1, fp);
            FREE(synthetic_ftr_id, sizeof(struct_ftr_id));
        }
        fclose(fp);
        fprintf(stderr, "written %s\n", output_ftr_filename);
    }

    return 0;
}
