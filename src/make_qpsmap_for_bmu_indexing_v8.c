// v8: バージョン統合後ライブラリ som.h, som.c に対応
// BMU_BKT順にソートしないで，元のデータ順のままQPSMAPを作成するオプションを追加．
// BMU_BKT順にソートするときは，BMU_BKTで用いたスケッチのピボットもファイル名に含めるようにする．
// BMU_BKT順にソートしないときは，QPSMAPのピボットのみファイル名に含めるようにする．
// データセットのデータをSOMにマップする，つまりデータと一番近い重みベクトルを持つユニット（BMU）に対応する
// バケットに配置する．その様子を表す BMU-BKT は，つぎのようになっている．
// int bmu_idx_sorted[num_data]; データをそのBMU番号（idx）順に並べたときの，データ番号の配列．
// int bkt[NUM_UNITS + 1]; bkt[idx] = 「bmu が idx であるデータの bmu_idx_sorted の先頭位置」
// unit[idx] を BMU とするデータ番号は，bmu_idx_sorted[bkt[idx]], ... , bmu_idx_sorted[bkt[idx + 1] - 1]
// これを利用して，bmu_idx_sorted と同じ並びで，データの qmspap を並べて，ファイルに保存する．
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "config.h"
#include "ftr.h"
#include "smap.h"
#include "sketch.h"
#include "bit_op.h"
#include "e_time.h"
#include "som.h"

int main(int argc, char *argv[]) {
	int num_ftr_files = argc - 1;               // パラメータは，データセットのファイル群 (ds_00.ftr, ds_01.ftr, ... )
	char **dataset_ftr_file = argv + 1;         // データセットのファイル数
    char *smap_pivot_file = SMAP_PIVOT_FILE;    // SMAP用のピボット
    #ifdef BMU_BKT_FILE
    char *bucket_file = BMU_BKT_FILE;           // SOMのBMUで作ったバケット表
    #endif
    char *qpsmap_file = QPSMAP_FILE;            // 作成したQPSMAPを保存するファイル

	make_bitcnt_tbl(8); // bit_countを使うならば，最初に呼び出しておくこと．

    // 複数に分かれた特徴データファイル対応の読込の準備（qpsmap像を作るときと最終段階での実距離計算による検索のときに使用）
    // データ読込みは直列でまとめて読み込んで，QPSMAPを作るところは並列化する
    fprintf(stderr, "open ftr files (filename = %s, num_files = %d)\n", dataset_ftr_file[0], num_ftr_files);
    struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_file, BLOCK_SIZE);
    int num_data = mf->num_data;
	fprintf(stderr, "open ftr files OK: number of data = %d\n", num_data);

    #ifdef BMU_BKT_FILE
    // バケット表のヘッダ読み込み（SOMのユニット数を調べる）
    int num_data_in_bmu_bkt_file, num_units_in_bmu_bkt_file;
    get_bmu_bkt_header(bucket_file, &num_data_in_bmu_bkt_file, &num_units_in_bmu_bkt_file);

    if(num_data != num_data_in_bmu_bkt_file) {
        fprintf(stderr, "imcompatible bmu_bkt_file (%s): num_data in ftr files = %d, num_data in bmu_bkt file = %d\n",
        bucket_file, num_data, num_data_in_bmu_bkt_file);
        return 1;
    }
    int num_units = num_units_in_bmu_bkt_file;

    // バケット表の読み込み
    int *bmu_idx_sorted = malloc(sizeof(int) * num_data);
    int *bkt = malloc(sizeof(int) * (num_units + 2));
    load_bmu_bkt(bucket_file, num_data, num_units, bmu_idx_sorted, bkt);
	fprintf(stderr, "load_bmu_bkt OK: number of data = %d\n", num_data);
	use_system("VmSize");
   	fprintf(stderr, "Start make_qpsmap_for_bmu_indexing: num_units = %d, SMAP_DIM = %d\n", num_units, SMAP_DIM);    // PJT_DIM は不要かな？　SMAP_DIMは？
    #else
   	fprintf(stderr, "Start make_qpsmap without sorting in bmu_index order: SMAP_DIM = %d\n", SMAP_DIM);    // PJT_DIM は不要かな？　SMAP_DIMは？
    #endif

    // QPSMAPのピボット読込み
    smap_pivot_type *smap_pivot = new_smap_pivot(PQBP);
    read_smap_pivot(smap_pivot_file, smap_pivot);

    FILE *fp_out = fopen(qpsmap_file, "w");
    if(!fp_out) {
        perror("fopen");
        fprintf(stderr, "open QPSMAP %s error.\n", qpsmap_file);
        return 1;
    }
    fprintf(stderr, "Fopen QPSMAP file OK.\n");

    // QPSMAP 用パラメタ計算
    double ave[SMAP_DIM], stdev[SMAP_DIM], offset[SMAP_DIM], slice[SMAP_DIM];
    struct_dataset *ds_sample = read_dataset_n(1, &dataset_ftr_file[0]); // 先頭のデータセットフィルをサンプルとして用いる
    compute_parmeters_for_qpsmap(smap_pivot, ds_sample, ave, stdev, offset, slice);
    free_dataset(ds_sample);

    // QPSMAP 作成用メモリ確保
    tiny_int (*packed_qpsmap_data)[PACKED_QPSMAP_SIZE];
    packed_qpsmap_data = malloc(sizeof(tiny_int) * PACKED_QPSMAP_SIZE * num_data);
	fprintf(stderr, "malloc packed quantized images of data OK.\n");
	use_system("VmSize");

    // 元のデータ番号
    int *data_num_org = malloc(sizeof(int) * num_data);
    for(int i = 0; i < num_data; i++) data_num_org[i] = i;

    // QPSMAP 作成（RAM上で全部作成）
    int processed = 0;
    while(processed < num_data) {
        // BLOCK_SIZE 個のデータを読込む
//        fprintf(stderr, "(1) processed = %d, read_in = %d, record number = %d\n", processed, mf->read_in, mf->data_num[0]);
        get_ftr_block(mf, data_num_org, processed, mf->num_data);
        int block_size_effective = mf->read_in;
//        fprintf(stderr, "(2) processed = %d, read_in = %d, record number = %d\n", processed, mf->read_in, mf->data_num[0]);
        #ifdef _OPENMP
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for
        #endif
        for(int i = 0; i < block_size_effective; i++) {
            unsigned char quantized_projected_data[SMAP_DIM];
            ftr_element_type *ftr = mf->ftr_id[i].ftr;
            q_uchar_psmap(quantized_projected_data, ftr, smap_pivot, offset, slice);
            char2tiny(quantized_projected_data, packed_qpsmap_data[processed + i], SMAP_DIM, QUANTIZE_BIT);
        }
        processed += block_size_effective;
        fprintf(stderr, "packed qpsmap (total = %d) processed = %d (%.1lf%%)\r", num_data, processed, 100.0 * processed / num_data);
    }
    fprintf(stderr, "\nQPSMAP creation done.\n");

    // ここでは．ソートしないで，保存時に BMU_BKT_FILE が指定されていれば，並べ替えた順に書き出す）

    // バイナリファイルに保存
    // QPSMAP ファイルの構造
    // 先頭は qpsmap_header (int smap_dim, int quantize_bit, int num_data)
    // それに続いて，変換時に必要な offset[smap_dim], slice[smap_dim]
    // それ以降に，QPSMAPのデータを num_data 個格納する
    // QPSMAP ファイルのヘッダ
    qpsmap_header hd;
    hd.smap_dim = SMAP_DIM;
    hd.quantize_bit = QUANTIZE_BIT;
    hd.num_data = num_data;

    if(fwrite(&hd, sizeof(qpsmap_header), 1, fp_out) != 1) {
        fprintf(stderr, "fwrite error (header)\n");
        return 1;
    }
    if(fwrite(offset, sizeof(double), SMAP_DIM, fp_out) != SMAP_DIM) {
        fprintf(stderr, "fwrite error (offset)\n");
        return 1;
    }
    if(fwrite(slice, sizeof(double), SMAP_DIM, fp_out) != SMAP_DIM) {
        fprintf(stderr, "fwrite error (slice)\n");
        return 1;
    }
    #ifdef BMU_BKT_FILE
    for(int i = 0; i < num_data; i++) {
        if(fwrite(packed_qpsmap_data[bmu_idx_sorted[i]], sizeof(tiny_int), PACKED_QPSMAP_SIZE, fp_out) != PACKED_QPSMAP_SIZE) {
            fprintf(stderr, "fwrite error (packed_psmap_data): num = %d\n", i);
            return 1;
        }
    }
    #else
    for(int i = 0; i < num_data; i++) {
        if(fwrite(packed_qpsmap_data[i], sizeof(tiny_int), PACKED_QPSMAP_SIZE, fp_out) != PACKED_QPSMAP_SIZE) {
            fprintf(stderr, "fwrite error (packed_psmap_data): num = %d\n", i);
            return 1;
        }
    }
    #endif
    fclose(fp_out);

    fprintf(stderr, "QPSMAP saved to \"%s\".\n", qpsmap_file);

    free(packed_qpsmap_data);
    free(data_num_org);
    #ifdef BMU_BKT_FILE
    free(bmu_idx_sorted);
    free(bkt);
    #endif

    return 0;
}
