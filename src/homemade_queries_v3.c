// v3: ランダム質問にも対応
// v2: 乱択2点の片方をサンプルデータセットから選ぶようにする．
//     SAMPLE_DATASET が未定義のときは，2点ともデータセットから乱択する初期バージョンと同じ
// 最近傍が遠そうな点や近そうな点を作り，far_query や near_query として用いる．
// 引数1: ftrファイル1
// 引数2: ftrファイル2
// ...
// 以下のものはマクロで定義して与える
// 2点を合わせる重みの整数比 WEIGHT1　と WEIGHT2
// ただし，WEIGHT2 = 0 のときは，単に乱択した点を質問にする．このときは，全データにはかならず距離 0 の最近傍が存在する．
// ただし，WEIGHT1 = -1 のときは，重みを可変とし，最小の重みを WEIGHT2 / 10 とする．
// 最小の重みが小さいと，全データにごく近い最近傍が存在することになり，容易に検索できる質問になる．
// 乱数の種 SEED
// 求める homemade_query の個数（NUM_SELECT）と出力するファイル名（OUTPUT_FTR_FILE）
// 求めた質問のDATA_IDのオフセット（DATA_ID_OFFSET）
// 手順の概略
// 作り方：データセットから乱択した2点 x, y の重み付き総和を大きさを正規化したもの
// homemade[i] = (WEIGHT1 * x[i] + WEIGHT2 * y[i]) / (WEIGHT1 + WEIGHT2) 
// 重心であれば，その最近傍は，おおよそ遠くなる．
// 片方の重みを大きくすると，遠くてもその片方より近くに最近傍がある．
// Far -> 0.5 * a + 0.5 * b
// Near -> 0.9 * a + 0.1 * b

#include <stdio.h>
#include <string.h>
#include "parm.h"
//#include "bit_op.h"
#include "config.h"
#include "ftr.h"
//#include "kNN_search.h"
//#include "sketch.h"
#include "e_time.h"

#if WEIGHT2 != 0 || defined(RANDOM_QUERY)
static double lg_ftr(ftr_element_type a[]) {
	double sum = 0;
	for(int j = 0; j < FTR_DIM; j++) {
		sum += a[j] * a[j];
	}
	return sqrt(sum);
}

static double lg_float_ftr(double a[]) {
	double sum = 0;
	for(int j = 0; j < FTR_DIM; j++) {
		sum += a[j] * a[j];
	}
	return sqrt(sum);
}
#endif

//#define RANDOM_QUERY

int main(int argc, char *argv[])
{

	fprintf(stderr, "SEED = %d, FTR_DIM = %d\n", SEED, FTR_DIM);
	srandom(SEED);

	int num_ftr_files = argc - 1;
	char **dataset_ftr_filename = argv + 1;

	#ifdef SAMPLE_DATASET
		char *sample_dataset = SAMPLE_DATASET;
		ftr_header_type header;
		file_handle fh = open_ftr_file(sample_dataset, &header);
		if(fh == OPEN_ERROR) {
			fprintf(stderr, "cannot open ftr file = %s\n", sample_dataset);
			exit(0);
		}
		fprintf(stderr, "open sample dataset ftr_file OK: file name = %s, num_data = %d\n", sample_dataset, header.num_data);
	#endif

	struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, 1); // BLOCK_SIZE = 1 として，まとめ読みしない．
	int num_data = mf->num_data;
	fprintf(stderr, "total number of data = %d\n", num_data);

	// 出力ファイル（質問のftrファイル)を準備
	ftr_header_type db_header = {sizeof(ftr_element_type), FTR_DIM, NUM_SELECT, sizeof(auxi_type)};
	FILE *fp;
	if((fp = fopen(OUTPUT_FTR_FILE, "wb"))  == NULL) {
		fprintf(stderr, "cannot open ftr_file: file name = %s\n", OUTPUT_FTR_FILE);
		exit(1);
	}
	fprintf(stderr, "open ftr_file OK: file name = %s\n", OUTPUT_FTR_FILE);
	fwrite(&db_header, 1, sizeof(ftr_header_type), fp);  // ヘッダ情報を書き出す

	#ifdef RANDOM_QUERY
		struct_ftr_id *ftr_id_p1, ftr_id;

		// データセット最初のレコードの大きさ求める．合成質問の大きさをこの大きさに揃える．
		int r1 = 0;
		ftr_id_p1 = get_next_ftr_id_from_multi_ftr(mf, &r1, 0, 1);
		double float_ftr[FTR_DIM], lg, lg_z;
		lg = lg_ftr(ftr_id_p1->ftr);

//		fprintf(stderr, "lg of 1st ftr of dataset = %.5lf\n", lg);

		for(int i = 0; i < NUM_SELECT; i++) {

			// 各要素が0から1のランダムベクトルを float_ftr に作る．	
			for(int j = 0; j < FTR_DIM; j++) {
				float_ftr[j] = (double)(random() % 1000) / 1000;
			}

			// 大きさを揃える．
			lg_z = lg_float_ftr(float_ftr);
			for(int j = 0; j < FTR_DIM; j++) {
				ftr_id.ftr[j] = floor(float_ftr[j] * lg / lg_z);
			}

//			if(i < 10) {
//				fprintf(stderr, "lg of %d-th query = %.5lf\n", i, lg_ftr(ftr_id.ftr));
//			}

			ftr_id.data_id = i + DATA_ID_OFFSET;

			// レコードを書き込む
			if(fwrite(&ftr_id, sizeof(struct_ftr_id), 1, fp) != 1) {
				fprintf(stderr, "fwrite error (ftr_id): i = %d, data_id = %d\n", i, ftr_id.data_id);
				return -1;
			}
		}
	#else
		#if WEIGHT2 == 0
			// データセットから乱択した点をそのまま質問にする．
			struct_ftr_id *ftr_id_p1;

			for(int i = 0; i < NUM_SELECT; i++) {
				int r1 = random() % num_data;
				ftr_id_p1 = get_next_ftr_id_from_multi_ftr(mf, &r1, 0, 1);
				if(fwrite(ftr_id_p1, sizeof(struct_ftr_id), 1, fp) != 1) {
					fprintf(stderr, "fwrite error (ftr_id): i = %d, data_id = %d\n", i, ftr_id_p1->data_id);
					return -1;
				}
			}
		#else
			struct_ftr_id *ftr_id_p1, *ftr_id_p2, ftr_id;
			#ifdef SAMPLE_DATASET
			struct_ftr_id ftr_id1;
			ftr_id_p1 = &ftr_id1;
			#endif

			// データセット最初のレコードの大きさ求める．合成質問の大きさをこの大きさに揃える．
			int r1 = 0;
			ftr_id_p1 = get_next_ftr_id_from_multi_ftr(mf, &r1, 0, 1);
			double float_ftr[FTR_DIM], lg, lg_z;
			lg = lg_ftr(ftr_id_p1->ftr);
			fprintf(stderr, "WEIGHT1 = %d, WEIGHT2 = %d, vector length = %.5lf\n", WEIGHT1, WEIGHT2, lg);
			int w1 = WEIGHT1, w2 = WEIGHT2;
			if(WEIGHT1 < 0) {
				w1 = w2 = 1;
			} else if(WEIGHT2 == 0) {
				w1 = 1; w2 = 0;
			}

			for(int i = 0; i < NUM_SELECT; i++) {

				// 質問合成で用いる最初の点を取ってくる．
				#ifdef SAMPLE_DATASET
					// サンプルデータセットから取る．
					int r1 = random() % header.num_data;
					if(!get_ftr_id(fh, &header, r1, ftr_id_p1)) {
						fprintf(stderr, "read error from sample dataset, data_num = %d, num_data = %d\n", r1, header.num_data);
						exit(1);
					}
				#else
					// データセットから取る．
					int r1 = random() % num_data;
					ftr_id_p1 = get_next_ftr_id_from_multi_ftr(mf, &r1, 0, 1);
				#endif

				// ftr_id_p1 のバッファは，一つなので，つぎに読み込むと上書きされる．まず，float_ftr にコピーしておく．	
				for(int j = 0; j < FTR_DIM; j++) {
					float_ftr[j] = ftr_id_p1->ftr[j];
				}

				// 二つ目の点をデータセットから取ってくる．
				int r2 = random() % num_data;
				ftr_id_p2 = get_next_ftr_id_from_multi_ftr(mf, &r2, 0, 1);
				if(WEIGHT1 < 0) {
					w1 = random() % (100 - 2 * WEIGHT2 + 1) + WEIGHT2; 
					// WEIGHT2 = 3 -> 少なくとも一方の重みは 3% とするため，0 から 94 (100 - 2 * 3 + 1 = 95 のmod) の乱数に 3 を加える．
					// そうすると，最小は 3 で，最大は 97 （このとき，反対側は 3）となる．
					w2 = 100 - w1;
				}
		//		fprintf(stderr, "w1 = %d, w2 = %d\n", w1, w2); getchar();

				// 二つの点の一次結合で合成質問を作る．
				for(int j = 0; j < FTR_DIM; j++) {
					float_ftr[j] = (w1 * float_ftr[j] + w2 * ftr_id_p2->ftr[j]) / (w1 + w2);
				}

				// 大きさを揃える．
				lg_z = lg_float_ftr(float_ftr);
				for(int j = 0; j < FTR_DIM; j++) {
					ftr_id.ftr[j] = floor(float_ftr[j] * lg / lg_z);
				}

				ftr_id.data_id = i + DATA_ID_OFFSET;
		//		fprintf(stderr, "|z| = %.5lf\n", lg_ftr(ftr_id.ftr));
		//		printf("z, ");
		//		for(int j = 0; j < FTR_DIM; j++) {
		//			printf("%5d, ", ftr_id.ftr[j]);
		//		}
		//		printf("\n\n");
				// レコードを書き込む
				if(fwrite(&ftr_id, sizeof(struct_ftr_id), 1, fp) != 1) {
					fprintf(stderr, "fwrite error (ftr_id): i = %d, data_id = %d\n", i, ftr_id.data_id);
					return -1;
				}
			}
		#endif

	#endif

	fclose(fp);

	return 0;
}