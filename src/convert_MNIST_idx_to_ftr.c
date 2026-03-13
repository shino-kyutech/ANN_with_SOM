// MNISTの28×28画像データとラベル情報を ftr に変換する．
// t10k-images-idx3-ubyte					// テスト用の1万件の画像
// t10k-labels-idx1-ubyte					// 上のラベル
// train-images_idx3-ubyte					// 訓練（学習）用の5万件の画像
// train-labels.idx1-ubyte					// 上のラベル

//#define COMPILE_TIME

//#define FTR_ON_SECONDARY_MEMORY
//#define FTR_ARRANGEMENT_ASIS
//#define SEQUENTIAL_FILTERING
//#define PARTITION_TYPE_GHP
//#define MNIST

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "ftr.h"

int main(int argc, char *argv[]) 
{
	if(argc != 7) {
		fprintf(stderr, "usage> %s <image_file> <label_file> <start> <num> <offset> <output.ftr>\n", argv[0]);
		return 1;
	}
    char* image_file = argv[1]; // MNIST 画像データ
    char* label_file = argv[2]; // MNIST ラベル情報
	int start = atoi(argv[3]);
	int num = atoi(argv[4]); 
	int offset = atoi(argv[5]); 
	char *ftr_file = argv[6];

    FILE* f_image = fopen(image_file, "rb");
    if (!f_image) {
		fprintf(stderr, "cannot fopen %s\n", image_file);
		return 1;
	}
    FILE* f_label = fopen(label_file, "rb");
    if (!f_label) {
		fprintf(stderr, "cannot fopen %s\n", label_file);
		return 1;
	}

    // 画像データのヘッダ16バイト（マジックナンバー，データ数，縦の大きさ，横の大きさ）
	int magic, num_data, v, h;
	unsigned char buff[4];
	if(fread(&magic, 4, 1, f_image) != 1) { fprintf(stderr, "fread error\n"); return 1; }
	if(fread(buff, 4, 1, f_image) != 1) { fprintf(stderr, "fread error\n"); return 1; }
	num_data = (buff[0] << 24) | (buff[1] << 16) | (buff[2] << 8) | buff[3];
	if(fread(buff, 4, 1, f_image) != 1) { fprintf(stderr, "fread error\n"); return 1; }
	v = (buff[0] << 24) | (buff[1] << 16) | (buff[2] << 8) | buff[3];
	if(fread(buff, 4, 1, f_image) != 1) { fprintf(stderr, "fread error\n"); return 1; }
	h = (buff[0] << 24) | (buff[1] << 16) | (buff[2] << 8) | buff[3];
	fprintf(stderr, "num_data = %d, v = %d, h = %d\n", num_data, v, h);
	if(v != 28 || h != 28) {
		fprintf(stderr, "invalid size v = %d, h = %d: 28 * 28 is expected\n", v, h);
		return 1;
	}
	if(start > num_data || start + num > num_data) {
		fprintf(stderr, "invalid start (%d) or num (%d)\n", start, num);
		return 1;
	}
	//  fseek(f_image, 16, SEEK_SET);
	// ラベル情報のヘッダ8バイトをスキップ
	if(fread(&magic, 4, 1, f_label) != 1) { fprintf(stderr, "fread error\n"); return 1; }
	int num_label;
	if(fread(buff, 4, 1, f_label) != 1) { fprintf(stderr, "fread error\n"); return 1; }
	num_label = (buff[0] << 24) | (buff[1] << 16) | (buff[2] << 8) | buff[3];
	if(num_label != num_data) {
		fprintf(stderr, "num_lavel (%d) != num_data (%d)\n", num_label, num_data);
		return 1;
	}
//    fseek(f_label, 8, SEEK_SET);

	ftr_header_type header;
	header.element_size = 1;
	header.data_dim = FTR_DIM;
	header.num_data = num;
	header.auxi_size = sizeof(auxi_type);

	FILE *fp;
	if((fp = fopen(ftr_file, "wb"))  == NULL) {
		fprintf(stderr, "cannot open ftr_file: file name = %s\n", ftr_file);
		return 1;
	}
	fprintf(stderr, "open ftr_file OK: file name = %s\n", ftr_file);
	fwrite(&header, 1, sizeof(ftr_header_type), fp);  // ヘッダ情報を書き出す

	struct_ftr_id ftr_id;
	unsigned char label;
	fseek(f_image, 16 + v * h * start, SEEK_SET);
	fseek(f_label, 8 + start, SEEK_SET);
    for (int i = 0; i < num; i++) {
        if (fread(ftr_id.ftr, 1, 28*28, f_image) != 28*28) break;
        if (fread(&label, 1, 1, f_label) != 1) break;
		ftr_id.data_id.data_num = start + i + offset;
		ftr_id.data_id.label = label;
//		printf("data_num = %d, label = %d\n", ftr_id.data_id.data_num, ftr_id.data_id.label);
		if(fwrite(&ftr_id, sizeof(struct_ftr_id), 1, fp) != 1) {
			fprintf(stderr, "fwrite error (ftr_id):data num = %d, record number = %d\n", i + start + offset, i + start);
			return -1;
		}
	}
    fclose(fp);
	fclose(f_image);
	fclose(f_label);
    fprintf(stderr, "出力完了\n");
    return 0;
}
