#pragma once
// 特徴データに関する型定義とデータセットファイルの入出力
#include "parm.h"
#include "config.h"
#include "rng.h"
#include <fcntl.h>
#include <unistd.h>

// dataset setting (for Image dataset, #define DATASE IMAGE and switch using DATASET macro)
// typedef enum {IMAGE, DECAF, DEEP1B} dataset;

typedef unsigned int dist_type;

#if defined(DECAF)
// 特徴データの型
typedef unsigned char ftr_element_type, *ftr_type; 
#define FTR_ELEMENT_IS_SIGNED 0
#ifndef FTR_DIM
#define FTR_DIM 4096
#endif
#define FTR_MIN 0
#define FTR_IGN 127 // SQBP のときに無視する
#define FTR_MAX 255
typedef long auxi_type; // 特徴データの付随情報の型: DISA_h の 100M データセットでは long (おそらく，なんらかのデータ識別番号)
#elif defined(DEEP1B)
// 特徴データの型
typedef signed char ftr_element_type, *ftr_type; 
#define FTR_ELEMENT_IS_SIGNED 1
#ifndef FTR_DIM
#define FTR_DIM 96
#endif
#ifndef FTR_MIN
#define FTR_MIN -127
#endif
#define FTR_IGN 0 // SQBP のとき無視する
#ifndef FTR_MAX
#define FTR_MAX 127
#endif
typedef unsigned int auxi_type; // 特徴データの付随情報の型: Deep1B では unsigned int (元のデータにはないので，データ変換時に通し番号を割振った)
#elif defined(LAION2B)
// 特徴データの型
typedef signed char ftr_element_type, *ftr_type; 
#define FTR_ELEMENT_IS_SIGNED 1
#ifndef FTR_DIM
#define FTR_DIM 768
#endif
#ifndef FTR_MIN
#define FTR_MIN -127
#endif
#define FTR_IGN 0 // SQBP のとき無視する
#ifndef FTR_MAX
#define FTR_MAX 127
#endif
typedef unsigned int auxi_type; // 特徴データの付随情報の型: Deep1B では unsigned int (元のデータにはないので，データ変換時に通し番号を割振った)
#elif defined(PUBMED23)
// 特徴データの型
typedef signed char ftr_element_type, *ftr_type; 
#define FTR_ELEMENT_IS_SIGNED 1
#ifndef FTR_DIM
#define FTR_DIM 384
#endif
#ifndef FTR_MIN
#define FTR_MIN -127
#endif
#define FTR_IGN 0 // SQBP のとき無視する
#ifndef FTR_MAX
#define FTR_MAX 127
#endif
typedef unsigned int auxi_type; // 特徴データの付随情報の型: PUBMED23 では unsigned int (元のデータにはないので，データ変換時に通し番号を割振った)
// 特徴データの型（実際は特徴データではなく，生データであるが，特徴データとみなす．
#elif defined(MNIST)
typedef unsigned char ftr_element_type, *ftr_type; 
#define FTR_ELEMENT_IS_SIGNED 0
#ifndef FTR_DIM
#define FTR_DIM (28*28)
#endif
#ifndef FTR_MIN
#define FTR_MIN 0
#endif
#define FTR_IGN 127 // SQBP のとき無視する
#ifndef FTR_MAX
#define FTR_MAX 255
#endif
typedef struct {
	unsigned int data_num;		// データ番号
	int	label;					// ラベル（おそらく，0から9の手書き画像でどの数字に対応するかを表している）
} auxi_type; // 特徴データの付随情報の型: MNIST では データ番号とラベル情報の対)
#endif

// 特徴データファイルのヘッダ情報
typedef struct {
	int element_size;	// 各次元のサイズ, つまり，正しければ，sizeof(ftr_element_type)
	int data_dim;		// 特徴次元数 (FTR_DIMのはず) 
	int num_data;		// データ数
	int auxi_size;		// 付随情報）のサイズ sizeof(auxi_type)
} ftr_header_type;

// 特徴データと付随情報（データID）をまとめた構造体（DeCAF記述子用）
typedef struct {
	ftr_element_type ftr[FTR_DIM];
	auxi_type data_id;
} struct_ftr_id;

// データセット（特徴データ）
//	int num_data;			// 特徴データ数
//	struct_ftr_id *ftr_id;	// 特徴データ（データID付き）の配列
//	int sorted;				// 特徴データがスケッチ順にソートされているかどうか
typedef struct {
	int num_data;			// 特徴データ数
	struct_ftr_id *ftr_id;	// 特徴データ（データID付き）の配列
	int sorted;				// 特徴データがスケッチ順にソートされているかどうか
} struct_dataset;

// 特徴データのファイル入出力

// typedef enum {LOW_LEVEL, HIGH_LEVEL} file_io;

#define LOW_LEVEL 0
#define HIGH_LEVEL 1

#ifndef FILE_IO
#define FILE_IO HIGH_LEVEL 
#endif

#if FILE_IO == LOW_LEVEL

#include <sys/types.h>
#include <sys/stat.h>

typedef int file_handle;

  #define READ_OPEN(fn) open(fn, O_RDONLY)
  #define OPEN_ERROR (-1)
  #define CLOSE(fh) close(fh)
  #define READ(fh, bf, bs) (read(fh, bf, bs) == (bs))
  #define SEEK(fh, offset, origin) lseek(fh, offset, origin)
  #define FILE_ADVISE(fh, offset, len, advise) posix_fadvise(fh, offset, len, advise)

#else // HIGH_LEVEL

typedef FILE *file_handle;

  #define READ_OPEN(fn) fopen(fn, "rb")
  #define OPEN_ERROR NULL
  #define CLOSE(fh) fclose(fh)
  #define READ(fh, bf, bs) (fread(bf, bs, 1, fh) == 1)
  #define SEEK(fh, offset, origin) fseek(fh, offset, origin)
  #define FILE_ADVISE(fh, offset, len, advise) posix_fadvise(fileno(fh), offset, len, advise)

#endif // FILE_IO

// データセット群（複数のデータセットをひとまとめに取り扱う）（まとめ読み）
typedef struct {
	int num_ftr_files;		// 特徴データファイル数
	file_handle *fh;		// ハンドルの配列
	ftr_header_type *hd;	// ヘッダの配列
	int num_data;			// 特徴データ数の総合計
	int *offset;			// offset[i] = i 番目のデータセットの先頭のデータの通し番号
	int block_size;			// まとめ読みの最大個数
	struct_ftr_id *ftr_id;	// 特徴データ（データID付き）のバッファ
	int *data_num;			// 読み込む前: ftr_id に読み込むデータ番号列，読み込み後: 読み込まれているデータ番号列
	int read_in;			// ブロックリードで読み込んだデータ数
	int next;				// つぎに返すデータの添え字（バッファの添え字）
} struct_multi_ftr;

// オンメモリのときは srtuct_dataset，2次記憶に置いたままのときは，struct_multi_ftr を使用する．
typedef struct {
	ftr_on_type ftr_on; // 0 -> main memory, 1 -> secondary
	int sorted;
	struct_dataset *ds;
	int num_threads;		// 並列アクセスのスレッド数
	struct_multi_ftr **mf;	// struct_mlti_ftr の配列（要素数はスレッド数） 
} dataset_handle;

void print_header(FILE *f, char *filename, ftr_header_type *header);
file_handle open_ftr_file(char *filename, ftr_header_type *header);
int get_ftr_id(file_handle fh, ftr_header_type *header, int data_num, struct_ftr_id *ftr_id);
int get_ftr_id_bulk(file_handle fh, ftr_header_type *header, int data_num, int num_data, struct_ftr_id *ftr_id);
struct_dataset *read_dataset_n(int num_ftr_files, char *filename[]);
void free_dataset(struct_dataset *ds);
void sort_dataset(struct_dataset *ds, int idx[]);

struct_multi_ftr *open_multi_ftr(int num_ftr_files, char *ftr_filename[], int block_size);
void close_multi_ftr(struct_multi_ftr *mf);
int get_ftr_block(struct_multi_ftr *mf, int data_num_list[], int start, int list_length);
struct_ftr_id *get_next_ftr_id_from_multi_ftr(struct_multi_ftr *mf, int data_num_list[], int start, int list_length);

int get_ftr_block_safe(struct_multi_ftr *mf, int data_num_list[], int start, int list_length);
struct_ftr_id *get_next_ftr_id_from_multi_ftr_safe(struct_multi_ftr *mf, int data_num_list[], int start, int list_length);


void pre_rotation_ftr(ftr_type ftr, int *rotation);

// 合成データ関連の関数
typedef struct {
	int num;
	int *idx;	
} ref_list;

typedef struct {
	struct_dataset *ds;
	ref_list *ref;
	int w_min, w_max;
	int mode;
	rng_t state;
	struct_ftr_id *buff;
	int buff_size;
	int num_mixed;
	int num_used;
	double mixing_cost;
} work_for_mixing_data;

ref_list *make_label_reference(struct_dataset *ds);
void free_label_reference(ref_list ref[]);
void set_mode_of_mixing_data(work_for_mixing_data *work, int mode);
void set_rng_for_mixing_data(work_for_mixing_data *work, int seed);
#ifdef USE_PRE_ALLOCATED_FTR_ID
struct_ftr_id *make_mixed_data(struct_ftr_id *ftr_id, struct_dataset *ds, ref_list ref[], int w1, int w2);
#else
struct_ftr_id *make_mixed_data(struct_dataset *ds, ref_list ref[], int w1, int w2);
#endif
work_for_mixing_data *new_work_for_mixing_data(struct_dataset *ds, ref_list ref[], int w_min, int w_max);
void free_work_for_mixing_data(work_for_mixing_data *work);
struct_ftr_id *get_next_mixed_data(work_for_mixing_data *work);
