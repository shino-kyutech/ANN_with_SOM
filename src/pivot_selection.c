#include "parm.h"
#include "bit_op.h"
//#include "kNN_search.h"
#include "sketch.h"
#include "pivot_selection.h"
#include "quick.h"
#include "e_time.h"
#include <omp.h>

struct timespec tp_sc_1, tp_sc_2, tp_pr_1, tp_pr_2;
double time_for_score_by_ranking, time_for_priority;

// dataset ds からsample->num_samples個のサンプルを取得して，配列sample->ftrに格納する
// だたし，ftrはポインタのコピーではなく，内容をコピーする．
void get_sample(struct_dataset *ds, ftr_sample *sample)
{
	int sample_number[sample->num_samples];
	if(sample->ftr == NULL) sample->ftr = malloc(sizeof(ftr_type) * sample->num_samples);
	if(ds->num_data <= sample->num_samples) { // dsのデータ数が少ないときは，そのまま全部サンプルにする
		for(int i = 0; i < sample->num_samples; i++){
			sample->ftr[i] = ds->ftr_id[i].ftr;
			sample_number[i] = i;
		}
	} else {
		for(int i = 0; i < sample->num_samples;){
			int x = random() % ds->num_data;
			int j;
			for(j = 0; j < i; j++) {
				if(x == sample_number[j]) break; // 同じデータは使わないようにする
			}
			if(j < i) continue;
			sample->ftr[i] = malloc(sizeof(ftr_element_type) * FTR_DIM);
			memcpy(sample->ftr[i], ds->ftr_id[x].ftr, sizeof(ftr_element_type) * FTR_DIM);
			sample_number[i++] = x;
		}
	}
}

#ifndef NUM_INLIERS
#define NUM_INLIERS 100
#endif
#ifndef NUM_OUTLIERS
#define NUM_OUTLIERS 1000
#endif

#ifdef MAKE_PIVOT_FROM_OUTLIER
// 目的：データセット work->ds_sample_QBP から NUM_OUTLIERS 個の outlier を選ぶ．
// 手順：
// まず，NUM_INLIERS 個の点を乱択する．（添え字のみ選ぶ，ftr のコピーはしない）
// NUM_OUTLIERS * 100 個の候補を乱択する．
// 各候補の inlier からの最長距離を sample_dist に求める．
// 最短距離が小さい候補を outlier として選択する．(配列 outlier にデータ番号を格納する)
void get_outlier(struct_work_for_pivot_selection *work)
{
	struct_dataset *ds = work->ds_sample_QBP;
	int num_outliers = NUM_OUTLIERS;
	work->num_outliers = num_outliers;
	work->outlier = malloc(sizeof(int) * num_outliers);
	int *outlier = work->outlier;
//	fprintf(stderr, "get_outlier: num_outliers = %d\n", num_outliers);
	int inlier[NUM_INLIERS];
	int num_samples = num_outliers * 1000;
	int *idx = malloc(sizeof(int) * num_samples);
	int *sample_number = malloc(sizeof(int) * num_samples);
	dist_type *sample_dist = malloc(sizeof(int) * num_samples);
	
	if(ds->num_data <= num_samples) { // dsのデータ数が少ないときは，outlier は選べないので，強制終了する
		fprintf(stderr, "Too small sample dataset for outlier selection. ds->num_data = %d, num_outliers = %d\n", ds->num_data, num_outliers);
		exit(0);
	}

	fprintf(stderr, "get_outlier is selecting %d outliers from %d samples out of %d using %d inliers", num_outliers, num_samples, ds->num_data, NUM_INLIERS);
	for(int i = 0; i < NUM_INLIERS; i++) {
		int x = random() % ds->num_data;
		int j;
		for(j = 0; j < i; j++) {
			if(x == inlier[j]) break; // 同じデータは使わないようにする
		}
		if(j < i) { i--; continue; } // 選び直す
		inlier[i] = x;
	}
//	fprintf(stderr, "(1) select inliers: NUM_INLIERS = %d, done\n", NUM_INLIERS);

	#ifdef _OPENMP
	#pragma omp parallel for
	#endif
	for(int i = 0; i < num_samples; i++) {
		sample_number[i] = random() % ds->num_data;
		idx[i] = i;
		// inlier からの最短距離を求める
		sample_dist[i] = UINT_MAX;
		for(int j = 0; j < NUM_INLIERS; j++) {
			dist_type d = dist_L2(ds->ftr_id[inlier[j]].ftr, ds->ftr_id[sample_number[i]].ftr, FTR_DIM);
			if(d < sample_dist[i]) {
				sample_dist[i] = d;
			}
		}
	}
//	fprintf(stderr, "(1) quick_sort ... ");
	quick_sort(idx, sample_dist, 0, num_samples - 1);
//	fprintf(stderr, "done\n");
	// outlier を inlier にするために，0 から num_outlier - 1 の範囲の整数を NUM_INLIERS 個選ぶ
	for(int i = 0; i < NUM_INLIERS; i++) {
		int x = random() % num_outliers;
		int j;
		for(j = 0; j < i; j++) {
			if(x == inlier[j]) break; // 同じデータは使わないようにする
		}
		if(j < i) { i--; continue; } // 選び直す
		inlier[i] = x;
		fprintf(stderr, "inlier[%d] = %d\n", i, x);
	}
//	fprintf(stderr, "(1) re-selection OK\n");
	for(int i = 0; i < NUM_INLIERS; i++) {
//		fprintf(stderr, "inlier[%d] = %d\n", i, inlier[i]);
//		fprintf(stderr, "idx[%d] = %d\n", num_samples - inlier[i], idx[num_samples - inlier[i]]);
//		getchar();
		inlier[i] = sample_number[idx[num_samples - inlier[i]]];
	}
//	fprintf(stderr, "(2) select inliers: NUM_INLIERS = %d, done\n", NUM_INLIERS);

	#ifdef _OPENMP
	#pragma omp parallel for
	#endif
	for(int i = 0; i < num_samples; i++) {
		sample_number[i] = random() % ds->num_data;
		idx[i] = i;
		// inlier からの最短距離を求める
		sample_dist[i] = UINT_MAX;
		for(int j = 0; j < NUM_INLIERS; j++) {
			dist_type d = dist_L2(ds->ftr_id[inlier[j]].ftr, ds->ftr_id[sample_number[i]].ftr, FTR_DIM);
			if(d < sample_dist[i]) {
				sample_dist[i] = d;
			}
		}
	}
	quick_sort(idx, sample_dist, 0, num_samples - 1);
	for(int i = 0; i < num_outliers; i++) {
		outlier[i] = sample_number[idx[num_samples - i]];
	}

	fprintf(stderr, " ... done\n");
	free(idx);
	free(sample_number);
	free(sample_dist);
}
#endif

#ifdef INCLUDE_KNN_FOR_EACH_QUERY
// 各質問に対して，ds_sampleのk-NNをsample_dataに含めるようにする．
// ただし，AIRの途中では，k-NNが再サンプルデータに含まれるわけではない．
// データサンプル数（NUM_SAMPLE_DATA）÷質問サンプル数（NUM_SAMPLE_QUERIES）＝各質問に対してサンプルに含めるデータ数
// #define INCLUDE_KNN_FOR_EACH_QUERY
// NUM_SAMPLE_DATA =  100,000
// NUM_SAMPLE_QUERIES = 1,000 のときは100-NNを取ることになる．各質問のKNNに共通部分があるかもしれない．
// ds_sampleのデータ数をとりあえず，1M = 1,000,000としておいて，
// 使用データを配列で記録しながらサンプルデータを選ぶようにする．
void get_kNN_sample(ftr_sample *sd, ftr_sample *sq, struct_dataset *ds)
{
	int ns = sd->num_samples, nq = sq->num_samples, nd = ds->num_data;
	int k = NUM_SAMPLE_DATA / NUM_SAMPLE_QUERIES;
	if(k == 0) {
		fprintf(stderr, "NUM_SAMPLE_DATA (%d) is too small: should be greater than NUM_SAMPLE_QUERIES (%d).\n", NUM_SAMPLE_DATA, NUM_SAMPLE_QUERIES);
		exit(0);
	}
	printf("get_kNN_sample: ns = %d, nq = %d, nd = %d, k = %d\n", ns, nq, nd, k);
	if(sd->ftr == NULL) sd->ftr = malloc(sizeof(ftr_type) * sd->num_samples);
	char *selected = malloc(sizeof(char) * ds->num_data);
	for(int i = 0; i < nd; i++) selected[i] = 0;
	int *idx = malloc(sizeof(int) * nd);
	dist_type *dist = malloc(sizeof(dist_type) * nd);
	int dup = 0; // num of duplicated sample data;

	for(int q = 0; q < nq; q++) {
		set_dist_L2_22(sq->ftr[q]);
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < nd; i++) {
			idx[i] = i;
			dist[i] = dist_L2_22(ds->ftr_id[i].ftr);
		}
		quick_select_k(idx, dist, 0, nd - 1, k);
		for(int i = 0; i < k; i++) {
			if(selected[idx[i]]) {
				dup++;
			} else {
				selected[idx[i]] = 1;
			}
		}
	}
//	fprintf(stderr, "dup = %d\n", dup);
	for(int i = 0; i < nd && dup > 0; i++) {
		if(!selected[i]) {
			selected[i] = 1;
//			fprintf(stderr, "data[%d] is added to data sample\n", i);
			dup--;
		}
	}
//	fprintf(stderr, "adding selected OK\n");
	int num_selected = 0;
	for(int i = 0; i < nd; i++) {
		if(selected[i]) {
//			sd->ftr[num_selected] = malloc(sizeof(ftr_element_type) * FTR_DIM);
//			memcpy(sd->ftr[num_selected], ds->ftr_id[i].ftr, sizeof(ftr_element_type) * FTR_DIM);
			sd->ftr[num_selected] = ds->ftr_id[i].ftr;
			num_selected++;
		}
		if(num_selected > sd->num_samples) {
			fprintf(stderr, "too many sample data (%d) are selected (%d).\n", num_selected, sd->num_samples);
			exit(0);
		}
//		fprintf(stderr, "num_selected = %10d\r", num_selected);
	}
	fprintf(stderr, "selection OK\n");
	if(num_selected < sd->num_samples) {
		fprintf(stderr, "number of sample data (%d) is smaller than expected (%d).\n", num_selected, sd->num_samples);
		sd->num_samples = num_selected;
	}

}
#endif

// データセットの中央値配列 med を求める
// 配列 med を動的に確保し，各次元 j = 0, ... , FTR_DIM - 1 に対する中央値 med[j] を求める
// ただし，すべてのデータを調べると時間がかかるので，500 個毎に一つのサンプルで求める
// DeCAF のときは，非負 8-bit 整数なので，0 ～ 255 の範囲の中央値を求める．
// そのときは，DECAF を #define すること．
// MNIST 対応のときに，"ftr.h" で FTR_ELEMENT_IS_SIGNED を 0 か 1 で定義して，それを用いるようにした．
// そうでないときは，符号付 8-bit 整数なので，-128 から 127定義しての中央値を求める．
ftr_type get_median(struct_dataset *ds)
{
	long cnt[256];
	int i, j, s, t;
	ftr_type med = (ftr_type)malloc(FTR_DIM * sizeof(ftr_element_type));

	for(j = 0; j < FTR_DIM; j++) {
		for(i = 0; i < 256; i++) {
			cnt[i] = 0;
		}
		for(i = t = 0; i < ds->num_data; i += 500) {
			#if !FTR_ELEMENT_IS_SIGNED
			cnt[ds->ftr_id[i].ftr[j]]++; t++;
			#else
			cnt[ds->ftr_id[i].ftr[j] + 127]++; t++;
			#endif
		}
		for(i = s = 0; (i < 256) && (s < t / 2); i++) {
			s += cnt[i];
		}
		#if !FTR_ELEMENT_IS_SIGNED
		med[j] = i - 1;
		#else
		med[j] = i - 127;
		#endif
	}
/*
	for(int x = 0; x < 28; x++) {
		for(int y = 0; y < 28; y++) {
			fprintf(stderr, "%4d", med[x + y * 28]);
		}
		fprintf(stderr, "\n");
	}
	getchar();
*/
	return med;
}

void get_ave_stdev(struct_dataset *ds, double **ave, double **stdev)
{
	*ave = MALLOC(sizeof(double) * FTR_DIM);
	*stdev = MALLOC(sizeof(double) * FTR_DIM); 
	double sum, sum2, av, st;
	int i, j, t;

	for(j = 0; j < FTR_DIM; j++) {
		sum = sum2 = 0;
		for(i = t = 0; i < ds->num_data; i += 500) {
			sum += ds->ftr_id[i].ftr[j];
			sum2 += ds->ftr_id[i].ftr[j] * ds->ftr_id[i].ftr[j];
			t++;
		}
		av = sum / t;
		st = sqrt(sum2 / t - av * av);
		(*ave)[j] = av;
		(*stdev)[j] = st;
	}

}

#ifdef NUM_TRIAL_QBP

// 乱択したデータを2値量子化した点を用いてピボットを作る．
// とりあえずのバージョン
// 最小衝突法は，素朴にサンプルの衝突を計算する版を用いる．衝突計算の高速化版は未実装（後回し）．
// pivot_type *pivot;
// ftr_type median;
// ftr_type sample[];	// sample data points
// struct_dataset *ds;	// dataset
// int nt;				// Number of threads
// Macros:
//    	SAMPLE_SIZE_QBP			= 衝突計算に用いるサンプル数
// 		FTR_DIM, PJT_DIM		= 特徴データの次元数，スケッチ幅（w）
// 		NUM_TRIAL_QBP			= 各次元でピボット選択をする試行回数（衝突が最小のものを選択する）
// 		SAMPLE_SIZE_RADIUS		= ピボットの半径を計算するときのサンプル数（ピボットの中心点とサンプル間の距離を中央値を求める）
void select_pivot_QBP(struct_work_for_pivot_selection *work, int nt)
{
	pivot_type *pivot = work->pivot;
	#ifndef TERNARY_QUANTIZATION
	ftr_type median = work->med;
	#endif
	ftr_sample *sample = work->sample_for_QBP;
	struct_dataset *ds = work->ds_sample_QBP;
	static dist_type *sample_dist = NULL;
	static int *idx = NULL;
	static sketch_type *sample_sketch = NULL;
	int sample_size_QBP = sample->num_samples;
	if(sample_dist == NULL)
		sample_dist = (dist_type *)malloc(sizeof(dist_type) * sample_size_QBP);
	if(idx == NULL)
		idx = (int *)malloc(sizeof(int) * sample_size_QBP);
	if(sample_sketch == NULL)
		sample_sketch = (sketch_type *)malloc(sizeof(sketch_type) * sample_size_QBP);
	dist_type min_r = 0;				// それまでに求めた最良のピボットの半径
	ftr_element_type min_p[FTR_DIM];	// 								 のセンター点
	#ifdef PARTITION_TYPE_SQBP
	int min_used[FTR_DIM], min_num_used = 0;
	#endif

	#ifdef _OPENMP
	#pragma omp parallel for
	#endif
	for(int i = 0; i < sample_size_QBP; i++) {
		#ifndef EXPANDED_SKETCH
		sample_sketch[i] = 0;
		#else
		for(int j = 0; j < SKETCH_SIZE; j++) {
			sample_sketch[i][j] = 0;
		}
		#endif
	}
	
	// QBP で使用する乱数がget_threshold_kやquick_select内部で使用する乱数と干渉するのを避けるために，ここでまとめて乱数を取得しておく
	int num_rdm = NUM_TRIAL_QBP * PJT_DIM * (1 + FTR_DIM + SAMPLE_SIZE_RADIUS);
	int *rdm = malloc(sizeof(int) * num_rdm);
	for(int i = 0; i < num_rdm; i++) rdm[i] = random();
	int ir = 0;

	int dim;
	double scmin;
	for(dim = 0; dim < PJT_DIM; dim++) {
		scmin = DBL_MAX;
		#ifdef PARTITION_TYPE_CSQBP
		#ifndef SELECT_SHIFT
		#define SELECT_SHIFT 4
		#define SELECT_DIM 4
		#endif
//		printf("SELECT_SHIFT = %d\n", SELECT_SHIFT); exit(0);
			pivot->j_start[dim] = SELECT_SHIFT * dim / 10;
			pivot->num_j[dim] = SELECT_DIM;
		#endif
		#ifdef USE_MEDIAN_AS_PIVOT
		if(dim == 0) {
			memcpy(pivot->p[dim], work->med, sizeof(ftr_element_type) * FTR_DIM);
			pivot->r[dim] = compute_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			continue;
		}
		#endif
		for(int t = 0; t < NUM_TRIAL_QBP; t++) {	// 試行回数を繰り返して衝突が最小のものを選ぶ．
			#ifndef MAKE_PIVOT_FROM_OUTLIER
			int c = rdm[ir++] % ds->num_data;
			#else
			int c = work->outlier[rdm[ir++] % work->num_outliers];
			#endif
			#ifndef PARTITION_TYPE_SQBP// QBP 用．CSQBP もこれを用いる（使用次元は上の部分で定義している） 
				#ifndef TERNARY_QUANTIZATION
				make_pivot_center_for_QBP(dim, pivot->p[dim], ds->ftr_id[c].ftr, median);
				#else
				make_pivot_center_for_QBP(dim, pivot->p[dim], ds->ftr_id[c].ftr, work->ave, work->stdev);
				#endif
			#else
				make_pivot_center_for_SQBP(pivot, dim, ds->ftr_id[c].ftr, median);
			#endif
			#ifdef UNBALANCED_PARTITION
			pivot->r[dim] = compute_unbalanced_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#else
			pivot->r[dim] = compute_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#endif

			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < sample->num_samples; i++) {
				#ifndef EXPANDED_SKETCH
				data_to_sketch_1bit(sample->ftr[i], pivot, dim, &sample_sketch[i]);
				#else
				data_to_sketch_1bit(sample->ftr[i], pivot, dim, sample_sketch[i]);
				#endif
			}
//			for(int i = 0; i < 10; i++) {
//				printf("sample_sketch[%d] = %d\n", i, sample_sketch[i]);
//			}
//			getchar();
			double sc = collision(sample_size_QBP, sample_sketch);
//			printf("scmin = %lf, sc = %lf\n", scmin, sc);
			if(sc < scmin) {
				memcpy(min_p, pivot->p[dim], sizeof(ftr_element_type) * FTR_DIM);
				scmin = sc;
				min_r = pivot->r[dim];
				#ifdef PARTITION_TYPE_SQBP
					memcpy(min_used, pivot->used[dim], sizeof(int) * FTR_DIM);
					min_num_used = pivot->num_used[dim];
				#endif
			}
		}
		memcpy(pivot->p[dim], min_p, sizeof(ftr_element_type) * FTR_DIM);
		pivot->r[dim] = min_r;           //best radian
		#ifdef PARTITION_TYPE_SQBP
			memcpy(pivot->used[dim], min_used, sizeof(int) * FTR_DIM);
			pivot->num_used[dim] = min_num_used;
		#endif
		fprintf(stderr,"DIM%3d fin ... = %12.0f\n", dim, scmin);
//		if(scmin <= 1.0) {
//			fprintf(stderr, "replace sample\n");
//			get_sample(ds, sample);
//			#ifdef _OPENMP
//			#pragma omp parallel for
//			#endif
//			for(int i = 0; i < sample_size_QBP; i++) {  // 新しいsampleのsketchを作り直す
//				for(int j = 0; j <= dim; j++) {
//					#ifndef EXPANDED_SKETCH
//					data_to_sketch_1bit(sample->ftr[i], pivot, j, &sample_sketch[i]);
//					#else
//					data_to_sketch_1bit(sample->ftr[i], pivot, j, sample_sketch[i]);
//					#endif
//				}
//			}
//		} else {
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < sample_size_QBP; i++) { // Bestなpivotでsketchを作り直す（Trial中にsketchを書き換えているため）
				#ifndef EXPANDED_SKETCH
				data_to_sketch_1bit(sample->ftr[i], pivot, dim, &sample_sketch[i]);
				#else
				data_to_sketch_1bit(sample->ftr[i], pivot, dim, sample_sketch[i]);
				#endif
			}
//		}
	}
	fprintf(stderr,"\nDIM%3d fin ... = %12.0f, %12.4e\n", dim, scmin, scmin / ((double)sample_size_QBP * (sample_size_QBP - 1) / 2));
	fprintf(stderr, "XXX\n");
}

// とりあえず，乱択したデータを2値量子化した点を用いてピボットを作る．
// 最小衝突法は，用いない．
// 半径を求めるときにサンプル数を少なくして，毎回サンプルを選び直して，中央値を求める．
// サンプルが少ないと，中央値はばらつくので，そのばらつきを利用して，アンバランスな分割も混ざるようにする．
void select_pivot_random_QBP(pivot_type *pivot, ftr_type median, struct_dataset *ds)
{
	static dist_type sample_dist[SAMPLE_SIZE_RADIUS];

	// QBP で使用する乱数がget_threshold_kやquick_select内部で使用する乱数と干渉するのを避けるために，ここでまとめて乱数を取得しておく
	int rdm[PJT_DIM];
	for(int i = 0; i < PJT_DIM; i++) rdm[i] = random() % ds->num_data;

	int dim;
	for(dim = 0; dim < PJT_DIM; dim++) {
		int c = rdm[dim];
		for(int i = 0; i < FTR_DIM; i++) {
			pivot->p[dim][i] = ds->ftr_id[c].ftr[i] < median[i] ? FTR_MIN : FTR_MAX;
//			#ifndef PARTITION_TYPE_PQBP
//			pivot->p[dim][i] = ds->ftr_id[c].ftr[i] < median[i] ? FTR_MIN : FTR_MAX;
//			#else
//			if(i < PART_START(dim) || i >= PART_START(dim) + PART_DIM(dim)) {
//				pivot->p[dim][i] = 0; // 使用しないところはすべて0にしておく．
//			} else {
//				pivot->p[dim][i] = ds->ftr_id[c].ftr[i] < median[i] ? FTR_MIN : FTR_MAX;
//			}
//			#endif
		}
		// 半径計算
		for(int i = 0; i < SAMPLE_SIZE_RADIUS; i++) {
			int x = random() % ds->num_data;
			#ifndef PARTITION_TYPE_PQBP
			sample_dist[i] = DISTANCE(ds->ftr_id[x].ftr, pivot->p[dim], FTR_DIM);
			#else
			sample_dist[i] = PART_DISTANCE(ds->ftr_id[x].ftr, pivot->p[dim], PART_START(dim), PART_DIM(dim));
			#endif
		}
		insertion_sort(sample_dist, SAMPLE_SIZE_RADIUS);
		pivot->r[dim] = sample_dist[random() % SAMPLE_SIZE_RADIUS]; 
	}
}

// とりあえず，乱択したFTR_MINかFTR_MAXからなるデータ点を用いてピボットを作る．
// 最小衝突法は，用いない．
// 半径を求めるときにサンプル数を少なくして，毎回サンプルを選び直して，中央値を求める．
// サンプルが少ないと，中央値はばらつくので，そのばらつきを利用して，アンバランスな分割も混ざるようにする．
void select_pivot_random(pivot_type *pivot, ftr_type median, struct_dataset *ds)
{
	static dist_type sample_dist[SAMPLE_SIZE_RADIUS];

	int dim;
	for(dim = 0; dim < PJT_DIM; dim++) {
		for(int i = 0; i < FTR_DIM; i++) {
			int c = (random() % (FTR_MAX - FTR_MIN + 1)) + FTR_MIN;
			pivot->p[dim][i] = c < median[i] ? FTR_MIN : FTR_MAX;
//			#ifndef PARTITION_TYPE_PQBP
//			pivot->p[dim][i] = c < median[i] ? FTR_MIN : FTR_MAX;
//			#else
//			if(i < PART_START(dim) || i >= PART_START(dim) + PART_DIM(dim)) {
//				pivot->p[dim][i] = 0; // 使用しないところはすべて0にしておく．
//			} else {
//				pivot->p[dim][i] = c < median[i] ? FTR_MIN : FTR_MAX;
//			}
//			#endif
		}
		// 半径計算
		for(int i = 0; i < SAMPLE_SIZE_RADIUS; i++) {
			int x = random() % ds->num_data;
			#ifndef PARTITION_TYPE_PQBP
			sample_dist[i] = DISTANCE(ds->ftr_id[x].ftr, pivot->p[dim], FTR_DIM);
			#else
			sample_dist[i] = PART_DISTANCE(ds->ftr_id[x].ftr, pivot->p[dim], PART_START(dim), PART_DIM(dim));
			#endif
		}
		insertion_sort(sample_dist, SAMPLE_SIZE_RADIUS);
		pivot->r[dim] = sample_dist[random() % SAMPLE_SIZE_RADIUS]; 
	}
}

#endif


#ifndef EXPANDED_SKETCH

static int comp_sketch_2(const void *a, const void *b) {

	if(*(sketch_type *)a < *(sketch_type *)b)
		return -1;
	else if(*(sketch_type *)a == *(sketch_type *)b)
		return 0;
	else
		return 1;
	
}

#else

static int comp_sketch_2(const void *a, const void *b) 
{
	sketch_type *x = (sketch_type *)a, *y = (sketch_type *)b;
	for(int j = 0; j < SKETCH_SIZE; j++) {
		if((*x)[j] < (*y)[j])
			return -1;
		else if((*x)[j] == (*y)[j])
			continue;
		else
			return 1;
	}
	return 0;
}

#endif

// sk[0], ... , sk[SAMPLE_SIZE - 1] 内の衝突の組合せ数を求める．
// 値がオーバーフローしないように，関数の返り値は double にしている．
// sk の要素数は，マクロのSAMPLE_SIZE．ただし，関数の引数に変更した方がよいかも．
// 現状の衝突の求め方は，素朴なものなので，高速化版の実装を復元した方がよい．
double collision(int num_sk, sketch_type sk[])
{
	double n;       // 衝突している組の個数
 	double score = 0;       // スコア
	static sketch_type *temp = NULL;
	if(temp == NULL) {
		temp = (sketch_type *)malloc(sizeof(sketch_type) * num_sk);
	}
	for(int i = 0; i < num_sk; i++) {
		#ifndef EXPANDED_SKETCH
		temp[i] = sk[i];
		#else
		for(int j = 0; j < SKETCH_SIZE; j++) {
			temp[i][j] = sk[i][j];
		}
		#endif
	}
	qsort(temp, num_sk, sizeof(sketch_type), comp_sketch_2); // skのコピーをソート
	for (int i = 0; i < num_sk - 1; i++) {
		n = 0;
		#ifdef EXPANDED_SKETCH
		while(i < num_sk - 1 && comp_sketch_2(&temp[i], &temp[i + 1]) == 0) {
			n++;
			i++;
		}
		#else
		while(i < num_sk - 1 && temp[i] == temp[i + 1]) {
			n++;
			i++;
		}
		#endif
		if(n > 0) {
			n++;
			score += n * (n - 1) / 2;
		}
	}
	return score;
}

double variance(ftr_element_type a[], int n) 
{
	int i;
	double sa, sa2, ava, va;
//	sum ( x - a )^2 = sum (x^2) - 2* sum(x * a) + n * a^2
//                  = sum x^2 - 2n a^2 + na^2 = sum x^2 - na^2
	
	sa = sa2 = 0;
	for(i = 0; i < n; i++) {
		sa += a[i];
		sa2 += a[i] * a[i];
	}
	ava = sa / n;
	va = sa2 - n * ava * ava;

	return va / n;
}

double correl(dist_type a[], dist_type b[], int n) 
{
	int i;
	double sa, sb, sa2, sb2, ava, avb, va, vb, cov;
//	sum ( x - a )^2 = sum (x^2) - 2* sum(x * a) + n * a^2
//                  = sum x^2 - 2n a^2 + na^2 = sum x^2 - na^2
	
	sa = sb = sa2 = sb2 = 0;
	for(i = 0; i < n; i++) {
		sa += a[i];
		sa2 += a[i] * a[i];
		sb += b[i];
		sb2 += b[i] * b[i];
	}
	ava = sa / n;
	va = sa2 - n * ava * ava;
	avb = sb / n;
	vb = sb2 - n * avb * avb;
	cov = 0;
	for(i = 0; i < n; i++) {
		cov += (a[i] - ava) * (b[i] - avb);
	}

//	printf("ava = %8.6f, avb = %8.6f, sa2 = %10.2f, sb2 = %10.2f", ava, avb, sa2, sb2);
	return cov / sqrt(va * vb);
	
}

// wide スケッチ用は，まずは，QBP のみで 
// optimize_pivot_by_precision // LS and AIR

double time_for_make_query = 0;
int count_make_query = 0;
int sum_make_query = 0;
double time_for_remake_query = 0;
int count_remake_query = 0;
int sum_remake_query = 0;
double time_for_make_sketch = 0;
int count_make_sketch = 0;
int sum_make_sketch = 0;
double time_for_make_y_sketch = 0;
int count_make_y_sketch = 0;
int sum_make_y_sketch = 0;
double time_for_eval = 0;
int count_eval = 0;
int sum_eval = 0;

#define SELECT_FROM(a,b) (random() % 2 ? a : b)

#ifdef PARTITION_TYPE_SQBP
void check_used(pivot_type *pivot)
{
	for(int pdim = 0; pdim < PJT_DIM; pdim++) {
		for(int n = 0; n < pivot->num_used[pdim]; n++) {
			if(pivot->p[pdim][pivot->used[pdim][n]] == FTR_IGN) {
				printf("p[%d][%d] is not used, but marked USED!\n", pdim, pivot->used[pdim][n]);
				exit(0);
			}
		}
	}
}
#endif

#ifdef USE_AIR
// create work space for pivot selection by LS(local search) or AIR

// 目的関数の指定（精度）TRUNCATE_AT (1 ～ 89) (パーミル ‰) = K で候補数を打ち切って検索したときの精度
// ただし，w (PJT_DIM) >= 64 のときは，精度が容易に高くなるので，ppm で与える
//                    （候補数）90 <= obj < 100 → 精度が obj (%) になる候補数 K(%) (未調整)
// ただし，現状では上の精度でのみデバッグ・調整中
// 評価の集計方法（EVAL_MODE: 0 -> 正解数の割合，1 -> 正解の重み付きスコア合計）
// NUM_FLIPS:  1回の試行で同時にフリップ（0 と 255 を反転）する次元数

#ifdef NUM_TRIAL_AIR
#ifndef EVAL_BY_RANK_SCORE
void optimize_pivot_by_precision_AIR_flip(struct_work_for_pivot_selection *work)
{
	// 質問集合に対して，再サンプリングの最終サイズを半分で止めるようにする．#define USE_HALF 
	// USE_HALF は精度を目的関数とするときのみ，つまり，1 <= obj <= 89 にのみ対応

    pivot_type *pivot = work->pivot;
//    struct_dataset *ds_sample_QBP = work->ds_sample_QBP;
    struct_dataset *ds_query = work->ds_query;
	#ifndef N0
	#define N0 10
	#endif
	int n0 = N0;
	int reuse = REUSE;
	int resampling_size = 10;
	double Tr;
	int num_flips = NUM_FLIPS, num_flip_trials = 0;
	#ifndef REPLACE_WHOLE
		#ifndef NUM_FLIPS
		#define NUM_FLIPS 1
		#endif
		#if defined(PARTITION_TYPE_SQBP)
		int num_inc_trials = 0, num_dec_trials = 0;
		#elif defined(PARTITION_TYPE_CSQBP) && !defined(FIXED_J_START)
		int num_inc_trials = 0, num_dec_trials = 0;
		#endif
	#elif defined(HYBRID_REPLACE_FLIP)
		int num_flips, num_replace_trials = 0, num_inc_trials = 0, num_dec_trials = 0;
	#endif
	#ifdef VAR_FLIP
		#if !defined(REPLACE_WHOLE) || defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
			int f_max = NUM_FLIPS; // フリップの最大数（HYBRIDのときは最大移動半径）
		#endif
	#endif
	int not_improved = 0, final_check = 0;
	#ifndef CONVERGENCE_CHECK
		#define CONVERGENCE_CHECK 0
	#endif
	int num_queries = ds_query->num_data;
	int max_num_queries = num_queries;
	int num_accept = 0;
	#ifdef USE_HALF
		max_num_queries /= USE_HALF;
	#endif
	#ifdef REPLACE_WHOLE
		#ifndef REPLACE_TRIAL
			#define REPLACE_TRIAL 1
		#endif
		int j;
		int candidate[REPLACE_TRIAL];
		static ftr_type piv_candidate[REPLACE_TRIAL] = {NULL};
		int r_count;
		int piv_diff[REPLACE_TRIAL], piv_diff_min, piv_diff_min_n = 0;
	#endif
	static ftr_type piv_temp = NULL;
	dist_type rad_temp;
	#ifdef PARTITION_TYPE_SQBP
	int used_temp[FTR_DIM], num_used_temp;
	#elif defined(PARTITION_TYPE_CSQBP)
	int j_start_temp, num_j_temp;
	#endif
	int dim, axi[FTR_DIM];
	int accept;
	double eval_init, eval, eval_best, prec_init, prec, prec_best;
	#ifdef DUAL_SAMPLE_DS
	double eval_init_2, eval_2, prec_init_2, prec_2;
	#endif

	make_sketch(work, 0);
	#ifndef EVAL_BY_SEQUENTIAL_FILTERING // スケッチの列挙を用いるためにはバケットが必要
	make_idx_bkt(work->sketch, work->ds_sample->num_data, &work->bucket->idx, &work->bucket->bkt);
	#endif
	for(int i = 0; i < PART_DIM(0); i++) { axi[i] = i; } // Flipする座標軸を乱択するときにshuffleする．
	int obj = TRUNCATE_AT, mode = EVAL_MODE;
	make_query_sketch_for_resample(max_num_queries, work, 0);
	eval_best = eval_init = EVAL_PRECISION(obj, max_num_queries, mode, &prec_init, work);
	#if PJT_DIM < 64
	printf("(1-1) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", (double)obj / 10, eval_init, prec_init, max_num_queries, reuse);
	#else
	printf("(1-1) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", obj, eval_init, prec_init, max_num_queries, reuse);
	#endif

	#ifdef DUAL_SAMPLE_DS
		make_sketch(work, 1);
		#ifndef EVAL_BY_SEQUENTIAL_FILTERING
		make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
		#endif
		make_query_sketch_for_resample(max_num_queries, work, 1);
		eval_init_2 = EVAL_PRECISION(obj, max_num_queries, mode + 2, &prec_init_2, work);
		#if PJT_DIM < 64
		printf("(1-2) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", (double)obj / 10, eval_init_2, prec_init_2, max_num_queries, reuse);
		#else
		printf("(1-2) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", obj, eval_init_2, prec_init_2, max_num_queries, reuse);
		#endif
	#endif

	// なぜか，ここでresample_queryを1000回行っていたが，理由が不明（たぶん不要なのでコメントアウト）
	// for(i = 0; i < 1000; i++) {
	// 	resample_query(max_num_queries, work);
	// }
	for(int i = 0, reuse_c = 0; i < NUM_TRIAL_AIR + NUM_TRIAL_LS + CONVERGENCE_CHECK; i++, reuse_c = (reuse_c + 1) < reuse ? reuse_c + 1 : 0) {
		if(i == NUM_TRIAL_AIR) { // DO Local Search using whole queries
			resampling_size = max_num_queries;
			printf("Goto local search: trials = %d\n", NUM_TRIAL_LS);

			make_sketch(work, 0);
			#ifndef EVAL_BY_SEQUENTIAL_FILTERING
			make_idx_bkt(work->sketch, work->ds_sample->num_data, &work->bucket->idx, &work->bucket->bkt);
			#endif
			make_query_sketch_for_resample(resampling_size, work, 0);
			eval_best = EVAL_PRECISION(obj, resampling_size, mode, &prec_best, work);
			#if PJT_DIM < 64
			printf("(2-1) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", (double)obj / 10, eval_best, prec_best, resampling_size, i);
			#else
			printf("(2-1) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", obj, eval_best, prec_best, resampling_size, i);
			#endif

			#ifdef DUAL_SAMPLE_DS
			make_sketch(work, 1);
			#ifndef EVAL_BY_SEQUENTIAL_FILTERING
			make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
			#endif
			make_query_sketch_for_resample(resampling_size, work, 1);
			eval_2 = EVAL_PRECISION(obj, resampling_size, mode + 2, &prec_2, work);
			#if PJT_DIM < 64
			printf("(2-2) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", (double)obj / 10, eval_2, prec_2, resampling_size, i);
			#else
			printf("(2-2) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", obj, eval_2, prec_2, resampling_size, i);
			#endif
			#endif
		}
		if(i == NUM_TRIAL_AIR + NUM_TRIAL_LS) {
			fprintf(stderr, "Goto convergence check: trials = %d\n", CONVERGENCE_CHECK);
			printf("Goto convergence check: trials = %d\n", CONVERGENCE_CHECK);
			final_check = 1;
		} else if(i < NUM_TRIAL_AIR && reuse_c == 0) {
			// AIR では，REUSE回毎に再サンプリングを行う．
			int Ti = i + REUSE;
			if(Ti > NUM_TRIAL_AIR) Ti = NUM_TRIAL_AIR - 1;
			Tr = 1 - (double)Ti / (NUM_TRIAL_AIR == 0 ? 1 : NUM_TRIAL_AIR); // Tr = remain; 1 - Tr = progress;
			if(T_POWER >= 1.0) {
				Tr = pow(Tr, T_POWER);
			} else {
				Tr = Tr * pow(T_POWER, 1 - Tr); // remain^aplha * beta^progress; alpha = 1, beta = T_POWER;
			}
			resampling_size = (double)max_num_queries / ((double)(max_num_queries - n0) / n0 * Tr * Tr + 1);
			resample_query(resampling_size, work);
			make_query_sketch_for_resample(resampling_size, work, 0);
//			make_sketch(work, 0);
//			make_query_sketch_for_resample(max_num_queries, work, 0);
			#ifndef EVAL_BY_SEQUENTIAL_FILTERING
			make_idx_bkt(work->sketch, work->ds_sample->num_data, &work->bucket->idx, &work->bucket->bkt);
			#endif
			eval_best = EVAL_PRECISION(obj, resampling_size, mode, &prec_best, work);
			#if PJT_DIM < 64
			printf("(3) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\r", (double)obj / 10, eval_best, prec_best, resampling_size, i);
			#else
			printf("(3) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\r", obj, eval_best, prec_best, resampling_size, i);
			#endif
			fflush(stdout);
		} else {
			// LS（CONVERGENCE_CHECK）では，再サンプリングは行わない．
		}
		// ピボット（dim = 0, ... , PJT_DIM)と次元 (axi = 0, ... , FTR_DIM) を乱択
		// pivot.piv0[dim][axi] の値を反転（フリップ）（0 <==> 255 (DeCAF)) or (-127 <==> 127 (Deep1B))
		// 半径を更新
		// おそらく，final_checkはPQBPではうまく動かない（PQBPのFlipが正しく動くように変更したため）
		if(final_check) {
			if(final_check == 1) {
				dim = 0;
				axi[0] = 0;
//				num_flips = 1;
				final_check = 2;
			} else if(final_check == 2) {
				axi[0]++;
				if(axi[0] >= FTR_DIM) {
					axi[0] = 0;
					dim++;
					if(dim >= PJT_DIM) {
						dim = 0;
					}
				}
			}
			fprintf(stderr, "Convergence check (i = %7d): dim = %2d, axi = %2d, not_improved = %4d\r", i - NUM_TRIAL_AIR - NUM_TRIAL_LS, dim, axi[0], not_improved);
		} else {
			#ifndef USE_MEDIAN_AS_PIVOT
			dim = random() % PJT_DIM; // ピボットの内の一つを乱択して取り換えてみる．
			#else
			dim = (random() % (PJT_DIM - 1)) + 1; // ピボットの内の一つを乱択して取り換えてみる．
			// ただし，dim = 0 は，med を中心点としているので，変更しないので，これを選ばないように．
			#endif
//			printf("Try change dim = %d: ", dim);

			// 現在のピボットを退避する．
			if(piv_temp == NULL) {
				piv_temp = (ftr_type)malloc(sizeof(ftr_element_type) * FTR_DIM);
			}
			memcpy(piv_temp, pivot->p[dim], sizeof(ftr_element_type) * FTR_DIM);
			rad_temp = pivot->r[dim];
			#ifdef PARTITION_TYPE_SQBP
				memcpy(used_temp, pivot->used[dim], sizeof(int) * FTR_DIM);
				num_used_temp = pivot->num_used[dim];
			#elif defined(PARTITION_TYPE_CSQBP)
				j_start_temp = pivot->j_start[dim];
				num_j_temp = pivot->num_j[dim];
			#endif

			#if defined(REPLACE_WHOLE) || defined(HYBRID_REPLACE_FLIP)
				if(i < NUM_TRIAL_AIR) { // LS になったら FLIP に変更する．
					struct_dataset *QBP_sample = work->ds_sample_QBP; // QBP（2値量子化）の元を乱択するためのデータセット
					#ifdef DUAL_SAMPLE_DS
					#ifdef QBP_FROM_DATASET_2
					QBP_sample = work->ds_sample_2; // 評価用とは別のデータセットを用いたQBP
					#endif
					#endif
					#ifdef HYBRID_REPLACE_FLIP
						num_flips = (int)(0.9 + sqrt((double)(NUM_TRIAL_AIR + NUM_TRIAL_LS - i) / (NUM_TRIAL_AIR + NUM_TRIAL_LS + 1)) * f_max);
						if(num_flips <= 0) num_flips = 1;
					#endif
					// ピボットを一つ(dim次元のもの)を全部取り換える．REPLACE_TRIAL個の候補から現在のピボットとの違いが最小のものを選ぶ．
					if(piv_candidate[0] == NULL) {
						for(j = 0; j < REPLACE_TRIAL; j++) { 
							piv_candidate[j] = (ftr_type)malloc(sizeof(ftr_element_type) * FTR_DIM);
						}
					}
					for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
						#ifndef MAKE_PIVOT_FROM_OUTLIER
						candidate[r_count] = random() % QBP_sample->num_data;
						#else
						candidate[r_count] = work->outlier[random() % work->num_outliers];
						#endif
					}
	//				#ifdef _OPENMP
	//				#pragma omp parallel for
	//				#endif
					for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
						#ifndef TERNARY_QUANTIZATION
						make_pivot_center_for_QBP(dim, piv_candidate[r_count], QBP_sample->ftr_id[candidate[r_count]].ftr, work->med);
						#else
						make_pivot_center_for_QBP(dim, piv_candidate[r_count], QBP_sample->ftr_id[candidate[r_count]].ftr, work->ave, work->stdev);
						#endif
						// SQBPでもピボットの中心点は未使用部分も含めてすべての座標に量子化値（FTR_MINまたはFTR_MAX）を求めるので，QBPと同じ方法で作成する
						#ifdef PARTITION_TYPE_SQBP
						piv_diff[r_count] = difference_SQBP(piv_candidate[r_count], pivot->p[dim], pivot->used[dim], pivot->num_used[dim]);
						#elif defined(PARTITION_TYPE_CSQBP)
						piv_diff[r_count] = difference_CSQBP(piv_candidate[r_count], pivot->p[dim], pivot->j_start[dim], pivot->num_j[dim]);
						#else
						piv_diff[r_count] = difference_QBP(dim, piv_candidate[r_count], pivot->p[dim]);
						#endif
					}
					// 現在のピボットの中心点との違いが最小のものを選ぶ
					piv_diff_min = FTR_DIM;
					for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
						if(piv_diff[r_count] > 0 && piv_diff[r_count] < piv_diff_min) {
							piv_diff_min = piv_diff[r_count];
							piv_diff_min_n = r_count;
						}
					}

					#ifdef HYBRID_REPLACE_FLIP // Replace を行って，移動距離の残りをflipする．
					piv_diff_min = 0;
					if(piv_diff_min <= num_flips) { // 違いが移動半径以内のときのみ置き換えを試みる．あまり違いが大きなものとは置き換えない．
					num_replace_trials++;
					#endif
					// 現在のピボットを選んだものに置き換える．
					memcpy(pivot->p[dim], piv_candidate[piv_diff_min_n], sizeof(ftr_element_type) * FTR_DIM);
					// used, num_used（j_start, num_j）は元のをそのまま用いる
					#ifdef HYBRID_REPLACE_FLIP
					num_flips -= piv_diff_min;
					}
					#endif
					#ifdef PARTITION_TYPE_SQBP
						while(num_flips > 0) { // 移動半径の残りだけ used を増減する
							if(random() % 2) {
								// used を増やす
								num_inc_trials++;
								if(pivot->num_used[dim] >= FTR_DIM) {
									num_flips--;
									continue;
								}
								int r = random() % (FTR_DIM - pivot->num_used[dim]);	// 未使用部分 used[dim][num_used[dim]], ... , used[dim][FTR_DIM - 1] から一つを乱択
								int t = pivot->used[dim][pivot->num_used[dim] + r];		// 選んだものとused[dim][num_used[dim]]をswap．
								pivot->used[dim][pivot->num_used[dim] + r] = pivot->used[dim][pivot->num_used[dim]];
								pivot->used[dim][pivot->num_used[dim]] = t;
								insert(pivot->used[dim], pivot->num_used[dim]);			// 使用部分をソートする場合は，使用部分にused[dim][num_used[dim]]をinsertする．
								pivot->num_used[dim]++;									// 移動距離は，1．
								num_flips--;
							} else {
								// used を減らす
								num_dec_trials++;
								if(pivot->num_used[dim] == 0) {
									num_flips--;
									continue;
								}
								int r = random() % pivot->num_used[dim];				// 使用部分 used[dim][0], ... , used[dim][num_used[dim] - 1]から一つを乱択
								int t = pivot->used[dim][pivot->num_used[dim] - 1];		// 選んだものとused[dim][num_used[dim] - 1]をswap
								pivot->used[dim][pivot->num_used[dim] - 1] = pivot->used[dim][r];
								pivot->used[dim][r] = t;
								pivot->num_used[dim]--;									// 移動距離は，1．
								num_flips--;
							}
						}
					#elif defined(PARTITION_TYPE_CSQBP) && !defined(FIXED_J_START) // CSQBP
						while(num_flips > 0) { // 移動半径の残りだけ j_start か num_j を増減する
						#ifdef FIXED_NUM_J
							printf("FIXED_NUM_J\n"); getchar();
							switch(random() % 2) {
							case 0: 
								// j_start を増やす
								pivot->j_start[dim] = (pivot->j_start[dim] + 1) % FTR_DIM;
								num_flips -= 2;
								break;
							case 1:
								// j_start を減らす
								pivot->j_start[dim] = (pivot->j_start[dim] - 1);
								if(pivot->j_start[dim] < 0) pivot->j_start[dim] += FTR_DIM;
								num_flips -= 2;
								break;
							}
						#else
							switch(random() % 4) {
							case 0: 
								// j_start を増やす
								pivot->j_start[dim] = (pivot->j_start[dim] + 1) % FTR_DIM;
								num_flips -= 2;
								break;
							case 1:
								// j_start を減らす
								pivot->j_start[dim] = (pivot->j_start[dim] - 1);
								if(pivot->j_start[dim] < 0) pivot->j_start[dim] += FTR_DIM;
								num_flips -= 2;
								break;
							case 2:
								// num_j を増やす
								num_inc_trials++;
								if(pivot->num_j[dim] < FTR_DIM) {
									pivot->num_j[dim]++;
								}
								num_flips--;
								break;
							case 3:
								// num_j を減らす
								num_dec_trials++;
								if(pivot->num_j[dim] >= 2) {
									pivot->num_j[dim]--;
								} else { // 使用次元が0個になる前に，別のものを乱択
									pivot->num_j[dim] = SELECT_DIM / 2;
									pivot->j_start[dim] = random() % FTR_DIM;
								}
								num_flips--;
								break;
							}
						#endif
						}
					#endif
				} else {
					// LS になったら FLIP に切り替える．
					// 選んだピボットの中心座標のnum_flips個を乱択してフリップ（最大値FTR_MAX <=> と最小値FTR_MIN）
					if(i == NUM_TRIAL_AIR) {
						fprintf(stderr, "In Local Search: REPLACE_WHOLE is swithced to FLIP.\n");
					}
					num_flips = 1;
					#ifdef PARTITION_TYPE_QBP
						num_flip_trials++;
						shuffle(axi, PART_DIM(0), num_flips);
						for(int j = 0; j < num_flips; j++) {
							int m = axi[j] + PART_START(dim);
							#ifndef TERNARY_QUANTIZATION
							pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
							#else
							if(pivot->p[dim][m] == FTR_MIN) {
								pivot->p[dim][m] = (random() % 2 ? FTR_MAX : work->med[dim]);
							} else if(pivot->p[dim][m] == FTR_MAX) {
								pivot->p[dim][m] = (random() % 2 ? FTR_MIN : work->med[dim]);
							} else {
								pivot->p[dim][m] = (random() % 2 ? FTR_MAX : FTR_MIN);
							}
							#endif
						}
					#else
						num_flip_trials++;
						shuffle(axi, PART_DIM(0), num_flips);
						for(int j = 0; j < num_flips; j++) {
							int m = axi[j] + PART_START(dim);
							pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
						}
					#endif
				}
			#else // REPLACE_WHOLE
				// 選んだピボットの中心座標のnum_flips個を乱択してフリップ（最大値FTR_MAX <=> と最小値FTR_MIN）
				#ifdef VAR_FLIP
					num_flips = (int)(0.9 + sqrt((double)(NUM_TRIAL_AIR + NUM_TRIAL_LS - i) / (NUM_TRIAL_AIR + NUM_TRIAL_LS + 1)) * f_max);
					if(num_flips <= 0) num_flips = 1;
				#endif
				#ifdef PARTITION_TYPE_QBP
					num_flip_trials++;
					shuffle(axi, PART_DIM(0), num_flips);
					for(int j = 0; j < num_flips; j++) {
						int m = axi[j] + PART_START(dim);
						#ifndef TERNARY_QUANTIZATION
						pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
						#else
						if(pivot->p[dim][m] == FTR_MIN) {
							pivot->p[dim][m] = (random() % 2 ? FTR_MAX : work->med[dim]);
						} else if(pivot->p[dim][m] == FTR_MAX) {
							pivot->p[dim][m] = (random() % 2 ? FTR_MIN : work->med[dim]);
						} else {
							pivot->p[dim][m] = (random() % 2 ? FTR_MAX : FTR_MIN);
						}
						#endif
					}
				#else
					num_flip_trials++;
					shuffle(axi, PART_DIM(0), num_flips);
					for(int j = 0; j < num_flips; j++) {
						int m = axi[j] + PART_START(dim);
						pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
					}
				/*
				while(num_flips > 0) {
					switch(random() % 3) {
					case 0:	// used を増やす
						num_inc_trials++;
						if(pivot->num_used[dim] < FTR_DIM) { // 未使用次元が残っているときのみ
						int r = random() % (FTR_DIM - pivot->num_used[dim]);	// 未使用部分 used[dim][num_used[dim]], ... , used[dim][FTR_DIM - 1] から一つを乱択
						int t = pivot->used[dim][pivot->num_used[dim] + r];		// 選んだものとused[dim][num_used[dim]]をswap．
						pivot->used[dim][pivot->num_used[dim] + r] = pivot->used[dim][pivot->num_used[dim]];
						pivot->used[dim][pivot->num_used[dim]] = t;
						insert(pivot->used[dim], pivot->num_used[dim]);			// 使用部分をソートする場合は，使用部分にused[dim][num_used[dim]]をinsertする．
						pivot->num_used[dim]++;									// 移動距離は，1．
						}
						break;
					case 1:	// used を減らす
						num_dec_trials++;
						if(pivot->num_used[dim] > 0) {  // 使用次元が残っているときのみ
							int r = random() % pivot->num_used[dim];				// 使用部分 used[dim][0], ... , used[dim][num_used[dim] - 1]から一つを乱択
							int t = pivot->used[dim][pivot->num_used[dim] - 1];		// 選んだものとused[dim][num_used[dim] - 1]をswap
							pivot->used[dim][pivot->num_used[dim] - 1] = pivot->used[dim][r];
							pivot->used[dim][r] = t;
							pivot->num_used[dim]--;									// 移動距離は，1．
						}
						break;
					default: // used の次元をフリップ 
						num_flip_trials++;
						if(pivot->num_used[dim] > 0) {
							int r = random() % pivot->num_used[dim];
							pivot->p[dim][r] = pivot->p[dim][r] == FTR_MIN ? FTR_MAX : FTR_MIN;
						}
					}
					num_flips--;
				}
				*/
				#endif
/*
				#ifndef PARTITION_TYPE_SQBP
					shuffle(axi, PART_DIM(0), num_flips);
					for(int j = 0; j < num_flips; j++) {
						int m = axi[j] + PART_START(dim);
						pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
					}
				#else
//					printf("before: num_used = %d\n", pivot->num_used[dim]);
					for(int h = 0; h < FTR_DIM; h++) sub_axi[h] = h;
					shuffle(sub_axi, pivot->num_used[dim] * 2 > FTR_DIM ? FTR_DIM : pivot->num_used[dim] * 2, num_flips);
					for(int j = 0; j < num_flips; j++) {
						if(sub_axi[j] < pivot->num_used[dim]) {
							int m = pivot->used[dim][sub_axi[j]]; // 使用中（FTR_MINまたはFTR_MAX）
//							if(random() % (pivot->num_used[dim] + num_flips) < num_flips) {
								// 使用する座標軸を減らす
									if(pivot->p[dim][m] == FTR_MIN) {
										pivot->p[dim][m] = FTR_IGN;
									} else if(pivot->p[dim][m] == FTR_MAX) {
										pivot->p[dim][m] = FTR_IGN;
									} else {
										printf("Conflict: used axix is not used\n");
										printf("Used table = ");
										for(int x = 0; x < pivot->num_used[dim]; x++) {
											printf("used[%d] = %d\n", x, pivot->used[dim][x]);
										}
										exit(0);
									}
//							} else {
								// 座標軸を変更（数はそのまま）FTR_MIN <=> FTR_MAX のフリップ
//								pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);
//							}
						} else {
							// 使用する座標軸を増やす
							int m = sub_axi[j];
							int cnt = 0;
							while(pivot->p[dim][m] != FTR_IGN) {
								cnt++;
								m++;
								if(m >= FTR_DIM) m = 0;
								if(cnt >= FTR_DIM) break; // 未使用がないので，増やせないからスキップ
							}
							if(cnt < FTR_DIM) pivot->p[dim][m] = (random() % 2 ? FTR_MIN : FTR_MAX);
						}
					}
					pivot->num_used[dim] = 0;
					for(int j = 0; j < FTR_DIM; j++) {
						if(pivot->p[dim][j] != FTR_IGN) {
							pivot->used[dim][pivot->num_used[dim]++] = j;
						}
					}
//					printf("after: num_used = %d\n", pivot->num_used[dim]);
//					getchar();
				#endif
*/
			#endif // REPLACE_WHOLE & FLIP
//fprintf(stderr, "compute rad = %d\n", pivot->r[dim]);
			#ifdef UNBALANCED_PARTITION
			pivot->r[dim] = compute_unbalanced_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#else
			pivot->r[dim] = compute_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#endif
//fprintf(stderr, "rad = %d\n", pivot->r[dim]);
		}

		make_y_sketch(work, dim);
		#ifndef EVAL_BY_SEQUENTIAL_FILTERING
		make_idx_bkt(work->y_sketch, work->ds_sample->num_data, &work->y_bucket->idx, &work->y_bucket->bkt);
		#endif
		remake_query_sketch_for_resample(dim, resampling_size, work);
		accept = 0;
		sketch_type *temp_sketch;
		struct_bucket *temp_bucket;
		temp_sketch =work->sketch; work->sketch = work->y_sketch; work->y_sketch = temp_sketch; // 精度評価のために sketch と y_sketch を交換
		temp_bucket = work->bucket; work->bucket = work->y_bucket; work->y_bucket = temp_bucket; // 精度評価のために bucket と y_bucket を交換
		eval = EVAL_PRECISION(obj, resampling_size, mode, &prec, work);
		if(eval > eval_best) {
//			printf("best = %20.15lf, eval = %20.15lf, Accepted\n", eval_best, eval);
			if(final_check) {
				if(eval_best == eval) {
					not_improved++;
				} else {
					not_improved = 0;
				}
			}
			accept = 1;
			eval_best = eval;
			prec_best = prec;
		} else {
//			printf("best = %20.15lf, eval = %20.15lf: NOT Accepted\n", eval_best, eval);
			if(final_check) {
			not_improved++;
			}
		}
//		printf("(3') Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", obj, eval, prec, resampling_size, i);
		if(!accept) { // 元に戻す．
			memcpy(pivot->p[dim], piv_temp, sizeof(ftr_element_type) * FTR_DIM);
			pivot->r[dim] = rad_temp;
			#ifdef PARTITION_TYPE_SQBP
			pivot->num_used[dim] = num_used_temp;
			memcpy(pivot->used[dim], used_temp, sizeof(int) * FTR_DIM);
			#elif defined(PARTITION_TYPE_CSQBP)
			pivot->j_start[dim] = j_start_temp;
			pivot->num_j[dim] = num_j_temp;
			#endif
			temp_sketch = work->sketch; work->sketch = work->y_sketch; work->y_sketch = temp_sketch; // 元に戻す．
			temp_bucket = work->bucket; work->bucket = work->y_bucket; work->y_bucket = temp_bucket; // 元に戻す．
			remake_query_sketch_for_resample(dim, resampling_size, work);
		} else {
			num_accept++;
		}
		int trial, ii;
		if(i < NUM_TRIAL_AIR) {
			ii = i;
			trial = NUM_TRIAL_AIR;
		} else {
			ii = i - NUM_TRIAL_AIR;
			trial = NUM_TRIAL_LS;
		}
		if(((ii < trial * 0.9) && (ii % (trial / 10) == 0)) || ((ii >= trial * 0.9) && (ii % (trial / 100) == 0))) {
//		if(((i < NUM_TRIAL_AIR * 0.9) && (i % (NUM_TRIAL_AIR / 10) == 0)) || ((i >= NUM_TRIAL_AIR * 0.9) && (i % (NUM_TRIAL_AIR / 100) == 0))) {
//		if((((NUM_TRIAL_AIR <= 1000) || (i >= NUM_TRIAL_AIR * 0.9)) && (i % 100 == 0)) || ((i + 1) % 1000 == 0)) {
			#if PJT_DIM < 64
			printf("\n(4) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", (double)obj / 10, eval_best, prec_best, resampling_size, i);
			#else
			printf("\n(4) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", obj, eval_best, prec_best, resampling_size, i);
			#endif
			#ifdef INTERMEDIATE
				#ifdef PARTITION_TYPE_SQBP
				double ave_num = 0;
				for(int g = 0; g < PJT_DIM; g++) {
					ave_num += work->pivot->num_used[g];
				}
				ave_num /= PJT_DIM;
				int chk[FTR_DIM];
				for(int g = 0; g < PJT_DIM; g++) {
					for(int h = 0; h < FTR_DIM; h++) chk[h] = 0;
					for(int h = 0; h < FTR_DIM; h++) {
						int u = pivot->used[g][h];
						if(chk[u] || u < 0 || u > FTR_DIM) {
							printf("Duplicate used or invalid used in pivot[%d]: %d\n", g, pivot->used[g][h]);
							exit(0);
						} else {
							chk[u]++;
						}
					}
				}
				#elif defined(PARTITION_TYPE_CSQBP)
				double ave_num = 0;
				for(int g = 0; g < PJT_DIM; g++) {
					ave_num += work->pivot->num_j[g];
				}
				ave_num /= PJT_DIM;
				#endif 
				make_sketch(work, 0);
				make_query_sketch_for_resample(num_queries, work, 0);
				eval = EVAL_PRECISION(obj, num_queries, mode, &prec, work);
				#if defined(PARTITION_TYPE_QBP) || defined(PARTITION_TYPE_PQBP)
				#ifndef REPLACE_WHOLE
				printf("i = %6d, init = %10.8lf, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, num_flips = %d, flip_trials = %d, INTERMEDIATE\n", i, eval_init, eval, prec, num_accept, num_flips, num_flip_trials);
				#else
				printf("i = %6d, init = %10.8lf, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, INTERMEDIATE\n", i, eval_init, eval, prec, num_accept);
				#endif
				#elif defined(HYBRID_REPLACE_FLIP)
					#if defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
					printf("i = %6d, init = %10.8lf, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, ave_num_used = %8.2lf, num_rep = %d, num_inc = %d, num_dec = %d, INTERMEDIATE\n", i, eval_init, eval, prec, num_accept, ave_num, num_replace_trials, num_inc_trials, num_dec_trials);
					#else
					printf("i = %6d, init = %10.8lf, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, num_rep = %d, num_inc = %d, num_dec = %d, INTERMEDIATE\n", i, eval_init, eval, prec, num_accept, num_replace_trials, num_inc_trials, num_dec_trials);
					#endif
				#else
				printf("i = %6d, init = %10.8lf, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, ave_num_used = %8.2lf, num_inc = %d, num_dec = %d, num_flp = %d, INTERMEDIATE\n", i, eval_init, eval, prec, num_accept, ave_num, num_inc_trials, num_dec_trials, num_flip_trials);
				#endif
				if(i == 0) {eval_init = eval; prec_init = prec; }
				#ifdef DUAL_SAMPLE_DS
					make_sketch(work, 1);
					#ifndef EVAL_BY_SEQUENTIAL_FILTERING
					make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
					#endif
					make_query_sketch_for_resample(num_queries, work, 1);
					eval_2 = EVAL_PRECISION(obj, num_queries, mode + 2, &prec_2, work);
					printf("i = %6d, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, INTERMEDIATE (DUAL)\n", i, eval_2, prec_2, num_accept);
				#endif
			#endif
		}

		if(final_check && not_improved > PJT_DIM * FTR_DIM) {
			fprintf(stderr, "Convergence at i = %d\n", i - PJT_DIM * FTR_DIM);
			printf("Convergence at i = %d\n", i - PJT_DIM * FTR_DIM);
			break;
		}
	}
	
	#ifdef PARTITION_TYPE_SQBP
	int total_used[FTR_DIM] = {0};
	for(int i = 0; i < PJT_DIM; i++) {
		for(int j = 0; j < pivot->num_used[i]; j++) {
			total_used[pivot->used[i][j]]++;
		}
	}
	for(int i = 0; i < PJT_DIM; i++) {
		printf(", used[%3d] = %3d" + (i == 0) * 2, i, pivot->num_used[i]);
	}
	printf("\n");
	for(int i = 0; i < FTR_DIM; i++) {
		printf(", total_used[%3d] = %3d" + (i == 0) * 2, i, total_used[i]);
	}
	printf("\n");
	#endif
	fflush(stdout);
	printf("MARK, NUM_TRIAL_AIR, %d, PJT_DIM, %d, NUM_PART, %d, Num_accept, %6d\n", NUM_TRIAL_AIR, PJT_DIM, NUM_PART, num_accept);
	#ifdef QBP_FROM_DATASET_2
	printf("QBP_FROM_DATASET_2: ");
	#else
	printf("QBP_FROM_DATASET_1: ");
	#endif
	printf("dataset_1:\tInitial evaluation, %10.8lf, Initial precision, %10.8lf, ", eval_init, prec_init);
	printf("Final evaluation, %10.8lf, Final precision, %10.8lf\n", eval_best, prec_best);
	make_sketch(work, 0);
	#ifndef EVAL_BY_SEQUENTIAL_FILTERING
	make_idx_bkt(work->sketch, work->ds_sample->num_data, &work->bucket->idx, &work->bucket->bkt);
	#endif
	make_query_sketch_for_resample(num_queries, work, 0);
	eval = EVAL_PRECISION(obj, num_queries, mode, &prec, work);
	printf("dataset_1:\tInitial evaluation, %10.8lf, Initial precision, %10.8lf, ", eval_init, prec_init);
	printf("Final evaluation, %10.8lf, Final precision, %10.8lf\n", eval, prec);
	#ifdef DUAL_SAMPLE_DS
	make_sketch(work, 1);
	#ifndef EVAL_BY_SEQUENTIAL_FILTERING
	make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
	#endif
	make_query_sketch_for_resample(num_queries, work, 0);
	make_query_sketch_for_resample(num_queries, work, 1);
	eval_2 = EVAL_PRECISION(obj, num_queries, mode + 2, &prec_2, work);
	printf("dataset_2:\tInitial evaluation, %10.8lf, Initial precision, %10.8lf, ", eval_init_2, prec_init_2);
	printf("Final evaluation, %10.8lf, Final precision, %10.8lf\n", eval_2, prec_2);
	#endif
	printf("time for make query = %6.2lf, count make query = %d, sum_make_query = %d\n", time_for_make_query, count_make_query, sum_make_query);
	printf("time for remake query = %6.2lf, count remake query = %d, sum_remake_query = %d\n", time_for_remake_query, count_remake_query, sum_remake_query);
	printf("time for make sketch = %6.2lf, count make sketch = %d, sum_make_sketch = %d\n", time_for_make_sketch, count_make_sketch, sum_make_sketch);
	printf("time for make y_sketch = %6.2lf, count make y_sketch = %d, sum_make_y_sketch = %d\n", time_for_make_y_sketch, count_make_y_sketch, sum_make_y_sketch);
	printf("time for eval = %6.2lf, count eval = %d, sum_eval = %d\n", time_for_eval, count_eval, sum_eval);
//	printf("\nFinal evaluation = %10.8lf\n", eval_best);
}
#endif

#ifdef EVAL_BY_RANK_SCORE
void optimize_pivot_by_rank_score_AIR(struct_work_for_pivot_selection *work)
{
	int i0 = N0;    // 初期再サンプリングサイズ（データ）
	int q0 = Q0;    // 初期再サンプリングサイズ（質問）
    pivot_type *pivot = work->pivot;
//    struct_dataset *ds_query = work->ds_query;
	int reuse = REUSE;
	double Tr;
	#ifndef REPLACE_WHOLE
		#ifndef NUM_FLIPS
		#define NUM_FLIPS 1
		#endif
		int num_flips = NUM_FLIPS, num_inc_trials = 0, num_dec_trials = 0, num_flip_trials = 0;
		int f_max = NUM_FLIPS; // フリップの最大数（HYBRIDのときは最大移動半径）
	#else
		int num_replace_trials = 0;
		#ifdef HYBRID_REPLACE_FLIP
		int num_flips, num_flip_trials = 0;
		int f_max = NUM_FLIPS; // フリップの最大数（HYBRIDのときは最大移動半径）
		#endif
	#endif

	int num_queries = work->sample_query->num_samples;
	int max_num_queries = num_queries;
    int num_data = work->sample_data->num_samples;
    int max_num_data = num_data;
	int num_accept = 0;
	#ifdef REPLACE_WHOLE
		#ifndef REPLACE_TRIAL
			#define REPLACE_TRIAL 1
		#endif
		int j;
		int candidate[REPLACE_TRIAL];
		static ftr_type piv_candidate[REPLACE_TRIAL] = {NULL};
		int r_count;
		int piv_diff[REPLACE_TRIAL], piv_diff_min, piv_diff_min_n = 0;
	#endif
	static ftr_type piv_temp = NULL;
	dist_type rad_temp;
	#ifdef PARTITION_TYPE_SQBP
	int used_temp[FTR_DIM], num_used_temp;
	#elif defined(PARTITION_TYPE_CSQBP)
	int j_start_temp, num_j_temp;
	#endif
	int dim; // axi[FTR_DIM];
	int accept;
	double eval_init, eval, eval_best;

	make_data_sketch(work);
//	for(int i = 0; i < PART_DIM(0); i++) { axi[i] = i; } // Flipする座標軸を乱択するときにshuffleする．
	make_query_sketch_for_resample(max_num_queries, work, 0);
	#ifndef SCORE_BY_RANKING
	#define SCORE_BY_RANKING score_by_ranking
	#endif
	start_score_by_ranking();
	eval_best = eval_init = SCORE_BY_RANKING(work, 1);
	printf("(1) Eval = %12.8lf%%, #query = %5d, #data = %5d\n", eval_init, max_num_queries, max_num_data);

	for(int i = 0, reuse_c = 0; i < NUM_TRIAL_AIR + NUM_TRIAL_LS; i++, reuse_c = (reuse_c + 1) < reuse ? reuse_c + 1 : 0) { // AIRのmain loop
		if(i == NUM_TRIAL_AIR) { // DO Local Search using whole queries
			printf("Goto local search: trials = %d\n", NUM_TRIAL_LS);
			make_data_sketch(work);
			make_query_sketch_for_resample(max_num_queries, work, 0);
			eval_best = SCORE_BY_RANKING(work, 1);
			printf("(2) Eval = %12.8lf%%, #query = %5d, #data = %5d\n", eval_best, max_num_queries, max_num_data);
			work->num_resampled_queries = max_num_queries;
			work->num_resampled_data = max_num_data;
		}
		if(i < NUM_TRIAL_AIR && reuse_c == 0) { // AIR では，REUSE回毎に再サンプリングを行う．
//			printf("resampling\n"); fflush(stdout);
			int Ti = i + REUSE;
			if(Ti > NUM_TRIAL_AIR) Ti = NUM_TRIAL_AIR - 1;
			Tr = 1 - (double)Ti / (NUM_TRIAL_AIR == 0 ? 1 : NUM_TRIAL_AIR); // Tr = remain; 1 - Tr = progress;
			if(T_POWER >= 1.0) {
				Tr = pow(Tr, T_POWER);
			} else {
				Tr = Tr * pow(T_POWER, 1 - Tr); // remain^aplha * beta^progress; alpha = 1, beta = T_POWER;
			}
			work->num_resampled_queries = (double)max_num_queries / ((double)(max_num_queries - q0) / q0 * Tr * Tr + 1);
			resample_query(work->num_resampled_queries, work);
//			printf("resampled queries = ");
//			for(int x = 0; x < work->num_resampled_queries; x++) {
//				printf("%5d", work->query_sketch[x]->query.query_num);
//			}
//			printf("\n");
			make_query_sketch_for_resample(work->num_resampled_queries, work, 0);
			work->num_resampled_data = (double)max_num_data / ((double)(max_num_data - i0) / i0 * Tr * Tr + 1);
			resample_data(work);
//			printf("resampled data = ");
//			for(int x = 0; x < work->num_resampled_data; x++) {
//				printf("%5d", work->d_idx[x]);
//			}
//			printf("\n");
			eval_best = SCORE_BY_RANKING(work, 0);
			printf("(3) Eval = %12.8lf%%, #query = %5d, #data = %5d\r", eval_best, work->num_resampled_queries, work->num_resampled_data);
//			getchar();
		}
		dim = random() % PJT_DIM; // ピボットの内の一つを乱択して取り換えてみる．
//		printf("Try change dim = %d\n", dim); fflush(stdout);
		// 現在のピボットを退避する．
		if(piv_temp == NULL) {
			piv_temp = (ftr_type)malloc(sizeof(ftr_element_type) * FTR_DIM);
		}
		memcpy(piv_temp, pivot->p[dim], sizeof(ftr_element_type) * FTR_DIM);
		rad_temp = pivot->r[dim];
		#ifdef PARTITION_TYPE_SQBP
			memcpy(used_temp, pivot->used[dim], sizeof(int) * FTR_DIM);
			num_used_temp = pivot->num_used[dim];
		#elif defined(PARTITION_TYPE_CSQBP)
			j_start_temp = pivot->j_start[dim];
			num_j_temp = pivot->num_j[dim];
		#endif
//		printf("Make backup copy of pivot OK\n"); fflush(stdout);

		// 現在の状態の近傍（遷移先候補）を求める
		#if defined(REPLACE_WHOLE)
			struct_dataset *QBP_sample = work->ds_sample_QBP; // QBP（2値量子化）の元を乱択するためのデータセット
			#ifdef HYBRID_REPLACE_FLIP
			num_flips = (int)(0.9 + sqrt((double)(NUM_TRIAL_AIR + NUM_TRIAL_LS - i) / (NUM_TRIAL_AIR + NUM_TRIAL_LS + 1)) * f_max);
			if(num_flips <= 0) num_flips = 1;
			#endif
			// ピボットを一つ(dim次元のもの)を全部取り換える．REPLACE_TRIAL個の候補から現在のピボットとの違いが最小のものを選ぶ．
			if(piv_candidate[0] == NULL) {
				for(j = 0; j < REPLACE_TRIAL; j++) { 
					piv_candidate[j] = (ftr_type)malloc(sizeof(ftr_element_type) * FTR_DIM);
				}
			}
			for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
				candidate[r_count] = random() % QBP_sample->num_data;
			}
			for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
				make_pivot_center_for_QBP(dim, piv_candidate[r_count], QBP_sample->ftr_id[candidate[r_count]].ftr, work->med);
				// SQBPでもピボットの中心点は未使用部分も含めてすべての座標に量子化値（FTR_MINまたはFTR_MAX）を求めるので，QBPと同じ方法で作成する
				#ifdef PARTITION_TYPE_SQBP
				piv_diff[r_count] = difference_SQBP(piv_candidate[r_count], pivot->p[dim], pivot->used[dim], pivot->num_used[dim]);
				#elif defined(PARTITION_TYPE_CSQBP)
				piv_diff[r_count] = difference_CSQBP(piv_candidate[r_count], pivot->p[dim], pivot->j_start[dim], pivot->num_j[dim]);
				#else
				piv_diff[r_count] = difference_QBP(dim, piv_candidate[r_count], pivot->p[dim]);
				#endif
			}
//			printf("make candidates of QBP pivot: REPLACE_TRIAL = %d\n", REPLACE_TRIAL); fflush(stdout);
			// 現在のピボットの中心点との違いが最小のものを選ぶ
			piv_diff_min = FTR_DIM;
			for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
				if(piv_diff[r_count] > 0 && piv_diff[r_count] < piv_diff_min) {
					piv_diff_min = piv_diff[r_count];
					piv_diff_min_n = r_count;
				}
			}
			#ifndef HYBRID_REPLACE_FLIP
				num_replace_trials++;
				// 現在のピボットを選んだものに置き換える．
				memcpy(pivot->p[dim], piv_candidate[piv_diff_min_n], sizeof(ftr_element_type) * FTR_DIM);
//				printf("replace pivot with a candidate of QBP pivot: piv_diff_min = %d\n", piv_diff_min); fflush(stdout);
			#else // HYBRIP_REPLACE_FLIP 
				// Replace を行って，移動距離の残りがあればflipする．
				if(piv_diff_min <= num_flips) { // 違いが移動半径以内のときのみ置き換えを試みる．あまり違いが大きなものとは置き換えない．
					num_replace_trials++;
					// 現在のピボットを選んだものに置き換える．
					memcpy(pivot->p[dim], piv_candidate[piv_diff_min_n], sizeof(ftr_element_type) * FTR_DIM);
					// used, num_used（j_start, num_j）は元のをそのまま用いる
					num_flips -= piv_diff_min;
				}
				#ifdef PARTITION_TYPE_SQBP
					while(num_flips > 0) { // 移動半径の残りだけ used を増減する
						if(random() % 2) {
							// used を増やす
							num_inc_trials++;
							if(pivot->num_used[dim] >= FTR_DIM) {
								num_flips--;
								continue;
							}
							int r = random() % (FTR_DIM - pivot->num_used[dim]);	// 未使用部分 used[dim][num_used[dim]], ... , used[dim][FTR_DIM - 1] から一つを乱択
							int t = pivot->used[dim][pivot->num_used[dim] + r];		// 選んだものとused[dim][num_used[dim]]をswap．
							pivot->used[dim][pivot->num_used[dim] + r] = pivot->used[dim][pivot->num_used[dim]];
							pivot->used[dim][pivot->num_used[dim]] = t;
							insert(pivot->used[dim], pivot->num_used[dim]);			// 使用部分をソートする場合は，使用部分にused[dim][num_used[dim]]をinsertする．
							pivot->num_used[dim]++;									// 移動距離は，1．
							num_flips--;
						} else {
							// used を減らす
							num_dec_trials++;
							if(pivot->num_used[dim] == 0) {
								num_flips--;
								continue;
							}
							int r = random() % pivot->num_used[dim];				// 使用部分 used[dim][0], ... , used[dim][num_used[dim] - 1]から一つを乱択
							int t = pivot->used[dim][pivot->num_used[dim] - 1];		// 選んだものとused[dim][num_used[dim] - 1]をswap
							pivot->used[dim][pivot->num_used[dim] - 1] = pivot->used[dim][r];
							pivot->used[dim][r] = t;
							pivot->num_used[dim]--;									// 移動距離は，1．
							num_flips--;
						}
					}
				#elif defined(PARTITION_TYPE_CSQBP) && !defined(FIXED_J_START)// CSQBP
					while(num_flips > 0) { // 移動半径の残りだけ j_start か num_j を増減する
					#ifdef FIXED_NUM_J
						printf("FIXED_NUM_J\n"); getchar();
						switch(random() % 2) {
						case 0: 
							// j_start を増やす
							pivot->j_start[dim] = (pivot->j_start[dim] + 1) % FTR_DIM;
							num_flips -= 2;
							break;
						case 1:
							// j_start を減らす
							pivot->j_start[dim] = (pivot->j_start[dim] - 1);
							if(pivot->j_start[dim] < 0) pivot->j_start[dim] += FTR_DIM;
							num_flips -= 2;
							break;
						}
					#else
						switch(random() % 4) {
						case 0: 
							// j_start を増やす
							pivot->j_start[dim] = (pivot->j_start[dim] + 1) % FTR_DIM;
							num_flips -= 2;
							break;
						case 1:
							// j_start を減らす
							pivot->j_start[dim] = (pivot->j_start[dim] - 1);
							if(pivot->j_start[dim] < 0) pivot->j_start[dim] += FTR_DIM;
							num_flips -= 2;
							break;
						case 2:
							// num_j を増やす
							num_inc_trials++;
							if(pivot->num_j[dim] < FTR_DIM) {
								pivot->num_j[dim]++;
							}
							num_flips--;
							break;
						case 3:
							// num_j を減らす
							num_dec_trials++;
							if(pivot->num_j[dim] >= 2) {
								pivot->num_j[dim]--;
							} else { // 使用次元が0個になる前に，別のものを乱択
								pivot->num_j[dim] = SELECT_DIM / 2;
								pivot->j_start[dim] = random() % FTR_DIM;
							}
							num_flips--;
							break;
						}
					#endif
					}
				#else 
				
//					#ifdef VAR_FLIP
//						num_flips = (int)(0.9 + sqrt((double)(NUM_TRIAL_AIR + NUM_TRIAL_LS - i) / (NUM_TRIAL_AIR + NUM_TRIAL_LS + 1)) * f_max);
//						if(num_flips <= 0) num_flips = 1;
//					#endif
					if(num_flips > 0) num_flip_trials++;
					while(num_flips > 0) {
						// used の次元をフリップ 
						int r = random() % FTR_DIM;
						pivot->p[dim][r] = pivot->p[dim][r] == FTR_MIN ? FTR_MAX : FTR_MIN;
						num_flips--;
					}
				
				#endif
			#endif // HYBRID_REPLACE_FLIP
		#else // REPLACE_WHOLE
			// 選んだピボットの中心座標のnum_flips個を乱択してフリップ（最大値FTR_MAX <=> と最小値FTR_MIN）
			#ifdef VAR_FLIP
				num_flips = (int)(0.9 + sqrt((double)(NUM_TRIAL_AIR + NUM_TRIAL_LS - i) / (NUM_TRIAL_AIR + NUM_TRIAL_LS + 1)) * f_max);
				if(num_flips <= 0) num_flips = 1;
			#endif
			while(num_flips > 0) {
				switch(random() % 3) {
				case 0:	// used を増やす
					num_inc_trials++;
					if(pivot->num_used[dim] < FTR_DIM) { // 未使用次元が残っているときのみ
					int r = random() % (FTR_DIM - pivot->num_used[dim]);	// 未使用部分 used[dim][num_used[dim]], ... , used[dim][FTR_DIM - 1] から一つを乱択
					int t = pivot->used[dim][pivot->num_used[dim] + r];		// 選んだものとused[dim][num_used[dim]]をswap．
					pivot->used[dim][pivot->num_used[dim] + r] = pivot->used[dim][pivot->num_used[dim]];
					pivot->used[dim][pivot->num_used[dim]] = t;
					insert(pivot->used[dim], pivot->num_used[dim]);			// 使用部分をソートする場合は，使用部分にused[dim][num_used[dim]]をinsertする．
					pivot->num_used[dim]++;									// 移動距離は，1．
					}
					break;
				case 1:	// used を減らす
					num_dec_trials++;
					if(pivot->num_used[dim] > 0) {  // 使用次元が残っているときのみ
						int r = random() % pivot->num_used[dim];				// 使用部分 used[dim][0], ... , used[dim][num_used[dim] - 1]から一つを乱択
						int t = pivot->used[dim][pivot->num_used[dim] - 1];		// 選んだものとused[dim][num_used[dim] - 1]をswap
						pivot->used[dim][pivot->num_used[dim] - 1] = pivot->used[dim][r];
						pivot->used[dim][r] = t;
						pivot->num_used[dim]--;									// 移動距離は，1．
					}
					break;
				default: // used の次元をフリップ 
					num_flip_trials++;
					if(pivot->num_used[dim] > 0) {
						int r = random() % pivot->num_used[dim];
						pivot->p[dim][r] = pivot->p[dim][r] == FTR_MIN ? FTR_MAX : FTR_MIN;
					}
				}
				num_flips--;
			}
		#endif // REPLACE_WHOLE & FLIP
		#ifdef UNBALANCED_PARTITION
		pivot->r[dim] = compute_unbalanced_rad(pivot, dim, work->sample_for_radius);  // 半径計算
		#else
		pivot->r[dim] = compute_rad(pivot, dim, work->sample_for_radius);  // 半径計算
		#endif
//		printf("rad of selected pivot = %d\n", pivot->r[dim]); fflush(stdout);

		// 近傍状態の評価を行う
		make_y_sketch(work, dim);
		remake_query_sketch_for_resample(dim, work->num_resampled_queries, work);
//		printf("make_y_sketch and remake_query_sketch OK\n"); fflush(stdout);
		accept = 0;
		sketch_type *temp_sketch;
		struct_bucket *temp_bucket;
		temp_sketch =work->sketch; work->sketch = work->y_sketch; work->y_sketch = temp_sketch; // 精度評価のために sketch と y_sketch を交換
		temp_bucket = work->bucket; work->bucket = work->y_bucket; work->y_bucket = temp_bucket; // 精度評価のために bucket と y_bucket を交換
//		printf("replace sketch with y_sketch OK\n"); fflush(stdout);
//		make_query_sketch_for_resample(max_num_queries, work, 0);
		eval = SCORE_BY_RANKING(work, 0);
//		printf("eval = %10.8lf\n", eval); fflush(stdout);
		if(eval > eval_best) {
//			printf("Accept: eval_best = %10.8lf, eval = %10.8lf\n", eval_best, eval); fflush(stdout);
			accept = 1;
			eval_best = eval;
		}
		if(!accept) { // 元に戻す．
//			printf("元に戻す\n"); fflush(stdout);
			memcpy(pivot->p[dim], piv_temp, sizeof(ftr_element_type) * FTR_DIM);
			pivot->r[dim] = rad_temp;
			#ifdef PARTITION_TYPE_SQBP
				pivot->num_used[dim] = num_used_temp;
				memcpy(pivot->used[dim], used_temp, sizeof(int) * FTR_DIM);
			#elif defined(PARTITION_TYPE_CSQBP)
				pivot->j_start[dim] = j_start_temp;
				pivot->num_j[dim] = num_j_temp;
			#endif
			temp_sketch = work->sketch; work->sketch = work->y_sketch; work->y_sketch = temp_sketch;
			temp_bucket = work->bucket; work->bucket = work->y_bucket; work->y_bucket = temp_bucket;
			remake_query_sketch_for_resample(dim, work->num_resampled_queries, work);
//			printf("元に戻す OK\n"); fflush(stdout);
		} else {
			num_accept++;
//			printf("Accepted（元に戻さず，そのまま），num_accept = %d\n", num_accept); fflush(stdout);
		}
		if(((NUM_TRIAL_AIR > 0) && (((i < NUM_TRIAL_AIR * 0.9) && (i % (NUM_TRIAL_AIR / 10) == 0)) || ((i >= NUM_TRIAL_AIR * 0.9) && (i % (NUM_TRIAL_AIR / 100) == 0))))
		   || ((i >= NUM_TRIAL_AIR) && ((i - NUM_TRIAL_AIR) % 100 == 0))) { // 途中経過の表示
			printf("\n(4) Eval = %12.8lf%%, #query = %5d, #data = %5d\n", eval_best, work->num_resampled_queries, work->num_resampled_data);
			#ifdef INTERMEDIATE
//				make_sketch(work, 0);
				make_query_sketch_for_resample(num_queries, work, 0);
				eval = SCORE_BY_RANKING(work, 1);
				#if defined(HYBRID_REPLACE_FLIP) || !defined(REPLACE_WHOLE)
				printf("i = %6d, init = %10.8lf, eval = %10.8lf%%, num_accept = %8d, num_rep = %d, num_flip = %d", i, eval_init, eval, num_accept, num_replace_trials, num_flip_trials);
				#else
				printf("i = %6d, init = %10.8lf, eval = %10.8lf%%, num_accept = %8d, num_rep = %d", i, eval_init, eval, num_accept, num_replace_trials);
				#endif
				printf(", cpu = %10.4lf, pri = %10.8lf, INTERMEDIATE\n", time_for_score_by_ranking, time_for_priority);
			#endif
		}
//		printf("end of AIR main loop\n"); fflush(stdout);
	} // AIRのmain loop
	
	printf("MARK, NUM_TRIAL_AIR, %d, PJT_DIM, %d, NUM_PART, %d, Num_accept, %6d\n", NUM_TRIAL_AIR, PJT_DIM, NUM_PART, num_accept);
	#ifdef QBP_FROM_DATASET_2
	printf("QBP_FROM_DATASET_2: ");
	#else
	printf("QBP_FROM_DATASET_1: ");
	#endif

	printf("dataset_1:\tInitial evaluation, %10.8lf, ", eval_init);
	printf("Final evaluation, %10.8lf\n", eval_best);

//	for(int i = 0; i < PJT_DIM; i++) {
//		memcpy(pivot->p[i], pv_start->p[i], sizeof(ftr_element_type) * FTR_DIM);
//		pivot->r[i] = pv_start->r[i];
//	}
//	pivot->type = pv_start->type;
//	printf("recover start pivot\n");
//	sketch_type *sk_tmp = work->sketch;
	work->sketch = work->sketch_backup;
	for(int i = 0; i < num_data; i++) {work->d_idx[i] = i;}
	make_data_sketch(work);
	printf("make_data_sketch OK\n");
//	work->sketch = sk_tmp;
/*
	for(int i = 0; i < num_queries; i++) {
//		printf("q = %d: query_sketch ftr = %p, sample_query ftr = %p\n", i, work->query_sketch[i]->query.ftr, work->sample_query->ftr[work->query_sketch[i]->query.query_num]);
		if(memcmp(work->query_sketch[i]->query.ftr, work->sample_query->ftr[work->query_sketch[i]->query.query_num], sizeof(ftr_element_type) * FTR_DIM)) {
			printf("query_sketch[%d] is corrupted, query_num = %d\n", i, work->query_sketch[i]->query.query_num);
		}
	}
	make_query_sketch_for_resample(num_queries, work, 0);
	printf("make_query_sketch OK\n");
*/
	struct_query_sketch **temp_qs = work->query_sketch;
	work->query_sketch = work->query_sketch_backup;
	make_query_sketch_for_resample(num_queries, work, 0);
	eval = SCORE_BY_RANKING(work, 1);
	printf("dataset_1:\tInitial evaluation, %10.8lf, ", eval_init);
	printf("Final_recv evaluation, %10.8lf\n", eval);
	work->query_sketch = temp_qs;
//	for(int i = 0; i < num_queries; i++) {
//		for(int j = 0; j < PJT_DIM; j++) {
//			printf("(A)qn = %d, bd[%d][%d] = %d, idx[%d][%d] = %d\n", i, j, work->query_sketch[i]->bd[j], i, j, work->query_sketch[i]->idx[j]);
//		}
//	}
	for(int i = 0; i < num_queries; i++) {
//		work->query_sketch[i] = malloc(sizeof(struct_query_sketch));
		work->query_sketch[i]->query.query_num = i;
		work->query_sketch[i]->query.ftr = work->sample_query->ftr[i];
		work->query_sketch[i]->computed = 0; // selected（再サンプリングで選択されたかどうか）を 0 に初期化しておく
	}
	make_query_sketch_for_resample(num_queries, work, 0);
	printf("make_query_sketch OK\n");
//	for(int i = 0; i < num_queries; i++) {
//		for(int j = 0; j < PJT_DIM; j++) {
//			printf("(B)bd[%d][%d] = %d, idx[%d][%d] = %d\n", i, j, work->query_sketch[i]->bd[j], i, j, work->query_sketch[i]->idx[j]);
//		}
//	}
	for(int i = 0; i < num_data; i++) {work->d_idx[i] = i;}
	make_data_sketch(work);
	eval = SCORE_BY_RANKING(work, 1);
	printf("dataset_1:\tInitial evaluation, %10.8lf, ", eval_init);
	printf("Final_recv evaluation, %10.8lf\n", eval);

}
#endif

#ifdef USING_CORRELATION
void optimize_pivot_by_correlation_AIR(struct_work_for_pivot_selection *work)
{
	// QBPまたはPQBPでスケッチを作成して，質問とサンプルデータの実距離とpriorityの相関係数を目的関数としてpivot群を求める
    pivot_type *pivot = work->pivot;
    struct_dataset *ds_sample_QBP = work->ds_sample_QBP;
    struct_dataset *ds_query = work->ds_query;
	int n0 = N0;
	int reuse = REUSE;
	int resampling_size = 10;
	double Tr;
	#ifndef REPLACE_WHOLE
	#ifndef NUM_FLIPS
	#define NUM_FLIPS 1
	#endif
	int num_flips = NUM_FLIPS;
	#else
	// int num_flips;
	#endif
	#ifdef VAR_FLIP
		#ifndef REPLACE_WHOLE
			int f_max = NUM_FLIPS; // フリップの最大数
		#endif
	#endif
//	int not_improved = 0, final_check = 0;
	#ifndef CONVERGENCE_CHECK
		#define CONVERGENCE_CHECK 0
	#endif
	int num_queries = ds_query->num_data;
	int max_num_queries = num_queries;
	int num_accept = 0;
	#ifdef USE_HALF
		max_num_queries /= USE_HALF;
	#endif
	#ifdef REPLACE_WHOLE
		#ifndef REPLACE_TRIAL
			#define REPLACE_TRIAL 1
		#endif
		int candidate[REPLACE_TRIAL];
		int j;
		static ftr_type piv_candidate[REPLACE_TRIAL] = {NULL};
		static ftr_type piv_temp = NULL;
		int r_count;
		int piv_diff[REPLACE_TRIAL], piv_diff_min, piv_diff_min_n = 0;
	#endif
//	int sample_size_rad = SAMPLE_SIZE_RADIUS;
//	if(ds_sample_QBP->num_data < sample_size_rad) sample_size_rad = ds_sample_QBP->num_data;
//	ftr_sample sample_for_radius = {sample_size_rad, (ftr_type *)malloc(sample_size_rad * sizeof(ftr_type))};
//	get_sample(ds_sample_QBP, &sample_for_radius);
	dist_type rad_temp;
	int dim, axi[FTR_DIM];
	int /* multi_K[1000], */ accept;
	double eval_init, eval, eval_best;
	#ifdef DUAL_SAMPLE_DS
//	double eval_init_2, eval_2;
	#endif

	make_sketch(work, 0);
	#ifndef EVAL_BY_SEQUENTIAL_FILTERING
	make_idx_bkt(work->sketch, work->ds_sample->num_data, &work->bucket->idx, &work->bucket->bkt);
	#endif
	for(int i = 0; i < PART_DIM(0); i++) {
		axi[i] = i;
	}
	make_query_sketch_for_resample(max_num_queries, work, 0);
	eval_best = eval_init = evaluation_by_correlation_of_distance_and_priority(max_num_queries, work);
	printf("(1-1) Correlation = %10.8lf%%, size = %5d, reuse = %d\n", eval_init, max_num_queries, reuse);

	for(int i = 0, reuse_c = 0; i < NUM_TRIAL_AIR + NUM_TRIAL_LS; i++, reuse_c = (reuse_c + 1) < reuse ? reuse_c + 1 : 0) {
		if(i == NUM_TRIAL_AIR) { // DO Local Search using whole queries
			resampling_size = max_num_queries;
			printf("Goto local search: trials = %d\n", NUM_TRIAL_LS);
			make_sketch(work, 0);
			make_query_sketch_for_resample(resampling_size, work, 0);
			eval_best = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
			printf("(2-1) Correlation = %10.8lf%%, size = %5d, reuse = %d\n", eval_best, resampling_size, reuse);
		}
		if(i < NUM_TRIAL_AIR && reuse_c == 0) {
			// AIR では，REUSE回毎に再サンプリングを行う．
			int Ti = i + REUSE;
			if(Ti > NUM_TRIAL_AIR) Ti = NUM_TRIAL_AIR - 1;
			Tr = 1 - (double)Ti / (NUM_TRIAL_AIR == 0 ? 1 : NUM_TRIAL_AIR); // Tr = remain; 1 - Tr = progress;
			if(T_POWER >= 1.0) {
				Tr = pow(Tr, T_POWER);
			} else {
				Tr = Tr * pow(T_POWER, 1 - Tr); // remain^aplha * beta^progress; alpha = 1, beta = T_POWER;
			}
			resampling_size = (double)max_num_queries / ((double)(max_num_queries - n0) / n0 * Tr * Tr + 1);
			resample_query(resampling_size, work);
			make_query_sketch_for_resample(resampling_size, work, 0);
			eval_best = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
			printf("(3) Correlation = %10.8lf%%, size = %5d, i = %d\r", eval_best, resampling_size, i);
		} else {
			// LSでは，再サンプリングは行わない．
		}
		// ピボット（dim = 0, ... , PJT_DIM)と次元 (axi = 0, ... , FTR_DIM) を乱択
		// pivot.piv0[dim][axi] の値を反転（フリップ）（0 <==> 255 (DeCAF)) or (-127 <==> 127 (Deep1B))
		// 半径を更新
		
		dim = random() % PJT_DIM; // ピボットの内の一つを乱択して取り換えてみる．
		#ifdef REPLACE_WHOLE
			struct_dataset *QBP_sample = work->ds_sample_QBP; // QBP（2値量子化）の元を乱択するためのデータセット
			// ピボットを一つ(dim次元のもの)を全部取り換える．REPLACE_TRIAL個の候補から現在のピボットとの違いが最小のものを選ぶ．
			if(piv_candidate[0] == NULL) {
				for(j = 0; j < REPLACE_TRIAL; j++) { 
					piv_candidate[j] = (ftr_type)malloc(sizeof(ftr_element_type) * FTR_DIM);
				}
			}
			for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
				candidate[r_count] = random() % QBP_sample->num_data;
			}
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
				make_pivot_center_for_QBP(dim, piv_candidate[r_count], QBP_sample->ftr_id[candidate[r_count]].ftr, work->med);
				piv_diff[r_count] = difference_QBP(dim, piv_candidate[r_count], pivot->p[dim]);
				// SQBPのときは，少なくともFTR_IGNとなっている次元数分は異なっているが，ここで無視する次元数以外での差が求められるので問題ない
			}
			piv_diff_min = FTR_DIM;
			for(r_count = 0; r_count < REPLACE_TRIAL; r_count++) {
				if(piv_diff[r_count] > 0 && piv_diff[r_count] < piv_diff_min) {
					piv_diff_min = piv_diff[r_count];
					piv_diff_min_n = r_count;
				}
			}
			if(piv_temp == NULL) {
				piv_temp = (ftr_type)malloc(sizeof(ftr_element_type) * FTR_DIM);
			}
			// 現在のピボットを退避して，選んだものに置き換える．
			memcpy(piv_temp, pivot->p[dim], sizeof(ftr_element_type) * FTR_DIM);
			rad_temp = pivot->r[dim];
			memcpy(pivot->p[dim], piv_candidate[piv_diff_min_n], sizeof(ftr_element_type) * FTR_DIM);
			#ifdef PARTITION_TYPE_SQBP
			for(j = 0; j < FTR_DIM; j++) {
				if(random() % FTR_DIM >= SELECT_DIM) pivot->p[dim][j]= FTR_IGN;
			}
			#endif
			#ifdef UNBALANCED_PARTITION
			pivot->r[dim] = compute_unbalanced_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#else
			pivot->r[dim] = compute_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#endif
		#else // REPLACE_WHOLE
			// 選んだピボットの中心座標のnum_flips個を乱択してフリップ（最大値FTR_MAX <=> と最小値FTR_MIN）
			#ifdef VAR_FLIP
				num_flips = (int)(0.9 + sqrt((double)(NUM_TRIAL_AIR + NUM_TRIAL_LS - i) / (NUM_TRIAL_AIR + NUM_TRIAL_LS)) * f_max);
				if(num_flips <= 0) num_flips = 1;
			#endif
			shuffle(axi, PART_DIM(0), num_flips);
			for(int j = 0; j < num_flips; j++) {
				int m = axi[j] + PART_START(dim);
				#ifndef PARTITION_TYPE_SQBP
				pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
				#else
				if(pivot->p[dim][m] == FTR_MIN) {
					pivot->p[dim][m] = SELECT_FROM(FTR_MAX, FTR_IGN);
				} else if(pivot->p[dim][m] == FTR_MAX) {
					pivot->p[dim][m] = SELECT_FROM(FTR_MIN, FTR_IGN);
				} else {
					pivot->p[dim][m] = SELECT_FROM(FTR_MAX, FTR_MIN);
				}
				#endif
			}
			rad_temp = pivot->r[dim];
			#ifdef UNBALANCED_PARTITION
			pivot->r[dim] = compute_unbalanced_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#else
			pivot->r[dim] = compute_rad(pivot, dim, work->sample_for_radius);  // 半径計算
			#endif
//			pivot->r[dim] = compute_rad(pivot->p[dim], dim, work->sample_for_radius);  // 半径計算 (BP と同じ計算方法の場合)
		#endif

		make_y_sketch(work, dim);
		remake_query_sketch_for_resample(dim, resampling_size, work);

		accept = 0;
		sketch_type *temp_sketch;
		struct_bucket *temp_bucket;
		temp_sketch =work->sketch; work->sketch = work->y_sketch; work->y_sketch = temp_sketch; // 精度評価のために sketch と y_sketch を交換
		temp_bucket = work->bucket; work->bucket = work->y_bucket; work->y_bucket = temp_bucket; // 精度評価のために bucket と y_bucket を交換

		eval = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
		if(eval > eval_best) {
			accept = 1;
			eval_best = eval;
		}
		if((((NUM_TRIAL_AIR <= 1000) || (i >= NUM_TRIAL_AIR * 0.9)) && (i % 100 == 0)) || ((i + 1) % 1000 == 0)) { // 途中経過の表示
			printf("\n(4) Correlation = %10.8lf%%, size = %5d, i = %d\r", eval_best, resampling_size, i);
			#ifdef INTERMEDIATE
				make_sketch(work, 0);
				make_query_sketch_for_resample(num_queries, work, 0);
				eval = evaluation_by_correlation_of_distance_and_priority(num_queries, work);
				printf("i = %6d, eval = %10.8lf%%, num_accept = %8d, INTERMEDIATE\n", i, eval, num_accept);
				if(i == 0) {eval_init = eval;}
			#endif
		}

		if(!accept) { // 元に戻す．
			#ifdef REPLACE_WHOLE
				memcpy(pivot->p[dim], piv_temp, sizeof(ftr_element_type) * FTR_DIM);
			#else
				for(int j = 0; j < num_flips; j++) {
					int m = axi[j] + PART_START(dim);
					pivot->p[dim][m] = (pivot->p[dim][m] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
				}
			#endif
			pivot->r[dim] = rad_temp;
			temp_sketch = work->sketch; work->sketch = work->y_sketch; work->y_sketch = temp_sketch; // 元に戻す．
			temp_bucket = work->bucket; work->bucket = work->y_bucket; work->y_bucket = temp_bucket; // 元に戻す．
			remake_query_sketch_for_resample(dim, resampling_size, work);
		} else {
			num_accept++;
		}
	}
	
	fflush(stdout);
	printf("MARK, NUM_TRIAL_AIR, %d, PJT_DIM, %d, NUM_PART, %d, Num_accept, %6d\n", NUM_TRIAL_AIR, PJT_DIM, NUM_PART, num_accept);
	#ifdef QBP_FROM_DATASET_2
	printf("QBP_FROM_DATASET_2: ");
	#else
	printf("QBP_FROM_DATASET_1: ");
	#endif
	printf("dataset_1:\tInitial evaluation, %10.8lf, ", eval_init);
	printf("Final evaluation, %10.8lf\n", eval_best);
	make_sketch(work, 0);
	make_query_sketch_for_resample(num_queries, work, 0);
	eval = evaluation_by_correlation_of_distance_and_priority(num_queries, work);
	printf("dataset_1:\tInitial evaluation, %10.8lf, ", eval_init);
	printf("Final evaluation, %10.8lf\n", eval);
	#ifdef DUAL_SAMPLE_DS
//	make_sketch(work, 1);
//	#ifndef EVAL_BY_SEQUENTIAL_FILTERING
//	make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
	#endif
}
#endif

#ifdef PRE_ROTATION
void find_rotation_by_AIR(struct_work_for_pivot_selection *work, int *rotation)
{
	// 【注意】Rotationは，座標分割法に対してのみ有効なので，SKETCH_PARTITION = 3 以外では使用しないこと
	//  expanded PQBP のみが対象なので，EVAL_BY_SEQUENTIAL_FILTERING を前提にする．
	pivot_type *pivot = work->pivot, *pivot_temp = new_pivot(PQBP);
	struct_dataset *ds_sample_QBP = work->ds_sample_QBP;
	struct_dataset *ds_query = work->ds_query;
	int n0 = N0;
	int reuse = REUSE;
	int resampling_size = 10;
	double Tr;
	int num_queries = ds_query->num_data;
	int max_num_queries = num_queries;
	int num_accept = 0;
//	int sample_size_rad = SAMPLE_SIZE_RADIUS;
//	if(ds_sample_QBP->num_data < sample_size_rad) sample_size_rad = ds_sample_QBP->num_data;
//	ftr_sample sample_for_radius = {sample_size_rad, (ftr_type *)malloc(sample_size_rad * sizeof(ftr_type))};
//	get_sample(ds_sample_QBP, &sample_for_radius);
	double eval_init, eval, eval_best, prec_init, prec, prec_best;
	#ifdef DUAL_SAMPLE_DS
	double eval_init_2, eval_2, prec_init_2, prec_2;
	#endif

	make_sketch(work, 0);
	int obj = TRUNCATE_AT, mode = EVAL_MODE;
	make_query_sketch_for_resample(max_num_queries, work, 0);
	eval_best = eval_init = EVAL_PRECISION(obj, max_num_queries, mode, &prec_init, work);
	#if PJT_DIM < 64
	printf("(1-1) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", (double)obj / 10, eval_init, prec_init, max_num_queries, reuse);
	#else
	printf("(1-1) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", obj, eval_init, prec_init, max_num_queries, reuse);
	#endif

	#ifdef DUAL_SAMPLE_DS
	make_sketch(work, 1);
	#ifndef EVAL_BY_SEQUENTIAL_FILTERING
	make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
	#endif
	make_query_sketch_for_resample(max_num_queries, work, 1);
	eval_init_2 = EVAL_PRECISION(obj, max_num_queries, mode + 2, &prec_init_2, work);
	#if PJT_DIM < 64
	printf("(1-2) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", (double)obj / 10, eval_init_2, prec_init_2, max_num_queries, reuse);
	#else
	printf("(1-2) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, reuse = %d\n", obj, eval_init_2, prec_init_2, max_num_queries, reuse);
	#endif
	#endif

	// rotation の初期化
	for(int i = 0; i < FTR_DIM; i++) {
		rotation[i] = i;
	}

	#ifndef NUM_TRIAL_ROTATION_AIR
	#define NUM_TRIAL_ROTATION_AIR NUM_TRIAL_AIR
	#endif
	int num_trial_AIR = NUM_TRIAL_ROTATION_AIR; // rotationを求めるときのAIRの試行回数
	for(int i = 0, reuse_c = 0; i < num_trial_AIR + NUM_TRIAL_LS + CONVERGENCE_CHECK; i++, reuse_c = (reuse_c + 1) < reuse ? reuse_c + 1 : 0) {
		if(i == num_trial_AIR) { // DO Local Search using whole queries
			resampling_size = max_num_queries;
			printf("Goto local search: trials = %d\n", NUM_TRIAL_LS);

			make_sketch(work, 0);
			#ifndef EVAL_BY_SEQUENTIAL_FILTERING
			make_idx_bkt(work->sketch, work->ds_sample->num_data, &work->bucket->idx, &work->bucket->bkt);
			#endif
			make_query_sketch_for_resample(resampling_size, work, 0);
			eval_best = EVAL_PRECISION(obj, resampling_size, mode, &prec_best, work);
			#if PJT_DIM < 64
			printf("(2-1) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", (double)obj / 10, eval_best, prec_best, resampling_size, i);
			#else
			printf("(2-1) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", obj, eval_best, prec_best, resampling_size, i);
			#endif

			#ifdef DUAL_SAMPLE_DS
			make_sketch(work, 1);
			#ifndef EVAL_BY_SEQUENTIAL_FILTERING
			make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
			#endif
			make_query_sketch_for_resample(resampling_size, work, 1);
			eval_2 = EVAL_PRECISION(obj, resampling_size, mode + 2, &prec_2, work);
			#if PJT_DIM < 64
			printf("(2-2) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", (double)obj / 10, eval_2, prec_2, resampling_size, i);
			#else
			printf("(2-2) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", obj, eval_2, prec_2, resampling_size, i);
			#endif
			#endif
		}
		if(i < num_trial_AIR && reuse_c == 0) { // AIR では，REUSE回毎に再サンプリングを行う．
			int Ti = i + REUSE;
			if(Ti > num_trial_AIR) Ti = num_trial_AIR - 1;
			Tr = 1 - (double)Ti / (num_trial_AIR == 0 ? 1 : num_trial_AIR); // Tr = remain; 1 - Tr = progress;
			if(T_POWER >= 1.0) {
				Tr = pow(Tr, T_POWER);
			} else {
				Tr = Tr * pow(T_POWER, 1 - Tr); // remain^aplha * beta^progress; alpha = 1, beta = T_POWER;
			}
			resampling_size = (double)max_num_queries / ((double)(max_num_queries - n0) / n0 * Tr * Tr + 1);
			resample_query(resampling_size, work);
			make_query_sketch_for_resample(resampling_size, work, 0);
			eval_best = EVAL_PRECISION(obj, resampling_size, mode, &prec_best, work);
			#if PJT_DIM < 64
			printf("(3) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\r", (double)obj / 10, eval_best, prec_best, resampling_size, i);
			#else
			printf("(3) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\r", obj, eval_best, prec_best, resampling_size, i);
			#endif
			fflush(stdout);
		} else {
			// LS（CONVERGENCE_CHECK）では，再サンプリングは行わない．
		}
// PQBP 関連マクロ
// PART_NUM(p) = 射影次元（p = 0, ... , PJT_DIM - 1）に対応する部分空間番号
// PART_START(p), PART_DIM(p), PART_END(p), PART_PJT_DIM(p) 射影次元（p = 0, ... , PJT_DIM - 1）に対応する部分空間の
// 開始次元番号, 次元数, 最終次元番号, 射影次元数
//
//p_dim   part_num        part_start      part_end        part_dim        part_pjt_dim
//0 - 3   0               0               10              11              4
//4 - 7   1               11              21              11              4
//8 - 10  2               22              32              11              3
//11 - 13 3               33              43              11              3
//14 - 16 4               44              53              10              3
//17 - 19 5               54              63              10              3

		// 変更前の評価は eval_best, prec_best に求められている．
//		printf("p_dim part_n part_s part_e part_d part_p\n");
//		for(int pdim = 0; pdim < PJT_DIM; pdim++) {
//			printf("%5d %6d %6d %6d %6d %13d\n", pdim, PART_NUM(pdim), PART_START(pdim), PART_END(pdim), PART_DIM(pdim), PART_PJT_DIM(pdim));
//		}
//		exit(0);

		int pjt_dim1 = random() % PJT_DIM;									// 射影次元番号pjt_dim1（スケッチの何ビット目かを表す番号，0, ... , PJT_DIM - 1）を乱択し，
		int part_num1 = PART_NUM(pjt_dim1);									// その部分空間番号をpart_num1とする．
		int pjt_dim2 = random() % PJT_DIM;									// それと異なる部分空間番号part_num2の射影次元番号pjt_dim2を乱択する．
		int part_num2 = PART_NUM(pjt_dim2);
		while(part_num2 == part_num1) {
			pjt_dim2 = random() % PJT_DIM;
			part_num2 = PART_NUM(pjt_dim2);
		}
		int dim1 = PART_START(pjt_dim1) + (random() % PART_DIM(pjt_dim1));	// それぞれの部分空間に属する特徴次元 dim1 と dim2 を乱択する
		int dim2 = PART_START(pjt_dim2) + (random() % PART_DIM(pjt_dim2));

		if(dim1 == dim2) {
			printf("pjt_dim1 = %d, part_num1 = %d, pjt_dim2 = %d, part_num2 = %d\n", pjt_dim1, part_num1, pjt_dim2, part_num2);
			printf("PART_NUM(%d) = %d\n", pjt_dim2, PART_NUM(pjt_dim2));
			printf("rotation: dim1 = %d (part_num1 = %d), dim2 = %d (part_num2 = %d)\n", dim1, part_num1, dim2, part_num2);
			printf("(RS) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\r", (double)obj / 10, eval_best, prec_best, resampling_size, i);
			exit(0);
		}
// データセットの各データのftr[dim1] と ftr[dim2] を入れ替える．
// 関連する（評価値に影響がある）他のデータ（半径計算のためのサンプルと質問）の特徴量も入れ替える．
// ただし，データセット2はここでは変更しないし，ピボットの中心点も変更しない．
// データセット2については，中間評価のタイミングで更新する．
// 影響を受けるピボットについては，
// (v.0) 後で，dim1またはdim2をフリップして良いものを選択する．TRY_FLIP_IN_ROTATION を #define しておく
// (v.1) 使用していないピボットの座標も2値量子化したものを入れておいて，中心点の座標を rotation し，半径を計算し直す
		// work->ds_sampleとsample_for_radiusの特徴データのdim1 次元と dim2 の次元と入れ替える．
		// 元に戻すときは，これと同じことをすればよい．
		for(int j = 0; j < work->ds_sample->num_data; j++) {
			ftr_element_type temp, *ftr = work->ds_sample->ftr_id[j].ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		#ifdef DUAL_SAMPLE_DS
		for(int j = 0; j < work->ds_sample_2->num_data; j++) {
			ftr_element_type temp, *ftr = work->ds_sample_2->ftr_id[j].ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		#endif
		for(int j = 0; j < work->sample_for_radius->num_samples; j++) {
			ftr_element_type temp, *ftr = work->sample_for_radius->ftr[j];
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		// query_sketchにftrがコピーされているので，これは変更しなくてもよいかも
		for(int j = 0; j < work->ds_query->num_data; j++) {
			ftr_element_type temp, *ftr = work->ds_query->ftr_id[j].ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		for(int j = 0; j < num_queries; j++) {
			ftr_element_type temp, *ftr = work->query_sketch[j]->query.ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
//		printf("modify query_sketch OK\n");

		// 影響を受ける（part_num1またはpart_num2の部分空間に属する）射影次元p_dimについて，
		for(int p_dim = 0; p_dim < PJT_DIM; p_dim++) {
			if((PART_NUM(p_dim) == part_num1) || (PART_NUM(p_dim) == part_num2)) { // dim1かdim2と同じ部分空間に属している
				//	printf("p_dim = %d, part_num = %d\n", p_dim, PART_NUM(p_dim));
				// ピボット（中心点と半径）を退避（pivot_tempにコピー）して，半径を再計算する．
				memcpy(pivot_temp->p[p_dim], pivot->p[p_dim], sizeof(ftr_element_type) * FTR_DIM); // ピボット（中心点と半径）を退避
				//	printf("memcpy pivot OK\n");
				//	for(int m = 0; m < FTR_DIM; m++) {
				//		if(pivot_temp->p[p_dim][m] != pivot->p[p_dim][m]) {
				//			printf("copy error\n"); exit(0);
				//		}
				//	}
				pivot_temp->r[p_dim] = pivot->r[p_dim]; // ピボットの半径を退避
				ftr_element_type temp = pivot->p[p_dim][dim1]; pivot->p[p_dim][dim1] = pivot->p[p_dim][dim2]; pivot->p[p_dim][dim2] = temp; // ピボットの座標を rotate
				#ifdef UNBALANCED_PARTITION
				pivot->r[p_dim] = compute_unbalanced_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
				#else
				pivot->r[p_dim] = compute_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
				#endif
				//	printf("compute rad OK: rad = %d\n", pivot->r[p_dim]);
				modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
				//	printf("modify sketch OK\n");
				remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
				modify_sketch(work, p_dim, 1); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
				//	printf("remake query sketch OK\n");
			}

		}
//		printf("evaluate pivots\n");
		double eval_current, prec_current;
		eval_current = EVAL_PRECISION(obj, resampling_size, mode, &prec_current, work);

		#ifdef TRY_FLIP_IN_ROTATION
		// 影響を受ける（part_num1またはpart_num2の部分空間に属する）射影次元p_dimについて，
		for(int p_dim = 0; p_dim < PJT_DIM; p_dim++) {
			int f_dim;
			if(PART_NUM(p_dim) == part_num1) { // dim1と同じ部分空間に属している
				f_dim = dim1;
			} else if(PART_NUM(p_dim) == part_num2) { // dim2と同じ部分空間に属している
				f_dim = dim2;
			} else {
				continue; // dim1やdim2と違う部分空間については何もしない．
			}
//			printf("Flip: p_dim = %d, f_dim = %d, %d => ", p_dim, f_dim, pivot->p[p_dim][f_dim]);
			pivot->p[p_dim][f_dim] = (pivot->p[p_dim][f_dim] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
//			printf("%d\n", pivot->p[p_dim][f_dim]); getchar();
			dist_type rad_temp = pivot->r[p_dim];
			#ifdef UNBALANCED_PARTITION
			pivot->r[p_dim] = compute_unbalanced_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
			#else
			pivot->r[p_dim] = compute_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
			#endif
			modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
			remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
			#ifdef DUAL_SAMPLE_DS
			modify_sketch(work, p_dim, 1); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
			#endif
			double eval_temp, prec_temp;
			eval_temp= EVAL_PRECISION(obj, resampling_size, mode, &prec_temp, work); //    eval_temp に評価値を求める．

			if(eval_temp > eval_current) {
//				printf("accepted: eval %10.8lf => %10.8lf\n", eval_current, eval_temp); getchar();
				eval_current = eval_temp; prec_current = prec_temp;
			} else {
				// 元に戻す
//				printf("Not accepted: flip: %d => ", pivot->p[p_dim][f_dim]);
				pivot->p[p_dim][f_dim] = (pivot->p[p_dim][f_dim] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
//				printf("%d\n", pivot->p[p_dim][f_dim]); getchar();
				pivot->r[p_dim] = rad_temp;
				modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
				remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
				#ifdef DUAL_SAMPLE_DS
				modify_sketch(work, p_dim, 1); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
				#endif
			}
		}
		#endif

		if(eval_current > eval_best) { // ローテーション前より評価が良くなっていれば
			int t = rotation[dim1]; //   rotation[dim1] と rotation[dim2] を入れ替える．
 			rotation[dim1] = rotation[dim2];
 			rotation[dim2] = t;
			num_accept++;
//			printf("\nrotation dim1 = %d and dim2 = %d is accepted\n", dim1, dim2); 
//			for(int x = 0; x < FTR_DIM; x++) {
//				printf((x + 1 == FTR_DIM) ? "%4d\n" : "%4d", rotation[x]);
//			}
//			getchar();
//			printf("eval_best = %10.8lf, prec_best = %10.8lf\n", eval_best, prec_best);
//			printf("eval_new  = %10.8lf, prec_new = %10.8lf\n", eval_current, prec_current);
			eval_best = eval_current; prec_best = prec_current;
//			eval_current= EVAL_PRECISION(obj, resampling_size, mode, &prec_current, work); //    eval_temp に評価値を求める．
//			printf("eval_temp  = %10.8lf, prec_temp = %10.8lf\n", eval_current, prec_current);
		} else { // else 良くなっていなければ，以下の手順で元に戻す
			// work->ds_sampleとsample_for_radiusの特徴データのdim1 次元と dim2 の次元と入れ替える．
			// 元に戻すときは，上と同じことをすればよい．
			for(int j = 0; j < work->ds_sample->num_data; j++) {
				ftr_element_type temp, *ftr = work->ds_sample->ftr_id[j].ftr;
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			#ifdef DUAL_SAMPLE_DS
			for(int j = 0; j < work->ds_sample_2->num_data; j++) {
				ftr_element_type temp, *ftr = work->ds_sample_2->ftr_id[j].ftr;
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			#endif
			for(int j = 0; j < work->sample_for_radius->num_samples; j++) {
				ftr_element_type temp, *ftr = work->sample_for_radius->ftr[j];
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			// query_sketchにftrがコピーされているので，これは変更しなくてもよいかも
			for(int j = 0; j < work->ds_query->num_data; j++) {
				ftr_element_type temp, *ftr = work->ds_query->ftr_id[j].ftr;
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			for(int j = 0; j < num_queries; j++) {
				ftr_element_type temp, *ftr = work->query_sketch[j]->query.ftr;
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}

			// 退避していた各ピボットを復元し，データセットのスケッチビットやquery_sketchの部分再計算する．
			// 影響を受ける（part_num1またはpart_num2の部分空間に属する）射影次元p_dimについて，
			for(int p_dim = 0; p_dim < PJT_DIM; p_dim++) {
				if((PART_NUM(p_dim) == part_num1) || (PART_NUM(p_dim) == part_num2)) { // dim1かdim2と同じ部分空間に属している
					memcpy(pivot->p[p_dim], pivot_temp->p[p_dim], sizeof(ftr_element_type) * FTR_DIM); // ピボット（中心点と半径）を復元
					pivot->r[p_dim] = pivot_temp->r[p_dim]; // ピボットの半径を復元
					modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
					#ifdef DUAL_SAMPLE_DS
					modify_sketch(work, p_dim, 1); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
					#endif
					remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
				}
			}
			//（念のためここで評価値を求めて表示してみる．並列処理をしているので，完全に元には戻っていないかもしれないがほぼ同じに戻っているはず）
//			eval_current = EVAL_PRECISION(obj, resampling_size, mode, &prec_current, work);
//			printf("\nrotation dim1 = %d and dim2 = %d is not accepted\n", dim1, dim2);
//			printf("eval_best = %10.8lf, prec_best = %10.8lf\n", eval_best, prec_best);
//			printf("eval_recv = %10.8lf, prec_recv = %10.8lf\n", eval_current, prec_current);
//			getchar();
		}
		if((((num_trial_AIR <= 1000) || (i >= num_trial_AIR * 0.9)) && (i % 100 == 0)) || ((i + 1) % 1000 == 0)) {
//		if(num_trial_AIR <= 1000) {
			#if PJT_DIM < 64
			printf("\n(4) Precision for K = %.1lf%% = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", (double)obj / 10, eval_best, prec_best, resampling_size, i);
			#else
			printf("\n(4) Precision for K = %d ppm = %10.8lf%%, prec = %10.8lf, size = %5d, i = %6d\n", obj, eval_best, prec_best, resampling_size, i);
			#endif
			#ifdef INTERMEDIATE
				make_sketch(work, 0);
				make_query_sketch_for_resample(num_queries, work, 0);
				eval = EVAL_PRECISION(obj, num_queries, mode, &prec, work);
				printf("i = %6d, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, INTERMEDIATE\n", i, eval, prec, num_accept);
				if(i == 0) {eval_init = eval; prec_init = prec; }
				#ifdef DUAL_SAMPLE_DS
				make_sketch(work, 1);
				#ifndef EVAL_BY_SEQUENTIAL_FILTERING
				make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
				#endif
				make_query_sketch_for_resample(num_queries, work, 1);
				eval_2 = EVAL_PRECISION(obj, num_queries, mode + 2, &prec_2, work);
				printf("i = %6d, eval = %10.8lf%%, prec = %10.8lf, num_accept = %8d, INTERMEDIATE (DUAL)\n", i, eval_2, prec_2, num_accept);
//				if(i == 0) {eval_init_2 = eval_2; prec_init_2 = prec_2; }
				#endif
			#endif
		}
	}
	
	fflush(stdout);
	printf("MARK, num_trial_AIR, %d, PJT_DIM, %d, NUM_PART, %d, Num_accept, %6d\n", num_trial_AIR, PJT_DIM, NUM_PART, num_accept);
	#ifdef QBP_FROM_DATASET_2
	printf("QBP_FROM_DATASET_2: ");
	#else
	printf("QBP_FROM_DATASET_1: ");
	#endif
	printf("dataset_1:\tInitial evaluation, %10.8lf, Initial precision, %10.8lf, ", eval_init, prec_init);
	printf("Final evaluation, %10.8lf, Final precision, %10.8lf\n", eval_best, prec_best);
	make_sketch(work, 0);
	#ifndef EVAL_BY_SEQUENTIAL_FILTERING
	make_idx_bkt(work->sketch, work->ds_sample->num_data, &work->bucket->idx, &work->bucket->bkt);
	#endif
	make_query_sketch_for_resample(num_queries, work, 0);
	eval = EVAL_PRECISION(obj, num_queries, mode, &prec, work);
	printf("dataset_1:\tInitial evaluation, %10.8lf, Initial precision, %10.8lf, ", eval_init, prec_init);
	printf("Final evaluation, %10.8lf, Final precision, %10.8lf\n", eval, prec);
	#ifdef DUAL_SAMPLE_DS
	make_sketch(work, 1);
	#ifndef EVAL_BY_SEQUENTIAL_FILTERING
	make_idx_bkt(work->sketch_2, work->ds_sample_2->num_data, &work->bucket_2->idx, &work->bucket_2->bkt);
	#endif
	make_query_sketch_for_resample(num_queries, work, 0);
	make_query_sketch_for_resample(num_queries, work, 1);
	eval_2 = EVAL_PRECISION(obj, num_queries, mode + 2, &prec_2, work);
	printf("dataset_2:\tInitial evaluation, %10.8lf, Initial precision, %10.8lf, ", eval_init_2, prec_init_2);
	printf("Final evaluation, %10.8lf, Final precision, %10.8lf\n", eval_2, prec_2);
	#endif
//	printf("time for make query = %6.2lf, count make query = %d, sum_make_query = %d\n", time_for_make_query, count_make_query, sum_make_query);
//	printf("time for remake query = %6.2lf, count remake query = %d, sum_remake_query = %d\n", time_for_remake_query, count_remake_query, sum_remake_query);
//	printf("\nFinal evaluation = %10.8lf\n", eval_best);
}

#ifdef USING_CORRELATION
void find_rotation_by_AIR_using_correlation(struct_work_for_pivot_selection *work, int *rotation)
{
	// 【注意】Rotationは，座標分割法に対してのみ有効なので，SKETCH_PARTITION = 3 以外では使用しないこと
	//  expanded PQBP のみが対象なので，EVAL_BY_SEQUENTIAL_FILTERING を前提にする．
	pivot_type *pivot = work->pivot, *pivot_temp = new_pivot(PQBP);
	struct_dataset *ds_sample_QBP = work->ds_sample_QBP;
	struct_dataset *ds_query = work->ds_query;
	int n0 = N0;
	int reuse = REUSE;
	int resampling_size = 10;
	double Tr;
	int num_queries = ds_query->num_data;
	int max_num_queries = num_queries;
	int num_accept = 0;
//	int sample_size_rad = SAMPLE_SIZE_RADIUS;
//	if(ds_sample_QBP->num_data < sample_size_rad) sample_size_rad = ds_sample_QBP->num_data;
//	ftr_sample sample_for_radius = {sample_size_rad, (ftr_type *)malloc(sample_size_rad * sizeof(ftr_type))};
//	get_sample(ds_sample_QBP, &sample_for_radius);
	double eval_init, eval, eval_best;
	#ifdef DUAL_SAMPLE_DS
//	double eval_init_2, eval_2;
	#endif

	make_sketch(work, 0);
//	int obj = TRUNCATE_AT, mode = EVAL_MODE;
	make_query_sketch_for_resample(max_num_queries, work, 0);
	eval_best = eval_init = evaluation_by_correlation_of_distance_and_priority(max_num_queries, work);
	printf("(1-1) Correlation = %10.8lf%%, size = %5d, reuse = %d\n", eval_init, max_num_queries, reuse);

	#ifdef DUAL_SAMPLE_DS
//	make_sketch(work, 1);
//	make_query_sketch_for_resample(max_num_queries, work, 1);
//	eval_init_2 = evaluation_by_correlation_of_distance_and_priority(max_num_queries, work);
//	printf("(1-2) Correlation = %10.8lf%%, size = %5d, reuse = %d\n", eval_init_2, max_num_queries, reuse);	#if PJT_DIM < 64
	#endif

	// rotation の初期化
	for(int i = 0; i < FTR_DIM; i++) {
		rotation[i] = i;
	}

	int num_trial_AIR = NUM_TRIAL_ROTATION_AIR;
	for(int i = 0, reuse_c = 0; i < num_trial_AIR + NUM_TRIAL_LS; i++, reuse_c = (reuse_c + 1) < reuse ? reuse_c + 1 : 0) {
		if(i == num_trial_AIR) { // DO Local Search using whole queries
			resampling_size = max_num_queries;
			printf("Goto local search: trials = %d\n", NUM_TRIAL_LS);

			make_sketch(work, 0);
			make_query_sketch_for_resample(resampling_size, work, 0);
			eval_best = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
			printf("(2-1) Correlation = %10.8lf%%, size = %5d, reuse = %d\n", eval_best, resampling_size, reuse);

			#ifdef DUAL_SAMPLE_DS
//			make_sketch(work, 1);
//			make_query_sketch_for_resample(resampling_size, work, 1);
//			eval_2 = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
//			printf("(2-2) Correlation = %10.8lf%%, size = %5d, reuse = %d\n", eval_2, resampling_size, reuse);
			#endif
		}
		if(i < num_trial_AIR && reuse_c == 0) { // AIR では，REUSE回毎に再サンプリングを行う．
			int Ti = i + REUSE;
			if(Ti > num_trial_AIR) Ti = num_trial_AIR - 1;
			Tr = 1 - (double)Ti / (num_trial_AIR == 0 ? 1 : num_trial_AIR); // Tr = remain; 1 - Tr = progress;
			if(T_POWER >= 1.0) {
				Tr = pow(Tr, T_POWER);
			} else {
				Tr = Tr * pow(T_POWER, 1 - Tr); // remain^aplha * beta^progress; alpha = 1, beta = T_POWER;
			}
			resampling_size = (double)max_num_queries / ((double)(max_num_queries - n0) / n0 * Tr * Tr + 1);
			resample_query(resampling_size, work);
			make_query_sketch_for_resample(resampling_size, work, 0);
			eval_best = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
			printf("(3) Correlation = %10.8lf%%, size = %5d, i = %d\r", eval_best, resampling_size, i);
		} else {
			// LS（CONVERGENCE_CHECK）では，再サンプリングは行わない．
		}

		int pjt_dim1 = random() % PJT_DIM;									// 射影次元番号pjt_dim1（スケッチの何ビット目かを表す番号，0, ... , PJT_DIM - 1）を乱択し，
		int part_num1 = PART_NUM(pjt_dim1);									// その部分空間番号をpart_num1とする．
		int pjt_dim2 = random() % PJT_DIM;									// それと異なる部分空間番号part_num2の射影次元番号pjt_dim2を乱択する．
		int part_num2 = PART_NUM(pjt_dim2);
		while(part_num2 == part_num1) {
			pjt_dim2 = random() % PJT_DIM;
			part_num2 = PART_NUM(pjt_dim2);
		}
		int dim1 = PART_START(pjt_dim1) + (random() % PART_DIM(pjt_dim1));	// それぞれの部分空間に属する特徴次元 dim1 と dim2 を乱択する
		int dim2 = PART_START(pjt_dim2) + (random() % PART_DIM(pjt_dim2));

		for(int j = 0; j < work->ds_sample->num_data; j++) {
			ftr_element_type temp, *ftr = work->ds_sample->ftr_id[j].ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		#ifdef DUAL_SAMPLE_DS
		for(int j = 0; j < work->ds_sample_2->num_data; j++) {
			ftr_element_type temp, *ftr = work->ds_sample_2->ftr_id[j].ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		#endif
		for(int j = 0; j < work->sample_for_radius->num_samples; j++) {
			ftr_element_type temp, *ftr = work->sample_for_radius->ftr[j];
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		for(int j = 0; j < work->ds_query->num_data; j++) {
			ftr_element_type temp, *ftr = work->ds_query->ftr_id[j].ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		for(int j = 0; j < num_queries; j++) {
			ftr_element_type temp, *ftr = work->query_sketch[j]->query.ftr;
			temp = ftr[dim1];
			ftr[dim1] = ftr[dim2];
			ftr[dim2] = temp;
		}
		for(int p_dim = 0; p_dim < PJT_DIM; p_dim++) {
			if((PART_NUM(p_dim) == part_num1) || (PART_NUM(p_dim) == part_num2)) { // dim1かdim2と同じ部分空間に属している
				memcpy(pivot_temp->p[p_dim], pivot->p[p_dim], sizeof(ftr_element_type) * FTR_DIM); // ピボット（中心点と半径）を退避
				pivot_temp->r[p_dim] = pivot->r[p_dim]; // ピボットの半径を退避
				ftr_element_type temp = pivot->p[p_dim][dim1]; pivot->p[p_dim][dim1] = pivot->p[p_dim][dim2]; pivot->p[p_dim][dim2] = temp; // ピボットの座標を rotate
				#ifdef UNBALANCED_PARTITION
				pivot->r[p_dim] = compute_unbalanced_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
				#else
				pivot->r[p_dim] = compute_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
				#endif
				modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
				remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
				modify_sketch(work, p_dim, 1); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
			}

		}
		double eval_current;
		eval_current = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
		#ifdef TRY_FLIP_IN_ROTATION
		for(int p_dim = 0; p_dim < PJT_DIM; p_dim++) {
			int f_dim;
			if(PART_NUM(p_dim) == part_num1) { // dim1と同じ部分空間に属している
				f_dim = dim1;
			} else if(PART_NUM(p_dim) == part_num2) { // dim2と同じ部分空間に属している
				f_dim = dim2;
			} else {
				continue; // dim1やdim2と違う部分空間については何もしない．
			}
			pivot->p[p_dim][f_dim] = (pivot->p[p_dim][f_dim] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
			dist_type rad_temp = pivot->r[p_dim];
			#ifdef UNBALANCED_PARTITION
			pivot->r[p_dim] = compute_unbalanced_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
			#else
			pivot->r[p_dim] = compute_rad(pivot, p_dim, work->sample_for_radius);  // 半径計算
			#endif
			modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
			remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
			#ifdef DUAL_SAMPLE_DS
//			modify_sketch(work, p_dim, 1); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
			#endif
			double eval_temp;
			eval_temp = evaluation_by_correlation_of_distance_and_priority(resampling_size, work);
			if(eval_temp > eval_current) {
				eval_current = eval_temp;
			} else { // 元に戻す
				pivot->p[p_dim][f_dim] = (pivot->p[p_dim][f_dim] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
				pivot->r[p_dim] = rad_temp;
				modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
				remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
				#ifdef DUAL_SAMPLE_DS
//				modify_sketch(work, p_dim, 1); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
				#endif
			}
		}
		#endif

		if(eval_current > eval_best) { // ローテーション前より評価が良くなっていれば
			int t = rotation[dim1]; //   rotation[dim1] と rotation[dim2] を入れ替える．
 			rotation[dim1] = rotation[dim2];
 			rotation[dim2] = t;
			num_accept++;
			eval_best = eval_current;
		} else { // else 良くなっていなければ，以下の手順で元に戻す
			for(int j = 0; j < work->ds_sample->num_data; j++) {
				ftr_element_type temp, *ftr = work->ds_sample->ftr_id[j].ftr;
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			#ifdef DUAL_SAMPLE_DS
//			for(int j = 0; j < work->ds_sample_2->num_data; j++) {
//				ftr_element_type temp, *ftr = work->ds_sample_2->ftr_id[j].ftr;
//				temp = ftr[dim1];
//				ftr[dim1] = ftr[dim2];
//				ftr[dim2] = temp;
//			}
			#endif
			for(int j = 0; j < sample_for_radius.num_samples; j++) {
				ftr_element_type temp, *ftr = sample_for_radius.ftr[j];
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			for(int j = 0; j < work->ds_query->num_data; j++) {
				ftr_element_type temp, *ftr = work->ds_query->ftr_id[j].ftr;
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			for(int j = 0; j < num_queries; j++) {
				ftr_element_type temp, *ftr = work->query_sketch[j]->query.ftr;
				temp = ftr[dim1];
				ftr[dim1] = ftr[dim2];
				ftr[dim2] = temp;
			}
			for(int p_dim = 0; p_dim < PJT_DIM; p_dim++) {
				if((PART_NUM(p_dim) == part_num1) || (PART_NUM(p_dim) == part_num2)) { // dim1かdim2と同じ部分空間に属している
					memcpy(pivot->p[p_dim], pivot_temp->p[p_dim], sizeof(ftr_element_type) * FTR_DIM); // ピボット（中心点と半径）を復元
					pivot->r[p_dim] = pivot_temp->r[p_dim]; // ピボットの半径を復元
					modify_sketch(work, p_dim, 0); // そのピボットでのデータセットのスケッチを部分（そのビットのみ）再計算する．
					#ifdef DUAL_SAMPLE_DS
					#endif
					remake_query_sketch_for_resample(p_dim, resampling_size, work); //    そのピボットでのquery_sketchを部分再計算する．
				}
			}
		}
		if((((num_trial_AIR <= 1000) || (i >= num_trial_AIR * 0.9)) && (i % 100 == 0)) || ((i + 1) % 1000 == 0)) {
			printf("\n(4) Correlation = %10.8lf%%, size = %5d, i = %d\r", eval_best, resampling_size, i);
			#ifdef INTERMEDIATE
				make_sketch(work, 0);
				make_query_sketch_for_resample(num_queries, work, 0);
				eval = evaluation_by_correlation_of_distance_and_priority(num_queries, work);
				printf("i = %6d, eval = %10.8lf%%, num_accept = %8d, INTERMEDIATE\n", i, eval, num_accept);
				if(i == 0) {eval_init = eval;}
				#ifdef DUAL_SAMPLE_DS
//				make_sketch(work, 1);
//				make_query_sketch_for_resample(num_queries, work, 1);
//				eval_2 = evaluation_by_correlation_of_distance_and_priority(num_queries, work);
//				printf("i = %6d, eval = %10.8lf%%, num_accept = %8d, INTERMEDIATE\n", i, eval, num_accept);
//				if(i == 0) {eval_init_2 = eval_2; prec_init_2 = prec_2; }
				#endif
			#endif
		}
	}
	
	fflush(stdout);
	printf("MARK, num_trial_AIR, %d, PJT_DIM, %d, NUM_PART, %d, Num_accept, %6d\n", num_trial_AIR, PJT_DIM, NUM_PART, num_accept);
	#ifdef QBP_FROM_DATASET_2
	printf("QBP_FROM_DATASET_2: ");
	#else
	printf("QBP_FROM_DATASET_1: ");
	#endif
	printf("dataset_1:\tInitial evaluation, %10.8lf, ", eval_init);
	printf("Final evaluation, %10.8lf\n", eval_best);
	make_sketch(work, 0);
	make_query_sketch_for_resample(num_queries, work, 0);
	eval = evaluation_by_correlation_of_distance_and_priority(num_queries, work);
	printf("dataset_1:\tInitial evaluation, %10.8lf, ", eval_init);
	printf("Final evaluation, %10.8lf\n", eval);
	#ifdef DUAL_SAMPLE_DS
//	make_sketch(work, 1);
//	make_query_sketch_for_resample(num_queries, work, 0);
//	make_query_sketch_for_resample(num_queries, work, 1);
//	eval_2 = EVAL_PRECISION(obj, num_queries, mode + 2, &prec_2, work);
//	printf("dataset_2:\tInitial evaluation, %10.8lf, Initial precision, %10.8lf, ", eval_init_2, prec_init_2);
//	printf("Final evaluation, %10.8lf, Final precision, %10.8lf\n", eval_2, prec_2);
	#endif
}
#endif
#endif

#endif//NUM_TRIAL_AIR

// サンプルデータセットと質問のftrファイルと正解のcsvファイルからpivot選択のための作業域を用意する
// partition_type は，当面 QBP であるので，2を与えること．
// ftrファイルは，sample_dataset_file と query_file から，それぞれ ds_sample と ds_query に読み込む．
// サンプルデータセットから中央値medを求める．
// query_sketch を作成しておく．
// answer_file（csv）から正解情報を correct_answer に読み込む．
// query_sketch の answer に正解情報（最近傍のデータ番号と距離（sequential filteringのときはscore），answer_sketch に正解のスケッチを設定する．
// answer, sketch, y_sketch, bucket, y_bucket のメモリ確保をする．
#if defined(DUAL_SAMPLE_DS)
struct_work_for_pivot_selection *new_work_for_pivot_selection(int partition_type, char *sample_dataset_file, char *sample_dataset_file_2, char *sample_dataset_QBP, char *query_file, char *answer_file, char *answer_file_2)
#elif defined(EVAL_BY_RANK_SCORE)
struct_work_for_pivot_selection *new_work_for_pivot_selection(int partition_type, char *sample_dataset_file, char *sample_dataset_QBP, char *query_file)
#else
struct_work_for_pivot_selection *new_work_for_pivot_selection(int partition_type, char *sample_dataset_file, char *sample_dataset_QBP, char *query_file, char *answer_file)
#endif
{
	struct_work_for_pivot_selection *work = (struct_work_for_pivot_selection *)malloc(sizeof(struct_work_for_pivot_selection));
	work->pivot = new_pivot(partition_type);
	work->ds_sample = read_dataset_n(1, &sample_dataset_file);
	#ifdef DUAL_SAMPLE_DS
	work->ds_sample_2 = read_dataset_n(1, &sample_dataset_file_2);
	#endif
	int num_data = work->ds_sample->num_data;
	fprintf(stderr, "read sample dataset OK, num_data = %d\n", num_data);

	#ifdef EVAL_BY_RANK_SCORE
	// データサンプルを準備して，データの再サンプルの領域を確保する．
	work->sample_data = malloc(sizeof(ftr_sample));
	num_data = work->sample_data->num_samples = NUM_SAMPLE_DATA;
	work->sample_data->ftr = NULL;
	#ifndef INCLUDE_KNN_FOR_EACH_QUERY // 各質問に対するKNNをデータサンプルに入れるときは，後で，get_kNN_sampleで選ぶ．
	get_sample(work->ds_sample, work->sample_data);
	fprintf(stderr, "select sample data OK, num_data = %d\n", num_data);
	#endif
	#endif

	if(strcmp(sample_dataset_file, sample_dataset_QBP) == 0) {
		work->ds_sample_QBP = work->ds_sample;
		fprintf(stderr, "sample dataset is used also for QBP, num_data = %d\n", work->ds_sample_QBP->num_data);
	} else {
		work->ds_sample_QBP = read_dataset_n(1, &sample_dataset_QBP);
		fprintf(stderr, "read sample dataset for QBP OK, num_data = %d\n", work->ds_sample_QBP->num_data);
	}

	work->med = get_median(work->ds_sample);

#ifdef QBP_ONLY
	// QBPのみの場合は質問例は使用しない
#else
	work->ds_query = read_dataset_n(1, &query_file);
	int num_queries = work->ds_query->num_data;
	fprintf(stderr, "read query OK, num_queries = %d\n", num_queries);

	#ifdef EVAL_BY_RANK_SCORE
		// 質問例を準備して，質問例のquery_sketchとその再サンプリングのための領域を確保する．
		work->sample_query = malloc(sizeof(ftr_sample));
		num_queries = work->sample_query->num_samples = NUM_SAMPLE_QUERIES;
		work->sample_query->ftr = NULL;
		fprintf(stderr, "NUM_SAMPLE_QUERIES = %d\n", NUM_SAMPLE_QUERIES);
		get_sample(work->ds_query, work->sample_query);
		fprintf(stderr, "select sample queries OK, num_queries = %d\n", num_queries);
		#ifdef INCLUDE_KNN_FOR_EACH_QUERY
		get_kNN_sample(work->sample_data, work->sample_query, work->ds_sample);
		#endif
	#endif

	#ifdef TERNARY_QUANTIZATION
	get_ave_stdev(work->ds_sample, &(work->ave), &(work->stdev));
	#endif

	#ifndef EVAL_BY_RANK_SCORE // rank_score のときは，sample_queryに対してquery_suetchを作る．correct_answerは使わない．
		work->query_sketch = malloc(sizeof(struct_query_sketch *) * num_queries);
		for(int i = 0; i < num_queries; i++) {
			work->query_sketch[i] = malloc(sizeof(struct_query_sketch));
			work->query_sketch[i]->query.query_num = i;
			work->query_sketch[i]->query.ftr = malloc(sizeof(ftr_element_type) * FTR_DIM);
			memcpy(work->query_sketch[i]->query.ftr, work->ds_query->ftr_id[i].ftr, sizeof(ftr_element_type) * FTR_DIM);
			work->query_sketch[i]->computed = 0; // selected（再サンプリングで選択されたかどうか）を 0 に初期化しておく
			#ifdef USING_CORRELATION
				work->query_sketch[i]->distance = malloc(sizeof(dist_type) * work->ds_sample->num_data);
				set_dist_L2_22(work->ds_query->ftr_id[i].ftr);
				#ifdef _OPENMP
				#pragma omp parallel for
				#endif
				for(int j = 0; j < work->ds_sample->num_data; j++) {
					work->query_sketch[i]->distance[j] = dist_L2_22(work->ds_sample->ftr_id[j].ftr);
				}
				work->query_sketch[i]->priority = malloc(sizeof(dist_type) * work->ds_sample->num_data);
			#endif
		}
		int err_cnt = 0;
		#ifndef NUM_NN
		fprintf(stderr, "read_correct_answer ");
			work->correct_answer = read_correct_answer(answer_file, num_queries);
		fprintf(stderr, " OK\n"); getchar();
			for(int i = 0; i < num_queries; i++) {
				work->query_sketch[i]->answer.data_num = work->correct_answer[i].data_num;
				work->query_sketch[i]->answer.dist = work->correct_answer[i].dist;
				dist_type dist = DISTANCE(work->query_sketch[i]->query.ftr, work->ds_sample->ftr_id[work->correct_answer[i].data_num].ftr, FTR_DIM);
				if(dist != work->correct_answer[i].dist) {
					fprintf(stderr, "incorrect answer data: query_num = %d, dist in answer data = %d, dist(query, answer) = %d\n", i, work->correct_answer[i].dist, dist);
					err_cnt++;
					if(err_cnt > 10) exit(0);
				}
			}
		#else
			work->correct_answer = read_correct_answer_NN(answer_file, num_queries);
			fprintf(stderr, "read correct answer (%s) OK\n", answer_file);
			for(int i = 0; i < num_queries; i++) {
				for(int k = 0; k < NUM_NN; k++) {
					work->query_sketch[i]->answer.data_num[k] = work->correct_answer[i].data_num[k];
					work->query_sketch[i]->answer.dist[k] = work->correct_answer[i].dist[k];
					dist_type dist = DISTANCE(work->query_sketch[i]->query.ftr, work->ds_sample->ftr_id[work->correct_answer[i].data_num[k]].ftr, FTR_DIM);
					if(dist != work->correct_answer[i].dist[k]) {
						fprintf(stderr, "incorrect answer data: query_num = %d, dist in answer data = %d, dist(query, answer) = %d\n", i, work->correct_answer[i].dist[k], dist);
//						#ifdef DISA
//						if(sizeof(auxi_type) == 8) {
						#ifndef MNIST
						fprintf(stderr, "data_num of correct answer = %d, id = %ld\n", work->correct_answer[i].data_num[k], (long)work->ds_sample->ftr_id[work->correct_answer[i].data_num[k]].data_id);
						#else
						fprintf(stderr, "data_num of correct answer = %d, id = %ld\n", work->correct_answer[i].data_num[k], (long)work->ds_sample->ftr_id[work->correct_answer[i].data_num[k]].data_id.data_num);
						#endif
//						#else
//						} else {
//							fprintf(stderr, "data_num of correct answer = %d, id = %d\n", work->correct_answer[i].data_num[k], work->ds_sample->ftr_id[work->correct_answer[i].data_num[k]].data_id);
//						#endif
//						}
						err_cnt++;
						if(err_cnt > 10) exit(0);
					}
				}
			}
		#endif
		if(err_cnt > 0) exit(0);
		fprintf(stderr, "no error in answer data\n");
	#endif
#endif

#ifdef NUM_TRIAL_QBP
	if(SAMPLE_SIZE_QBP == 0) {
		fprintf(stderr, "All sample ar used for QBP\n");
	}
	int sample_size_QBP = SAMPLE_SIZE_QBP;
	if(work->ds_sample_QBP->num_data < sample_size_QBP || sample_size_QBP == 0) sample_size_QBP = work->ds_sample_QBP->num_data;
	work->sample_for_QBP = malloc(sizeof(ftr_sample));
	work->sample_for_QBP->num_samples = sample_size_QBP;
	work->sample_for_QBP->ftr = malloc(sample_size_QBP * sizeof(ftr_type));
	get_sample(work->ds_sample_QBP, work->sample_for_QBP);
	#ifdef MAKE_PIVOT_FROM_OUTLIER
	get_outlier(work);
	#endif
#endif

#ifdef SAMPLE_SIZE_RADIUS
	int sample_size_rad = SAMPLE_SIZE_RADIUS;
	if(work->ds_sample_QBP->num_data < sample_size_rad) sample_size_rad = work->ds_sample_QBP->num_data;
	work->sample_for_radius = malloc(sizeof(ftr_sample));
	work->sample_for_radius->num_samples = sample_size_rad;
	work->sample_for_radius->ftr = malloc(sample_size_rad * sizeof(ftr_type));
	get_sample(work->ds_sample_QBP, work->sample_for_radius);
#endif

    #ifdef USING_CORRELATION
//	// 質問とサンプルデータ間の距離を求めておく
//	work->distance = malloc(sizeof(dist_type) * num_queries * num_data);
//	dist_type (*arr)[num_data] = work->distance;
//	for(int q = 0; q < num_queries; q++) {
//		set_dist_L2_22(work->ds_query->ftr_id[q].ftr);
//		#ifdef _OPENMP
//		#pragma omp parallel for
//		#endif
//		for(int i = 0; i < num_data; i++) {
//			arr[q][i] = dist_L2_22(ds_sample->ftr_id[i].ftr);
//		}
//	}
	#endif

#ifdef QBP_ONLY
#else
	#ifdef DUAL_SAMPLE_DS
		#ifndef NUM_NN
			work->correct_answer_2 = read_correct_answer(answer_file_2, num_queries);
			for(int i = 0; i < num_queries; i++) {
				work->query_sketch[i]->answer_2.data_num = work->correct_answer_2[i].data_num;
				work->query_sketch[i]->answer_2.dist = work->correct_answer_2[i].dist;
				dist_type dist = DISTANCE(work->query_sketch[i]->query.ftr, work->ds_sample_2->ftr_id[work->correct_answer_2[i].data_num].ftr, FTR_DIM);
				if(dist != work->correct_answer_2[i].dist) {
					fprintf(stderr, "incorrect answer_2 data: query_num = %d, dist in answer data = %d, dist(query, answer) = %d\n", i, work->correct_answer_2[i].dist, dist);
					err_cnt++;
					if(err_cnt > 10) exit(0);
				}
			}
		#else
			work->correct_answer_2 = read_correct_answer_NN(answer_file_2, num_queries);
			for(int i = 0; i < num_queries; i++) {
				for(int k = 0; k < NUM_NN; k++) {
					work->query_sketch[i]->answer_2.data_num[k] = work->correct_answer_2[i].data_num[k];
					work->query_sketch[i]->answer_2.dist[k] = work->correct_answer_2[i].dist[k];
					dist_type dist = DISTANCE(work->query_sketch[i]->query.ftr, work->ds_sample_2->ftr_id[work->correct_answer_2[i].data_num[k]].ftr, FTR_DIM);
					if(dist != work->correct_answer_2[i].dist[k]) {
						fprintf(stderr, "incorrect answer_2 data: query_num = %d, dist in answer data = %d, dist(query, answer) = %d\n", i, work->correct_answer_2[i].dist[k], dist);
						err_cnt++;
						if(err_cnt > 10) exit(0);
					}
				}
			}
		#endif
		if(err_cnt > 0) exit(0);
		fprintf(stderr, "no error in answer_2 data\n");
	#endif
	work->answer = malloc((num_queries * 2) * sizeof(answer_type)); // なぜ質問数の2倍？
	work->sketch = malloc(sizeof(sketch_type) * num_data);
	work->y_sketch = malloc(sizeof(sketch_type) * num_data);
	work->bucket = malloc(sizeof(struct_bucket));
	work->bucket->num_data = num_data;
	work->bucket->ftr_data = NULL;
	work->bucket->sk = NULL;
	work->bucket->idx = NULL;
	#ifdef NARROW_SKETCH
	work->bucket->bkt = NULL;
	#endif
	work->bucket->num_nonempty_buckets = 0;
	work->bucket->sk_num = NULL;

	work->y_bucket = malloc(sizeof(struct_bucket));
	work->y_bucket->num_data = num_data;
	work->y_bucket->ftr_data = NULL;
	work->y_bucket->sk = NULL;
	work->y_bucket->idx = NULL;
	#ifdef NARROW_SKETCH
	work->y_bucket->bkt = NULL;
	#endif
	work->y_bucket->num_nonempty_buckets = 0;
	work->y_bucket->sk_num = NULL;

	#ifdef DUAL_SAMPLE_DS
	work->sketch_2 = malloc(sizeof(sketch_type) * work->ds_sample_2->num_data);
	work->bucket_2 = malloc(sizeof(struct_bucket));
	work->bucket_2->num_data = work->ds_sample_2->num_data;
	work->bucket_2->ftr_data = NULL;
	work->bucket_2->sk = NULL;
	work->bucket_2->idx = NULL;
	#ifdef NARROW_SKETCH
	work->bucket_2->bkt = NULL;
	#endif
	work->bucket_2->num_nonempty_buckets = 0;
	work->bucket_2->sk_num = NULL;
	#endif

	#ifdef EVAL_BY_RANK_SCORE

		select_pivot_QBP(work, 1);
		fprintf(stderr, "select_pivot_QBP OK\n");

		// 質問例のquery_sketch
		work->query_sketch = malloc(sizeof(struct_query_sketch *) * num_queries);
		for(int i = 0; i < num_queries; i++) {
			work->query_sketch[i] = malloc(sizeof(struct_query_sketch));
			work->query_sketch[i]->query.query_num = i;
			// work->query_sketch[i]->query.ftr = work->sample_query->ftr[i];
			work->query_sketch[i]->query.ftr = malloc(sizeof(ftr_element_type) * FTR_DIM);
			memcpy(work->query_sketch[i]->query.ftr, work->sample_query->ftr[i], sizeof(ftr_element_type) * FTR_DIM);
			work->query_sketch[i]->computed = 0; // selected（再サンプリングで選択されたかどうか）を 0 に初期化しておく
		}
		make_query_sketch_for_resample(num_queries, work, 0);

		// query_sketch をバックアップに移して，query_sketchを作り直す．
		work->query_sketch_backup = work->query_sketch;
		work->query_sketch = malloc(sizeof(struct_query_sketch *) * num_queries);
		for(int i = 0; i < num_queries; i++) {
			work->query_sketch[i] = malloc(sizeof(struct_query_sketch));
			work->query_sketch[i]->query.query_num = i;
			// work->query_sketch[i]->query.ftr = work->sample_query->ftr[i];
			work->query_sketch[i]->query.ftr = malloc(sizeof(ftr_element_type) * FTR_DIM);
			memcpy(work->query_sketch[i]->query.ftr, work->sample_query->ftr[i], sizeof(ftr_element_type) * FTR_DIM);
			work->query_sketch[i]->computed = 0; // selected（再サンプリングで選択されたかどうか）を 0 に初期化しておく
		}
		make_query_sketch_for_resample(num_queries, work, 0);

		// sketchのバックアップ領域を割り当てる
		work->sketch_backup = malloc(sizeof(sketch_type) * num_data);

		// 再サンプリングのためにshuffle用のインデックスを用意する．
		work->d_idx = malloc(sizeof(unsigned int) * num_data);
		for(int i = 0; i < num_data; i++) work->d_idx[i] = i;
		fprintf(stderr, "malloc d_idx OK. num_data = %d\n", num_data);

		// 実距離の初期化（メモリ割り当てと実距離計算）
		work->real_distance = malloc(sizeof(dist_type *) * num_queries);
		fprintf(stderr, "malloc real_distance OK.\n");
		for(int q = 0; q < num_queries; q++) {
			work->real_distance[q] = malloc(sizeof(dist_type) * num_data);
			for(int i = 0; i < num_data; i++) {
				work->real_distance[q][i] = DISTANCE(work->sample_query->ftr[q], work->sample_data->ftr[i], FTR_DIM);
	//			printf("real_distance[%d][%d] = %d\n", q, i, work->real_distance[q][i]);
			}
		}
		fprintf(stderr, "compute real_distance between queries and data OK.\n");
	//	getchar();

		// 射影距離（priority）のための領域確保と射影距離の計算
		work->projected_distance = malloc(sizeof(dist_type *) * num_queries);
		for(int q = 0; q < num_queries; q++) {
			work->projected_distance[q] = malloc(sizeof(dist_type) * num_data);
			for(int i = 0; i < num_data; i++) {
				work->projected_distance[q][i] = priority(work->sketch[i], work->query_sketch[q]);
			}
		}
		fprintf(stderr, "malloc projected_distance between queries and data OK.\n");

	#endif // EVAL_BY_RANK_SCORE
#endif

	return work;
}

// workのds_sampleのデータのスケッチをすべて求める
// for all i do sketch[i] = sketch(pivot, ftr[i]);
// mode:	0 → ds_sample の スケッチ（sketch）を求める
// 			1 → ds_sample_2 の スケッチ（sketch_2）を求める
void make_sketch(struct_work_for_pivot_selection *work, int mode)
{
    pivot_type *pivot = work->pivot;
	struct_dataset *ds_sample;
	sketch_type *sketch;
	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);
    #ifdef DUAL_SAMPLE_DS
		if(mode == 0) {
			ds_sample = work->ds_sample;
			sketch = work->sketch;
		} else {
			ds_sample = work->ds_sample_2;
			sketch = work->sketch_2;
		}
	#else
		ds_sample = work->ds_sample;
		sketch = work->sketch;
	#endif
	int num_data = ds_sample->num_data;

	for(int i = 0; i < num_data; i++) {
		#ifndef EXPANDED_SKETCH
			sketch[i] = 0;
		#else
			for(int j = 0; j < SKETCH_SIZE; j++) {
				sketch[i][j] = 0;
			}
		#endif
	}

	#if defined(PARTITION_TYPE_PQBP)
		for(int j = 0; j < PJT_DIM; j++) {
			set_part_dist_L2_22(pivot->p[j], PART_START(j), PART_DIM(j));
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < num_data; i++) {
				#if defined(NARROW_SKETCH)
				write_bit(j, part_dist_pivot_L2_22(ds_sample->ftr_id[i].ftr, PART_START(j), PART_DIM(j)) <= pivot->r[j], &sketch[i]);
				#elif defined(WIDE_SKETCH)
				write_bit_long(j, part_dist_pivot_L2_22(ds_sample->ftr_id[i].ftr, PART_START(j), PART_DIM(j)) <= pivot->r[j], &sketch[i]);
				#else
				write_bit_expanded(j, part_dist_pivot_L2_22(ds_sample->ftr_id[i].ftr, PART_START(j), PART_DIM(j)) <= pivot->r[j], sketch[i]);
				#endif
			}
		}
	#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
		for(int j = 0; j < PJT_DIM; j++) {
			set_sub_dist_L2_22(pivot, j);
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < num_data; i++) {
				#if defined(NARROW_SKETCH)
				write_bit(j, sub_dist_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[j], &sketch[i]);
				#elif defined(WIDE_SKETCH)
				write_bit_long(j, sub_dist_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[j], &sketch[i]);
				#else
				write_bit_expanded(j, sub_dist_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[j], sketch[i]);
				#endif
			}
		}
	#else
		for(int j = 0; j < PJT_DIM; j++) {
			set_dist_L2_22(pivot->p[j]);
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < num_data; i++) {
				#if defined(NARROW_SKETCH)
				write_bit(j, dist_pivot_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[j], &sketch[i]);
				#elif defined(WIDE_SKETCH)
				write_bit_long(j, dist_pivot_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[j], &sketch[i]);
				#else
				write_bit_expanded(j, dist_pivot_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[j], sketch[i]);
				#endif
			}
		}
	#endif
	clock_gettime(CLOCK_METHOD, &tp2);
	time_for_make_sketch += e_time(&tp1, &tp2);
	count_make_sketch++;
	sum_make_sketch += num_data;
}

#ifdef EVAL_BY_RANK_SCORE
// workのsample_dataのデータのスケッチを求める．
// for all i do sketch[i] = sketch(pivot, sample_data->ftr[i])
void make_data_sketch(struct_work_for_pivot_selection *work)
{
    pivot_type *pivot = work->pivot;
	sketch_type *sketch = work->sketch;
	ftr_sample *sample_data = work->sample_data;
	int num_data = sample_data->num_samples;

	for(int i = 0; i < num_data; i++) {
		#ifndef EXPANDED_SKETCH
			sketch[i] = 0;
		#else
			for(int j = 0; j < SKETCH_SIZE; j++) {
				sketch[i][j] = 0;
			}
		#endif
	}

	#if defined(PARTITION_TYPE_PQBP)
		for(int j = 0; j < PJT_DIM; j++) {
			set_part_dist_L2_22(pivot->p[j], PART_START(j), PART_DIM(j));
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < num_data; i++) {
				#if defined(NARROW_SKETCH)
				write_bit(j, part_dist_L2_22(sample_data->ftr[i], PART_START(j), PART_DIM(j)) <= pivot->r[j], &sketch[i]);
				#elif defined(WIDE_SKETCH)
				write_bit_long(j, part_dist_L2_22(sample_data->ftr[i], PART_START(j), PART_DIM(j)) <= pivot->r[j], &sketch[i]);
				#else
				write_bit_expanded(j, part_dist_L2_22(sample_data->ftr[i], PART_START(j), PART_DIM(j)) <= pivot->r[j], sketch[i]);
				#endif
			}
		}
	#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
		for(int j = 0; j < PJT_DIM; j++) {
			set_sub_dist_L2_22(pivot, j);
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < num_data; i++) {
				#if defined(NARROW_SKETCH)
				write_bit(j, sub_dist_L2_22(sample_data->ftr[i]) <= pivot->r[j], &sketch[i]);
				#elif defined(WIDE_SKETCH)
				write_bit_long(j, sub_dist_L2_22(sample_data->ftr[i]) <= pivot->r[j], &sketch[i]);
				#else
				write_bit_expanded(j, sub_dist_L2_22(sample_data->ftr[i]) <= pivot->r[j], sketch[i]);
				#endif
			}
		}
	#else // QBP
		for(int j = 0; j < PJT_DIM; j++) {
			set_dist_L2_22(pivot->p[j]);
//			#ifdef _OPENMP
//			#pragma omp parallel for
//			#endif
			for(int i = 0; i < num_data; i++) {
				#if defined(NARROW_SKETCH)
				write_bit(j, dist_L2_22(sample_data->ftr[i]) <= pivot->r[j], &sketch[i]);
				#elif defined(WIDE_SKETCH)
				write_bit_long(j, dist_L2_22(sample_data->ftr[i]) <= pivot->r[j], &sketch[i]);
				#else
				write_bit_expanded(j, dist_L2_22(sample_data->ftr[i]) <= pivot->r[j], sketch[i]);
				#endif
			}
		}
	#endif
}
#endif

// すべての i = 0, ... , num_data に対して，sketch[i] を y_sketch[i] にコピーして，dim で指定したビットだけ y_sketch[i] を書き直す．
void make_y_sketch(struct_work_for_pivot_selection *work, int dim)
{
    pivot_type *pivot = work->pivot;
    sketch_type *sketch = work->sketch;
    sketch_type *y_sketch = work->y_sketch;
	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);
	#ifndef EVAL_BY_RANK_SCORE
    struct_dataset *ds_sample = work->ds_sample;
	int num_data = work->ds_sample->num_data;
	#define DATA_FTR(i) ds_sample->ftr_id[i].ftr
	#else
	int num_data = work->sample_data->num_samples;
	#define DATA_FTR(i) work->sample_data->ftr[i]
	#endif

	#if defined(PARTITION_TYPE_PQBP)
		set_part_dist_L2_22(pivot->p[dim], PART_START(dim), PART_DIM(dim));
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < num_data; i++) {
			#if defined(NARROW_SKETCH)
			y_sketch[i] = sketch[i];
			write_bit(dim, part_dist_pivot_L2_22(DATA_FTR(i), PART_START(dim), PART_DIM(dim)) <= pivot->r[dim], &y_sketch[i]);
			#elif defined(WIDE_SKETCH)
			y_sketch[i] = sketch[i];
			write_bit_long(dim, part_dist_pivot_L2_22(DATA_FTR(i), PART_START(dim), PART_DIM(dim)) <= pivot->r[dim], &y_sketch[i]);
			#else
			for(int j = 0; j < SKETCH_SIZE; j++) {
				y_sketch[i][j] = sketch[i][j];
			}
			write_bit_expanded(dim, part_dist_pivot_L2_22(DATA_FTR(i), PART_START(dim), PART_DIM(dim)) <= pivot->r[dim], y_sketch[i]);
			#endif
		}
	#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
		set_sub_dist_L2_22(pivot, dim);
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < num_data; i++) {
			#if defined(NARROW_SKETCH)
			y_sketch[i] = sketch[i];
			write_bit(dim, sub_dist_L2_22(DATA_FTR(i)) <= pivot->r[dim], &y_sketch[i]);
			#elif defined(WIDE_SKETCH)
			y_sketch[i] = sketch[i];
			write_bit_long(dim, sub_dist_L2_22(DATA_FTR(i)) <= pivot->r[dim], &y_sketch[i]);
			#else
			for(int j = 0; j < SKETCH_SIZE; j++) {
				y_sketch[i][j] = sketch[i][j];
			}
			write_bit_expanded(dim, sub_dist_L2_22(DATA_FTR(i)) <= pivot->r[dim], y_sketch[i]);
			#endif
		}
	#else // QBP
		set_dist_L2_22(pivot->p[dim]);
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < num_data; i++) {
			#if defined(NARROW_SKETCH)
			y_sketch[i] = sketch[i];
			write_bit(dim, dist_pivot_L2_22(DATA_FTR(i)) <= pivot->r[dim], &y_sketch[i]);
			#elif defined(WIDE_SKETCH)
			y_sketch[i] = sketch[i];
			write_bit_long(dim, dist_pivot_L2_22(DATA_FTR(i)) <= pivot->r[dim], &y_sketch[i]);
			#else
			for(int j = 0; j < SKETCH_SIZE; j++) {
				y_sketch[i][j] = sketch[i][j];
			}
			write_bit_expanded(dim, dist_pivot_L2_22(DATA_FTR(i)) <= pivot->r[dim], y_sketch[i]);
			#endif
		}
	#endif
	clock_gettime(CLOCK_METHOD, &tp2);
	time_for_make_y_sketch += e_time(&tp1, &tp2);
	count_make_y_sketch++;
	sum_make_y_sketch += num_data;
}

// すべての i = 0, ... , num_data に対して，dim で指定したビットだけ sketch[i] を書き直す．
void modify_sketch(struct_work_for_pivot_selection *work, int dim, int mode)
{
    pivot_type *pivot = work->pivot;
	struct_dataset *ds_sample;
	sketch_type *sketch;
    #ifdef DUAL_SAMPLE_DS
	if(mode == 0) {
		ds_sample = work->ds_sample;
		sketch = work->sketch;
	} else {
		ds_sample = work->ds_sample_2;
		sketch = work->sketch_2;
	}
	#else
	ds_sample = work->ds_sample;
	sketch = work->sketch;
	#endif
	int num_data = work->ds_sample->num_data;

	#if defined(PARTITION_TYPE_PQBP)
		set_part_dist_L2_22(pivot->p[dim], PART_START(dim), PART_DIM(dim));
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < num_data; i++) {
			#if defined(NARROW_SKETCH)
			write_bit(dim, part_dist_pivot_L2_22(ds_sample->ftr_id[i].ftr, PART_START(dim), PART_DIM(dim)) <= pivot->r[dim], &sketch[i]);
			#elif defined(WIDE_SKETCH)
			write_bit_long(dim, part_dist_pivot_L2_22(ds_sample->ftr_id[i].ftr, PART_START(dim), PART_DIM(dim)) <= pivot->r[dim], &sketch[i]);
			#else
			write_bit_expanded(dim, part_dist_pivot_L2_22(ds_sample->ftr_id[i].ftr, PART_START(dim), PART_DIM(dim)) <= pivot->r[dim], sketch[i]);
			#endif
		}
	#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
		set_sub_dist_L2_22(pivot, dim);
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < num_data; i++) {
			#if defined(NARROW_SKETCH)
			write_bit(dim, sub_dist_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[dim], &sketch[i]);
			#elif defined(WIDE_SKETCH)
			write_bit_long(dim, sub_dist_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[dim], &sketch[i]);
			#else
			write_bit_expanded(dim, sub_dist_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[dim], sketch[i]);
			#endif
		}
	#else
		set_dist_L2_22(pivot->p[dim]);
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < num_data; i++) {
			#if defined(NARROW_SKETCH)
			write_bit(dim, dist_pivot_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[dim], &sketch[i]);
			#elif defined(WIDE_SKETCH)
			write_bit_long(dim, dist_pivot_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[dim], &sketch[i]);
			#else
			write_bit_expanded(dim, dist_pivot_L2_22(ds_sample->ftr_id[i].ftr) <= pivot->r[dim], sketch[i]);
			#endif
		}
	#endif
}

// work内の質問スケッチの配列query_sketchの先頭resampling_size個の設定をする．
// sketch: 質問のスケッチ, bd: 分割境界との最小距離, idx: bdの順位表, tbl: scoreの表計算のための表
// 正解（質問の最近傍）のスケッチ（answer_sketch）を求める．
// EVAL_BY_SEQUENTIAL＿FILTERING（FULL SCAN）のときは，さらに，正解のpriority（D~）を求めて，answer.distに格納する．
// mode:	0 → ds_sample に対する質問のスケッチ（query_sketch）を求める．
// 			1 → ds_sample_2 に対する正解のスケッチ（answer_sketch_2）とpriority（answer_2.dist）のみ求める．
//			（注）mode = 1 のときには，直前に mode = 0 でquery_sketchを設定しておくこと．
void make_query_sketch_for_resample(int resampling_size, struct_work_for_pivot_selection *work, int mode)
{
    pivot_type *pivot = work->pivot;
    struct_query_sketch **query_sketch = work->query_sketch;
	#ifndef EVAL_BY_RANK_SCORE
		#ifdef DUAL_SAMPLE_DS
		struct_dataset *ds_sample = (mode == 0) ? work->ds_sample : work->ds_sample_2;
		#else
		struct_dataset *ds_sample = work->ds_sample;
		#endif
		int num_queries = work->ds_query->num_data;
	#else
		int num_queries = work->sample_query->num_samples;
	#endif

	if(mode == 0) {
		struct timespec tp1, tp2;
		clock_gettime(CLOCK_METHOD, &tp1);

//		#ifdef _OPENMP
//		#pragma omp parallel for
//		#endif
		for(int i = 0; i < resampling_size; i++) {
			// if(query_sketch[i]->computed) continue;	// 前回の再サンプルで選択されているもののquery_sketchは計算不要
			for(int p = 0; p < TABLE_SIZE; p++) {
				for(int n = 0; n < 256; n++) {
					query_sketch[i]->tbl[p][n] = 0;
				}
			}
			#ifndef EXPANDED_SKETCH
				#ifndef EVAL_BY_RANK_SCORE
					#ifndef NUM_NN
						query_sketch[i]->answer_sketch = 0;	// 正解（質問の最近傍）のスケッチ
					#else
						for(int k = 0; k < NUM_NN; k++) {
							query_sketch[i]->answer_sketch[k] = 0;
						}
					#endif
				#endif
				query_sketch[i]->sketch = 0;			// 質問のスケッチ
			#else
				for(int j = 0; j < SKETCH_SIZE; j++) {
					#ifndef EVAL_BY_RANK_SCORE
						#ifndef NUM_NN
							query_sketch[i]->answer_sketch[j] = 0;
						#else
							for(int k = 0; k < NUM_NN; k++) {
								query_sketch[i]->answer_sketch[k][j] = 0;
							}
						#endif
					#endif
					query_sketch[i]->sketch[j] = 0;
				}
			#endif
		}

		for(int j = 0; j < PJT_DIM; j++) {
			#if defined(PARTITION_TYPE_PQBP)
			set_part_dist_L2_22(pivot->p[j], PART_START(j), PART_DIM(j));
			#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
			set_sub_dist_L2_22(pivot, j);
			#else
			set_dist_L2_22(pivot->p[j]);
			#endif
//			#ifdef _OPENMP
//			#pragma omp parallel for
//			#endif
			for(int i = 0; i < resampling_size; i++) {
				// if(query_sketch[i]->computed) continue;	// 前回の再サンプルで計算済みのquery_sketchは計算不要
				// 質問のスケッチの第 j ビットを求める
				#if defined(PARTITION_TYPE_PQBP)
				dist_type dist = part_dist_pivot_L2_22(query_sketch[i]->query.ftr, PART_START(j), PART_DIM(j));
				#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
				dist_type dist = sub_dist_L2_22(query_sketch[i]->query.ftr);
				#else
				dist_type dist = dist_pivot_L2_22(query_sketch[i]->query.ftr);
				#endif
				#if defined(NARROW_SKETCH)
				write_bit(j, dist <= pivot->r[j], &(query_sketch[i]->sketch));
				#elif defined(WIDE_SKETCH)
				write_bit_long(j, dist <= pivot->r[j], &(query_sketch[i]->sketch));
				#else
				write_bit_expanded(j, dist <= pivot->r[j], query_sketch[i]->sketch);
				#endif

				// 質問のスケッチの第 j ビットに対応する質問点から分割境界までの最短距離（＝質問とピボットの中心との距離とピボットの半径の差の絶対値）
				#ifndef SQRT_FTR
					#if defined(SCORE_INF)
					query_sketch[i]->bd[j] = fabs(sqrt(dist) - sqrt(pivot->r[j]));
					#elif defined(SCORE_P)
					query_sketch[i]->bd[j] = pow(fabs(sqrt(dist) - sqrt(pivot->r[j])), SCORE_P / 10.0);
					#elif defined(SCORE_Q)
					query_sketch[i]->bd[j] = fabs((int)dist - (int)pivot->r[j]);
					#else
					query_sketch[i]->bd[j] = fabs(sqrt(dist) - sqrt(pivot->r[j])) * fabs(sqrt(dist) - sqrt(pivot->r[j]));
					#endif
				#else
					#if defined(SCORE_INF)
					query_sketch[i]->bd[j] = fabs(dist - pivot->r[j]);
					#elif defined(SCORE_P)
					query_sketch[i]->bd[j] = pow(fabs((int)dist - (int)pivot->r[j]), SCORE_P / 10.0);
					#elif defined(SCORE_Q)
					query_sketch[i]->bd[j] = fabs((int)dist - (int)pivot->r[j]);
					#else
					query_sketch[i]->bd[j] = fabs((int)dist - (int)pivot->r[j]) * fabs((int)dist - (int)pivot->r[j]);
					#endif
				#endif
				// bd をソートする（挿入法でidxを用いた相対ソート）
				int l;
				for(l = j - 1; l >= 0 && query_sketch[i]->bd[query_sketch[i]->idx[l]] > query_sketch[i]->bd[j]; l--) {
					query_sketch[i]->idx[l + 1] = query_sketch[i]->idx[l];
				}
				query_sketch[i]->idx[l + 1] = j;

				// priority（score）を求めるための表関数の設定
				int tn = j / 8, bp = j % 8; // 表関数の変更（bdの追加）をすべき表番号が tn，そのビット位置が bp
				for(int n = 0; n < 256; n++) {
					if(n & (1 << bp)) {
						#ifndef SCORE_INF // score_1 and score_2
						query_sketch[i]->tbl[tn][n] += query_sketch[i]->bd[j];
						#else // score_inf
						query_sketch[i]->tbl[tn][n] = (query_sketch[i]->tbl[tn][n] < query_sketch[i]->bd[j] ? query_sketch[i]->bd[j] : query_sketch[i]->tbl[tn][n]);
						#endif
					}
				}
				#ifndef EVAL_BY_RANK_SCORE // EVAL_BY_RANK_SCORE では正解情報は用いない．
					// 正解（質問の最近傍）のスケッチの第 j ビットを求める
					#ifndef NUM_NN
						#if defined(PARTITION_TYPE_PQBP)
							dist_type ans_dist = part_dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer.data_num].ftr, PART_START(j), PART_DIM(j));
						#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
							dist_type ans_dist = sub_dist_L2_22(ds_sample->ftr_id[query_sketch[i]->answer.data_num].ftr);
						#else
							dist_type ans_dist = dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer.data_num].ftr);
						#endif
						#if defined(NARROW_SKETCH)
							write_bit(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch));
						#elif defined(WIDE_SKETCH)
							write_bit_long(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch));
						#else
							write_bit_expanded(j, ans_dist <= pivot->r[j], query_sketch[i]->answer_sketch);
						#endif
					#else
						for(int k = 0; k < NUM_NN; k++) {
							#if defined(PARTITION_TYPE_PQBP)
								dist_type ans_dist = part_dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer.data_num[k]].ftr, PART_START(j), PART_DIM(j));
							#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
								dist_type ans_dist = sub_dist_L2_22(ds_sample->ftr_id[query_sketch[i]->answer.data_num[k]].ftr);
							#else
								dist_type ans_dist = dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer.data_num[k]].ftr);
							#endif
							#if defined(NARROW_SKETCH)
								write_bit(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch[k]));
							#elif defined(WIDE_SKETCH)
								write_bit_long(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch[k]));
							#else
								write_bit_expanded(j, ans_dist <= pivot->r[j], query_sketch[i]->answer_sketch[k]);
							#endif
						}
					#endif
				#endif
			}
		}
		#if defined(EVAL_BY_SEQUENTIAL_FILTERING) && !defined(EVAL_BY_RANK_SCORE)
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < resampling_size; i++) {
			// if(query_sketch[i]->computed) continue;	// 前回の再サンプルで選択されているもののquery_sketchは計算不要
			query_sketch[i]->computed = 1;
			#ifndef NUM_NN
				query_sketch[i]->answer.dist = priority(query_sketch[i]->answer_sketch, query_sketch[i]);
			#else
				query_sketch[i]->max_dist = 0;
				for(int k = 0; k < NUM_NN; k++) {
					query_sketch[i]->answer.dist[k] = priority(query_sketch[i]->answer_sketch[k], query_sketch[i]);
					if(query_sketch[i]->answer.dist[k] > query_sketch[i]->max_dist) query_sketch[i]->max_dist = query_sketch[i]->answer.dist[k];
					query_sketch[i]->p_idx[k] = k;
				}
//				quick_sort(query_sketch[i]->p_idx, query_sketch[i]->answer.dist, 0, NUM_NN - 1);
			#endif
		}
		#ifdef NUM_NN
		for(int i = 0; i < resampling_size; i++) {
			quick_sort(query_sketch[i]->p_idx, query_sketch[i]->answer.dist, 0, NUM_NN - 1);
		}
		#endif
		#endif
		
		for(int i = resampling_size; i < num_queries; i++) {
			query_sketch[i]->computed = 0;
		}

		clock_gettime(CLOCK_METHOD, &tp2);
		time_for_make_query += e_time(&tp1, &tp2);
		count_make_query++;
		sum_make_query += resampling_size;
	} else { // mode == 1  -> dataset_2 に対する正解情報のみ求める（DUAL_SAMPLE_DSがセットされているときのみ）
		#if defined(DUAL_SAMPLE_DS) && !defined(EVAL_BY_RANK_SCORE)
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < resampling_size; i++) {
			#ifndef EXPANDED_SKETCH
				#ifndef NUM_NN
					query_sketch[i]->answer_sketch_2 = 0;	// 正解（質問に対するdataset_2の最近傍）のスケッチ
				#else
					for(int k = 0; k < NUM_NN; k++) {
						query_sketch[i]->answer_sketch_2[k] = 0;
					}
				#endif
			#else
				for(int j = 0; j < SKETCH_SIZE; j++) {
					#ifndef NUM_NN
						query_sketch[i]->answer_sketch_2[j] = 0;
					#else
						for(int k = 0; k < NUM_NN; k++) {
							query_sketch[i]->answer_sketch_2[k][j] = 0;
						}
					#endif
				}
			#endif
		}

		for(int j = 0; j < PJT_DIM; j++) {
			#if defined(PARTITION_TYPE_PQBP)
				set_part_dist_L2_22(pivot->p[j], PART_START(j), PART_DIM(j));
			#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
				set_sub_dist_L2_22(pivot, j);
			#else
				set_dist_L2_22(pivot->p[j]);
			#endif
			#ifdef _OPENMP
			#pragma omp parallel for
			#endif
			for(int i = 0; i < resampling_size; i++) {
				// 正解（質問に対するdataset_2の最近傍）のスケッチの第 j ビットを求める
				#ifndef NUM_NN
					#if defined(PARTITION_TYPE_PQBP)
						dist_type ans_dist = part_dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer_2.data_num].ftr, PART_START(j), PART_DIM(j));
					#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
						dist_type ans_dist = sub_dist_L2_22(ds_sample->ftr_id[query_sketch[i]->answer_2.data_num].ftr);
					#else
						dist_type ans_dist = dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer_2.data_num].ftr);
					#endif
					#if defined(NARROW_SKETCH)
						write_bit(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch_2));
					#elif defined(WIDE_SKETCH)
						write_bit_long(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch_2));
					#else
						write_bit_expanded(j, ans_dist <= pivot->r[j], query_sketch[i]->answer_sketch_2);
					#endif
				#else
					for(int k = 0; k < NUM_NN; k++) {
						#if defined(PARTITION_TYPE_PQBP)
							dist_type ans_dist = part_dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer_2.data_num[k]].ftr, PART_START(j), PART_DIM(j));
						#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
							dist_type ans_dist = sub_dist_L2_22(ds_sample->ftr_id[query_sketch[i]->answer_2.data_num[k]].ftr);
						#else
							dist_type ans_dist = dist_pivot_L2_22(ds_sample->ftr_id[query_sketch[i]->answer_2.data_num[k]].ftr);
						#endif
						#if defined(NARROW_SKETCH)
							write_bit(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch_2[k]));
						#elif defined(WIDE_SKETCH)
							write_bit_long(j, ans_dist <= pivot->r[j], &(query_sketch[i]->answer_sketch_2[k]));
						#else
							write_bit_expanded(j, ans_dist <= pivot->r[j], query_sketch[i]->answer_sketch_2[k]);
						#endif
					}
				#endif
			}
		}
		#ifdef EVAL_BY_SEQUENTIAL_FILTERING
		#ifdef _OPENMP
		#pragma omp parallel for
		#endif
		for(int i = 0; i < resampling_size; i++) {
			#ifndef NUM_NN
				query_sketch[i]->answer_2.dist = priority(query_sketch[i]->answer_sketch_2, query_sketch[i]);
			#else
				for(int k = 0; k < NUM_NN; k++) {
					query_sketch[i]->answer_2.dist[k] = priority(query_sketch[i]->answer_sketch_2[k], query_sketch[i]);
				}
			#endif
		}
		#endif
		#endif
	}
}

// dimで指定した次元に対応するスケッチを変更し，対応する距離下限も変更して，その順位も変更する
void remake_query_sketch_for_resample(int dim, int resampling_size, struct_work_for_pivot_selection *work)
{
    pivot_type *pivot = work->pivot;
    struct_query_sketch **query_sketch = work->query_sketch;
	#ifndef EVAL_BY_RANK_SCORE
		struct_dataset *ds_sample = work->ds_sample;
		#ifndef NUM_NN
		answer_type *correct_answer = work->correct_answer;
		#else
		answer_type_NN *correct_answer = work->correct_answer;
		#endif
	#endif

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

	#if defined(PARTITION_TYPE_PQBP)
	set_part_dist_L2_22(pivot->p[dim], PART_START(dim), PART_DIM(dim));
	#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
	set_sub_dist_L2_22(pivot, dim);
	#else
	set_dist_L2_22(pivot->p[dim]);
	#endif
	#ifdef _OPENMP
	#pragma omp parallel for
	#endif
	for(int i = 0; i < resampling_size; i++) {
		dist_type dist;
		#if defined(PARTITION_TYPE_PQBP)
		dist = part_dist_pivot_L2_22(query_sketch[i]->query.ftr, PART_START(dim), PART_DIM(dim));
		#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
		dist = sub_dist_L2_22(query_sketch[i]->query.ftr);
		#else
		dist = dist_pivot_L2_22(query_sketch[i]->query.ftr);
		#endif
		#if defined(NARROW_SKETCH)
		write_bit(dim, dist <= pivot->r[dim], &(query_sketch[i]->sketch));
		#elif defined(WIDE_SKETCH)
		write_bit_long(dim, dist <= pivot->r[dim], &(query_sketch[i]->sketch));
		#else
		write_bit_expanded(dim, dist <= pivot->r[dim], query_sketch[i]->sketch);
		#endif
		dist_type bd_old = query_sketch[i]->bd[dim];

		#ifndef SQRT_FTR
			#if defined(SCORE_INF)
			dist_type bd_new = fabs(sqrt(dist) - sqrt(pivot->r[dim]));
			#elif defined(SCORE_P)
			dist_type bd_new = pow(fabs(sqrt(dist) - sqrt(pivot->r[dim])), SCORE_P / 10.0);
			#elif defined(SCORE_Q)
			dist_type bd_new = fabs(dist - pivot->r[dim]);
			#else
			dist_type bd_new = fabs(sqrt(dist) - sqrt(pivot->r[dim])) * fabs(sqrt(dist) - sqrt(pivot->r[dim]));
			#endif
		#else
			#if defined(SCORE_INF)
			dist_type bd_new = fabs((int)dist - (int)pivot->r[dim]);
			#elif defined(SCORE_P)
			dist_type bd_new = pow(fabs((int)dist - (int)pivot->r[dim]), SCORE_P / 10.0);
			#elif defined(SCORE_Q)
			dist_type bd_new = fabs((int)dist - (int)pivot->r[dim]);
			#else
			dist_type bd_new = fabs((int)dist - (int)pivot->r[dim]) * fabs((int)dist - (int)pivot->r[dim]);
			#endif
		#endif

		int tn = dim / 8, bp = dim % 8; // 表関数の変更すべき表番号が tn，そのビット位置が bp
		for(int n = 0; n < 256; n++) {
			if(n & (1 << bp)) {
				#ifndef SCORE_INF // score_1, score_2, score_p
				query_sketch[i]->tbl[tn][n] += (bd_new - bd_old);
				#else // score_inf
				if(query_sketch[i]->tbl[tn][n] <= bd_new) { // bd_new が最大値になる
					query_sketch[i]->tbl[tn][n] = bd_new;
				} else if(query_sketch[i]->tbl[tn][n] > bd_old) {
					// nothing to do (ほかに大きな bd があるので，変更不要)
				} else { // bd_new < query_sketch[i]->tbl[tn][n] == bd_old
					dist_type bd_max = 0;
					for(int tbp = 0; tbp < 8; tbp++) { // bp 以外のところに対応する bd の最大値を求める
						if((n & (1 << tbp)) && (bp != tbp)) {
							if(bd_max < query_sketch[i]->bd[tn * 8 + tbp]) {
								bd_max = query_sketch[i]->bd[tn * 8 + tbp];
							}
						}
					}
					query_sketch[i]->tbl[tn][n] = (bd_new > bd_max ? bd_new : bd_max);
				}
				#endif
			}
		}
		query_sketch[i]->bd[dim] = bd_new;

		#ifndef EVAL_BY_RANK_SCORE
			#ifndef NUM_NN
				#if defined(PARTITION_TYPE_PQBP)
				dist = part_dist_pivot_L2_22(ds_sample->ftr_id[correct_answer[query_sketch[i]->query.query_num].data_num].ftr, PART_START(dim), PART_DIM(dim));
				#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
				dist = sub_dist_L2_22(ds_sample->ftr_id[correct_answer[query_sketch[i]->query.query_num].data_num].ftr);
				#else
				dist = dist_pivot_L2_22(ds_sample->ftr_id[correct_answer[query_sketch[i]->query.query_num].data_num].ftr);
				#endif
				#if defined(NARROW_SKETCH)
				write_bit(dim, dist <= pivot->r[dim], &(query_sketch[i]->answer_sketch));
				#elif defined(WIDE_SKETCH)
				write_bit_long(dim, dist <= pivot->r[dim], &(query_sketch[i]->answer_sketch));
				#else
				write_bit_expanded(dim, dist <= pivot->r[dim], query_sketch[i]->answer_sketch);
				#endif
				query_sketch[i]->answer.dist = priority(query_sketch[i]->answer_sketch, query_sketch[i]);
			#else
				query_sketch[i]->max_dist = 0;
				for(int k = 0; k < NUM_NN; k++) {
					#if defined(PARTITION_TYPE_PQBP)
					dist = part_dist_pivot_L2_22(ds_sample->ftr_id[correct_answer[query_sketch[i]->query.query_num].data_num[k]].ftr, PART_START(dim), PART_DIM(dim));
					#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
					dist = sub_dist_L2_22(ds_sample->ftr_id[correct_answer[query_sketch[i]->query.query_num].data_num[k]].ftr);
					#else
					dist = dist_pivot_L2_22(ds_sample->ftr_id[correct_answer[query_sketch[i]->query.query_num].data_num[k]].ftr);
					#endif
					#if defined(NARROW_SKETCH)
					write_bit(dim, dist <= pivot->r[dim], &(query_sketch[i]->answer_sketch[k]));
					#elif defined(WIDE_SKETCH)
					write_bit_long(dim, dist <= pivot->r[dim], &(query_sketch[i]->answer_sketch[k]));
					#else
					write_bit_expanded(dim, dist <= pivot->r[dim], query_sketch[i]->answer_sketch[k]);
					#endif
					query_sketch[i]->answer.dist[k] = priority(query_sketch[i]->answer_sketch[k], query_sketch[i]);
					if(query_sketch[i]->answer.dist[k] > query_sketch[i]->max_dist) query_sketch[i]->max_dist = query_sketch[i]->answer.dist[k];
					query_sketch[i]->p_idx[k] = k;
				}
//				quick_sort(query_sketch[i]->p_idx, query_sketch[i]->answer.dist, 0, NUM_NN - 1);
			#endif
		#endif

		for(int l = 0; l < PJT_DIM; l++) {
			if(query_sketch[i]->idx[l] == dim) {
				if(l == 0 || query_sketch[i]->bd[query_sketch[i]->idx[l - 1]] < query_sketch[i]->bd[dim]) { // 右に挿入
					for( ; l < PJT_DIM - 1 && query_sketch[i]->bd[query_sketch[i]->idx[l + 1]] < query_sketch[i]->bd[dim]; l++) {
						query_sketch[i]->idx[l] = query_sketch[i]->idx[l + 1];
					}
					query_sketch[i]->idx[l] = dim;
				} else { // 左に挿入
					for( ; l > 0 && query_sketch[i]->bd[query_sketch[i]->idx[l - 1]] > query_sketch[i]->bd[dim]; l--) {
						query_sketch[i]->idx[l] = query_sketch[i]->idx[l - 1];
					}
					query_sketch[i]->idx[l] = dim;
				}
				break;
			}
		}
	}
	#ifdef NUM_NN
	for(int i = 0; i < resampling_size; i++) {
		quick_sort(query_sketch[i]->p_idx, query_sketch[i]->answer.dist, 0, NUM_NN - 1);
	}
	#endif
	clock_gettime(CLOCK_METHOD, &tp2);
	time_for_remake_query += e_time(&tp1, &tp2);
	count_remake_query++;
	sum_remake_query += resampling_size;

}

// work内のqueryからresample_size個を乱択する．
// 選んだものは質問スケッチの配列（query_sketch）の先頭にある．
void resample_query(int resample_size, struct_work_for_pivot_selection *work)
{
	#ifdef EVAL_BY_RANK_SCORE
	int num_queries = work->sample_query->num_samples;
	#else
	int num_queries = work->ds_query->num_data;
	#endif
    struct_query_sketch **query_sketch = work->query_sketch;

	for(int i = 0; i < resample_size; i++){
		int x = random() % (num_queries - i) + i;
		struct_query_sketch *temp = query_sketch[i];
		query_sketch[i] = query_sketch[x];
		query_sketch[x] = temp;
	}
}

#ifdef EVAL_BY_RANK_SCORE
// データを再サンプリングするためにインデックスをシャッフルする．
void resample_data(struct_work_for_pivot_selection *work)
{
    shuffle(work->d_idx, work->sample_data->num_samples, work->num_resampled_data);
}
#endif

#ifdef NARROW_SKETCH
double precision_resample_cursor_2_n(int obj, int resampling_size, int mode, double *prec, struct_work_for_pivot_selection *work)
{
	// mode: 評価の仕方の指定：0 → 候補数割合を K(%) = obj / 10 としたときの正解数の割合
	//                       1 → 重み付きスコア合計
	//						 2 → 候補数割合を K(%) = obj / 10 としたときの正解数の割合 (dataset_2)
	//                       3 → 重み付きスコア合計 (dataset_2)
	struct_dataset *ds_sample;
	struct_bucket *bucket;
	#ifdef DUAL_SAMPLE_DS
	if(mode <= 1) {
		ds_sample = work->ds_sample;
		bucket = work->bucket;
	} else {
		ds_sample = work->ds_sample_2;
		bucket = work->bucket_2;
	}
	#else
	ds_sample = work->ds_sample;
	bucket = work->bucket;
	#endif
	answer_type *answer = work->answer;
    struct_query_sketch **query_sketch = work->query_sketch;
	int i, q;
	int num_data = ds_sample->num_data; // サンプルデータセットのデータ数
	int trunc_K;

	if(obj < 0) { // 打切りの候補数を割合ではなく実際の個数を指定する．ただし，-個数で指定．
		trunc_K = -obj;
		if(trunc_K > num_data) trunc_K = num_data;
	} else if(obj == 0) {  // 打切り無し
		trunc_K = num_data;
	} else {
		if(PJT_DIM < 64) {
			trunc_K = (double)obj / 1000 * num_data; // 検索を優先度順の上位 trunc_K で打ち切る
		} else {
			trunc_K = (double)obj / 1000000 * num_data; // 検索を優先度順の上位 trunc_K で打ち切る
		}
		if(trunc_K <= 0) trunc_K = 1;
	}

	int num_success = 0; // 正解が得られた質問数（mode = 0 のときに使用する）
	double sum = 0; // 正解の重み付き合計（mode = 1 のときに使用する）

	#ifdef _OPENMP
	int nt = omp_get_max_threads();
	#pragma omp parallel for
	#else
	int nt = 1;
	#endif
	for(i = 0; i < resampling_size; i++)
		answer[i].dist = UINT_MAX;

	static struct_que_c2_n *que_pool = NULL;
	int used_q[nt];
	if(que_pool == NULL) {
		que_pool = (struct_que_c2_n *)malloc(sizeof(struct_que_c2_n) * nt);
		if(que_pool == NULL) {
			fprintf(stderr, "Malloc for que failed.\n");
			exit(0);
		}
	}
	for(q = 0; q < nt; q++) {
		used_q[q] = 0;
	}

	int *bkt = bucket->bkt;
#ifdef TRAINING_PARALLEL
	#ifdef _OPENMP
	#pragma omp parallel for reduction (+: num_success, sum) schedule(static)
	#endif
#endif
	for(q = 0; q < resampling_size; q++) {
		// local variables for parallel
		sketch_type s, as;
		QUE_c2 qu, qu2;
		struct_que_c2_n *que = NULL;
		int k;
		int mid_k; // 同じスケッチを持つデータが現れたときの初めの k と最後の k の平均
		k = 0;
		int num_enum = 1;
		#if defined(NUM_NN) && NUM_NN > 0
		as = query_sketch[q]->answer_sketch[0];
		#else
		as = query_sketch[q]->answer_sketch;
		#endif

#ifndef SCORE_FACTOR
#define SCORE_FACTOR 1
#endif
#define PRINT_SK(msg, sk) do {printf("%s", msg); print_bin(sk);} while(0)
		s = query_sketch[q]->sketch;
		if(s == as) {
			mid_k = k + (bkt[s + 1] - bkt[s]) / 2;
			num_success++;
			#ifndef SCORE_TRUNC
				#ifdef SCORE_POW
				sum += pow(log(SCORE_FACTOR * ds_sample->num_data / (mid_k + 1)), SCORE_POW);
				#else
				sum += log(SCORE_FACTOR * ds_sample->num_data / (mid_k + 1));
				#endif
			#else
				#ifdef SCORE_POW
				sum += pow(log((double)trunc_K / (mid_k + 1)), SCORE_POW);
				#else
				sum += log((double)trunc_K / (mid_k + 1));
				#endif
			#endif
			answer[q].data_num = q + 1;
			answer[q].dist = k + 1;
			goto END_SEARCH; // 検索終了
		}
		k += bkt[s + 1] - bkt[s];
		if(k >= trunc_K) {
			goto END_SEARCH;
		}

		num_enum++;
		s = s ^ (1 << query_sketch[q]->idx[0]);
		if(s == as) {
			mid_k = k + (bkt[s + 1] - bkt[s]) / 2;
			num_success++;
			#ifndef SCORE_TRUNC
				#ifdef SCORE_POW
				sum += pow(log(SCORE_FACTOR * ds_sample->num_data / (mid_k + 1)), SCORE_POW);
				#else
				sum += log(SCORE_FACTOR * ds_sample->num_data / (mid_k + 1));
				#endif
			#else
				#ifdef SCORE_POW
				sum += pow(log((double)trunc_K / (mid_k + 1)), SCORE_POW);
				#else
				sum += log((double)trunc_K / (mid_k + 1));
				#endif
			#endif
			answer[q].data_num = q + 1;
			answer[q].dist = k + 1;
			goto END_SEARCH; // 検索終了
		}
		k += bkt[s + 1] - bkt[s];
		if(k >= trunc_K) {
			goto END_SEARCH;
		}

		int tn;
		#ifdef _OPENMP
		#pragma omp critical 
		#endif
		{
			for(tn = 0; tn < nt; tn++) {
				if(used_q[tn] == 0) {
					que = &que_pool[tn];
					used_q[tn] = 1;
					break;
				}
				if(tn == nt) {
					fprintf(stderr, "No free que in que_pool\n");
					exit(0);
				}
			}
		}

		make_empty_que_c2_n(que);

		// enq pattern of 0...10
		qu.cursor = new_que_e2_n(que);
		qu.key = query_sketch[q]->bd[query_sketch[q]->idx[1]];
		que->details[qu.cursor].sk = query_sketch[q]->sketch ^ (1 << query_sketch[q]->idx[1]);
		que->details[qu.cursor].pt = 1 << 1; // pt = "0...00000010"
		enq_c2_n(&qu, que);

		while(deq_c2_n(&qu, que)) {
			num_enum++;
			s = que->details[qu.cursor].sk;
//			if(qu.key > query_sketch[q]->answer.dist) goto FREE_Q; // s の priority が正解の priority を超えた => fail
			if(s == as) {
				mid_k = k + (bkt[s + 1] - bkt[s]) / 2;
				num_success++;
				#ifndef SCORE_TRUNC
					#ifdef SCORE_POW
					sum += pow(log(SCORE_FACTOR * ds_sample->num_data / (mid_k + 1)), SCORE_POW);
					#else
					sum += log(SCORE_FACTOR * ds_sample->num_data / (mid_k + 1));
					#endif
				#else
					#ifdef SCORE_POW
					sum += pow(log((double)trunc_K / (mid_k + 1)), SCORE_POW);
					#else
					sum += log((double)trunc_K / (mid_k + 1));
					#endif
				#endif
				answer[q].data_num = q + 1;
				answer[q].dist = k + 1;
				goto FREE_Q; // 検索終了
			}
			k += bkt[s + 1] - bkt[s];
			if(k >= trunc_K) {
				goto FREE_Q;
			}

			switch(que->details[qu.cursor].pt & 15) {
			case 0: // X0000 -> enq(X0001) and enq(Y10^{m+1}) if X0000 = Y010^m
			case 8: // X1000 -> enq(X1001) and enq(Y10^{m+1}) if X0000 = Y010^m
				{
					int m = lsb_pos(que->details[qu.cursor].pt);
					if(m > 0 && m < PJT_DIM - 1 && !(que->details[qu.cursor].pt & (1 << (m + 1)))) {
						// Y010^m -> Y10^{m+1}
						qu2.cursor = new_que_e2_n(que);
						qu2.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[m + 1]] - query_sketch[q]->bd[query_sketch[q]->idx[m]];
						que->details[qu2.cursor].sk = (que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[m + 1])) ^ (1 << query_sketch[q]->idx[m]);
						que->details[qu2.cursor].pt = que->details[qu.cursor].pt + (1 << m);
						// Y010^m -> Y010^{m-1}1
						qu.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[0]];
						que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[0]);
						que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
						enq_c2_n(&qu, que);
						enq_c2_n(&qu2, que);
					} else {
						qu.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[0]];
						que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[0]);
						que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
						enq_c2_n(&qu, que);
					}
				}
				break;
			case 4:  // X0100 -> enq(X0101) and enq(X1000)
				// X1000
				qu2.cursor = new_que_e2_n(que);
				qu2.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[3]] - query_sketch[q]->bd[query_sketch[q]->idx[2]];
				que->details[qu2.cursor].sk = (que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[3])) ^ (1 << query_sketch[q]->idx[2]);
				que->details[qu2.cursor].pt = que->details[qu.cursor].pt + 4;
				// X0101
				qu.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[0]];
				que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[0]);
				que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
				enq_c2_n(&qu, que);
				enq_c2_n(&qu2, que);
				break;
			case 1:  // X0001 -> enq(X0010)
			case 5:  // X0101 -> enq(X0110)
			case 9:  // X1001 -> enq(X1010)
			case 13: // X1101 -> enq(X1110) (note that X <> 0, because 0...00 and 0...01 is already processed before while loop)
				qu.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[1]] - query_sketch[q]->bd[query_sketch[q]->idx[0]];
				que->details[qu.cursor].sk = (que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[1])) ^ (1 << query_sketch[q]->idx[0]);
				que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
				enq_c2_n(&qu, que);
				break;
			case 2:  // X0010 -> enq(X0011) and enq(X0100)
			case 10: // X1010 -> enq(X1011) and enq(X1100)
				// X0100 and X1100
				qu2.cursor = new_que_e2_n(que);
				qu2.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[2]] - query_sketch[q]->bd[query_sketch[q]->idx[1]];
				que->details[qu2.cursor].sk = (que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[2])) ^ (1 << query_sketch[q]->idx[1]);
				que->details[qu2.cursor].pt = que->details[qu.cursor].pt + 2;
				// X0011 and X1011
				qu.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[0]];
				que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[0]);
				que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
				enq_c2_n(&qu, que);
				enq_c2_n(&qu2, que);
				break;
			case 6:  // X0110 -> enq(X0111)
			case 12: // X1100 -> enq(X1101)
			case 14: // X1110 -> enq(10111)
				qu.key = qu.key + query_sketch[q]->bd[query_sketch[q]->idx[0]];
				que->details[qu.cursor].sk = que->details[qu.cursor].sk ^ (1 << query_sketch[q]->idx[0]);
				que->details[qu.cursor].pt = que->details[qu.cursor].pt + 1;
				enq_c2_n(&qu, que);
				break;
			case 3:  // X0011
			case 7:  // X0111
			case 11: // X1011
			case 15: // X1111 -> nothing to do
				break;
			}
		}
FREE_Q:
		#ifdef _OPENMP
		#pragma omp critical 
		#endif
		{
			used_q[tn] = 0;
		}
END_SEARCH: ;
	}

//printf("precision_resample_enum: size = %d, success = %d\n", resampling_size, num_success); //getchar();
	*prec = (double)100 * num_success / resampling_size;
	return (mode == 1 ? sum / resampling_size: (double)100 * num_success / resampling_size);
}
#endif

#ifdef EVAL_BY_SEQUENTIAL_FILTERING
// AIRやLSによるピボット探索時に用いる Sequential Filtering に基づく，精度（recall）の評価		
// mode: 評価の仕方の指定：0 → 正解数の割合（未実装？）
//                       1 → 重み付きスコア合計
//						 2 → 候補数割合を K(%) = obj / 10 としたときの正解数の割合 (dataset_2)
//                       3 → 重み付きスコア合計 (dataset_2)
// obj:  評価時の候補数のデータセットのデータ件数に対する割合を指定する．
//       PJT_DIM < 64   -> パーミル（1000分の1単位）
//		         >= 64  -> ppm 
double precision_resample_by_sequential_filtering(int obj, int resampling_size, int mode, double *prec, struct_work_for_pivot_selection *work)
{
	struct_dataset *ds_sample;
	sketch_type *sketch;
	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);
    #ifdef DUAL_SAMPLE_DS
		if(mode <= 1) {
			ds_sample = work->ds_sample;
			sketch = work->sketch;
		} else {
			ds_sample = work->ds_sample_2;
			sketch = work->sketch_2;
		}
	#else
		ds_sample = work->ds_sample;
		sketch = work->sketch;
	#endif
    struct_query_sketch **query_sketch = work->query_sketch;
	answer_type *answer = work->answer;
	int q;
	int num_data = ds_sample->num_data; // サンプルデータセットのデータ数
	int trunc_K;
	if(obj < 0) { // 打切りの候補数を割合ではなく実際の個数を指定する．ただし，-個数で指定．
		trunc_K = -obj;
		if(trunc_K > num_data) trunc_K = num_data;
	} else if(obj == 0) {  // 打切り無し
		trunc_K = num_data;
	} else {
		if(PJT_DIM < 64) {
			trunc_K = (double)obj / 1000 * num_data; // 検索を優先度順の上位 trunc_K で打ち切る
		} else {
			trunc_K = (double)obj / 1000000 * num_data; // 検索を優先度順の上位 trunc_K で打ち切る
		}
		if(trunc_K <= 0) trunc_K = 1;
	}
	int num_success = 0; // 正解が得られた質問数（mode = 0 のときに使用する）
	double sum = 0; // 正解の重み付き合計（mode = 1 のときに使用する）

//	printf("num_data = %d, trunc_K = %d\n", num_data, trunc_K);
	// answerの設定は不要？
	#ifdef _OPENMP
	#pragma omp parallel for
	#endif
	for(q = 0; q < resampling_size; q++) {
		answer[q].dist = UINT_MAX;
	}

#if defined(USE_QUICK_SELECT_IN_EVALUATION) && defined(NUM_NN) // （失敗？）複数個のk-NN（k = NUM_NN）の実距離と射影距離を用いて評価するときに quick_select を用いる
// fprintf(stderr, "USE QUICK SELECTION\n"); getchar();
	#ifdef TRAINING_PARALLEL
	#pragma omp parallel for reduction (+: sum, num_success) schedule(static)
	#endif
	for(q = 0; q < resampling_size; q++) {
		answer_type_NN correct_answer = query_sketch[q]->answer;
		dist_type *answer_score = correct_answer.dist; // answer_score[k] = "k-NN の priority"（make_query_sketch_for_resample で設定）
		dist_type *score = malloc(sizeof(dist_type) * num_data);
		int *idx = malloc(sizeof(int) * num_data);
		int *rank = malloc(sizeof(int) * num_data);

// 求めるもの
//		質問[q]のデータに対するk近傍（実距離で順位kのもの）の射影距離での順位p_rank[k]．ただし，p_rank[k] < trunc_K のもののみ．それ以外は集計しない．
//		質問[q]のデータに対するk近傍のデータ番号 = correct_answer.data_num[k] (k < NUM_NN)
//		#ifdef _OPENMP
//		#pragma omp parallel for
//		#endif
		for(int i = 0; i < num_data; i++) {
			score[i] = priority(sketch[i], query_sketch[q]); 
			idx[i] = i;
		}
//		clock_gettime(CLOCK_METHOD, &tp1);
		quick_select_k(idx, score, 0, num_data - 1, trunc_K); // priority の上位 trunc_K を選ぶ（ソートされていない）
		quick_sort(idx, score, 0, trunc_K - 1); // priority の上位 trunc_K をソート
//		clock_gettime(CLOCK_METHOD, &tp2);
//		time_for_eval+= e_time(&tp1, &tp2);
//		for(int i = 0; i < 100; i++) {
//			printf("score[%d] = %d, score[idx[%d]] = %d\n", i, score[i], idx[i], score[idx[i]]);
//		}
//		getchar();
	    for(int i = 0; i < num_data; i++) rank[idx[i]] = i; // rank[i] = データ[i] の priority の順位 (ただし，trunc_K 以上は不正確)
		for(int k = 0; k < NUM_NN; k++) {
			int ans = correct_answer.data_num[k], rnk = rank[correct_answer.data_num[k]];
//			printf("answer[%d] = %d, rank = %d\n", k, ans, rnk); getchar();
			if(rnk >= trunc_K) continue;
			#ifdef SCORE_NEW
				#ifndef SCORE_TRUNC
					#ifdef SCORE_POW
					sum += pow(log(SCORE_FACTOR * (double)num_data / (rnk + 1)) * log((double)num_data / (k + 1)), SCORE_POW);
					#else
					sum += log(SCORE_FACTOR * (double)num_data / (rnk + 1)) * log((double)num_data / (k + 1));
					#endif
				#else
					#ifdef SCORE_POW
					sum += pow(log((double)trunc_K / (rnk + 1)) * log((double)trunc_K / (k + 1)), SCORE_POW);
					#else
					sum += log((double)trunc_K / (rnk + 1)) * log((double)trunc_K / (k + 1));
					#endif
				#endif
//				getchar();
			#else
				#ifndef SCORE_TRUNC
					#ifdef SCORE_POW
					sum += pow(log(SCORE_FACTOR * num_data / (rnk + 1)) / (k + 1), SCORE_POW);
					#else
					sum += log(SCORE_FACTOR * num_data / (rnk + 1)) / (k + 1);
					#endif
				#else
					#ifdef SCORE_POW
					sum += pow(log((double)trunc_K / (rnk + 1)) / (k + 1), SCORE_POW);
					#else
					sum += log((double)trunc_K / (rnk + 1)) /  (k + 1);
					#endif
				#endif
			#endif
// answerの設定は不要？
			if(k == 0) {
				answer[q].data_num = q + 1;
//				answer[q].dist = mid_k[0] + 1;
				answer[q].dist = rank[0] + 1;
			}
		}

		free(score);
		free(idx);
		free(rank);
//		getchar();
	}
#else
// fprintf(stderr, "No QUICK_SELECTION\n"); getchar();
	#ifdef TRAINING_PARALLEL
	#pragma omp parallel for reduction (+: sum, num_success) schedule(static)
	#endif
	for(q = 0; q < resampling_size; q++) {
		//	各射影次元 dim について，（dim = 0, ... , PJT_DIM - 1）分割境界と質問の最小距離を求める．
		//	bd[dim] = | dist(q, p[dim]) - r[dim] | （score_2のときは，それを2乗しておく）
		//	8ビットごとに分割した優先順位（score_p）を求めるための表関数を作成する．
		//	以上は，すでに作成済みであるとする（make_query_sketch_for_resample および remake_query_sketch_for_resample）
		// local variables for parallel
		#ifndef NUM_NN
			answer_type correct_answer;
			#ifdef DUAL_SAMPLE_DS
				if(mode <= 1) {
					correct_answer = query_sketch[q]->answer;
				} else {
					correct_answer = query_sketch[q]->answer_2;
				}
			#else
				correct_answer = query_sketch[q]->answer;
			#endif
		#else
			answer_type_NN correct_answer;
			#ifdef DUAL_SAMPLE_DS
				if(mode <= 1) {
					correct_answer = query_sketch[q]->answer;
				} else {
					correct_answer = query_sketch[q]->answer_2;
				}
			#else
				correct_answer = query_sketch[q]->answer;
			#endif
		#endif
		#ifndef NUM_NN
			dist_type score, answer_score;
			answer_score = correct_answer.dist;
			int mid_k; // 同じスケッチを持つデータが現れたときの初めの k と最後の k の平均
			int n_low = 0, n_eq = 0; // 優先順位が正解のものより高い（スコアが低い）ものの個数，正解のものと同じ（スコアが等しい）ものの個数
			int i = 0;
			for( ; i < num_data / 8; i++) {
				score = priority(sketch[i], query_sketch[q]);
				if(score < answer_score) {
					n_low++;
				} else if(score == answer_score) {
					n_eq++;
				}
			}
			if(n_low > trunc_K) continue;

			for( ; i < num_data / 4; i++) {
				score = priority(sketch[i], query_sketch[q]);
				if(score < answer_score) {
					n_low++;
				} else if(score == answer_score) {
					n_eq++;
				}
			}
			if(n_low > trunc_K) continue;

			for( ; i < num_data / 2; i++) {
				score = priority(sketch[i], query_sketch[q]);
				if(score < answer_score) {
					n_low++;
				} else if(score == answer_score) {
					n_eq++;
				}
			}
			if(n_low > trunc_K) continue;

			for( ; i < num_data; i++) {
				score = priority(sketch[i], query_sketch[q]);
				if(score < answer_score) {
					n_low++;
				} else if(score == answer_score) {
					n_eq++;
				}
			}
			if(n_low > trunc_K) continue;

			mid_k = n_low + n_eq / 2;
			if(mid_k < trunc_K) {
				num_success++;
			}
			#ifndef SCORE_TRUNC
				#ifdef SCORE_POW
				sum += pow(log(SCORE_FACTOR * (double)ds_sample->num_data / (mid_k + 1)), SCORE_POW);
				#else
				sum += log(SCORE_FACTOR * (double)ds_sample->num_data / (mid_k + 1));
				#endif
			#else
				#ifdef SCORE_POW
				sum += pow(log((double)trunc_K / (mid_k + 1)), SCORE_POW);
				#else
				sum += log((double)trunc_K / (mid_k + 1));
				#endif
			#endif
// answerの設定は不要？
			answer[q].data_num = q + 1;
			answer[q].dist = mid_k + 1;
		#else // NUM_NN （最近傍解以外でも評価）
			dist_type score, *answer_score = correct_answer.dist;
			int *p_idx = query_sketch[q]->p_idx;
			int mid_k[NUM_NN]; // 同じスケッチを持つデータが現れたときの初めの k と最後の k の平均
			int n_low[NUM_NN] = {0}, n_eq[NUM_NN] = {0}; // 優先順位が正解のものより高い（スコアが低い）ものの個数，正解のものと同じ（スコアが等しい）ものの個数
			int i;
			for(int k = 0; k < NUM_NN; k++) {
				n_low[k] = n_eq[k] = 0;
			}
			for(i = 0; i < num_data; i++) {
				score = priority(sketch[i], query_sketch[q]); 
				if(score > query_sketch[q]->max_dist) continue;
				for(int k = NUM_NN - 1; k >= 0; k--) {
					if(score < answer_score[p_idx[k]]) { // answer_scoreの大きい順に調べる
						n_low[p_idx[k]]++;
					} else if(score == answer_score[p_idx[k]]) {
						n_eq[p_idx[k]]++;
					} else {
						break; // 
					}
				}
			}
			for(int k = 0; k < NUM_NN; k++) {
				if(n_low[k] > trunc_K) continue;
				mid_k[k] = n_low[k] + n_eq[k] / 2;
				if(mid_k[k] < trunc_K) {
					num_success += (NUM_NN - k);
				}
				#ifdef SCORE_NEW
					#ifndef SCORE_TRUNC
						#ifdef SCORE_POW
						sum += pow(log(SCORE_FACTOR * (double)ds_sample->num_data / (mid_k[k] + 1)) * log((double)ds_sample->num_data / (k + 1)), SCORE_POW);
						#else
						sum += log(SCORE_FACTOR * (double)ds_sample->num_data / (mid_k[k] + 1)) * log((double)ds_sample->num_data / (k + 1));
						#endif
					#else
						#ifdef SCORE_POW
						sum += pow(log((double)trunc_K / (mid_k[k] + 1)) * log((double)trunc_K / (k + 1)), SCORE_POW);
						#else
						sum += log((double)trunc_K / (mid_k[k] + 1)) * log((double)trunc_K / (k + 1));
						#endif
					#endif
				#else
					#ifndef SCORE_TRUNC
						#ifdef SCORE_POW
						sum += pow(log(SCORE_FACTOR * ds_sample->num_data / (mid_k[k] + 1)) / (k + 1), SCORE_POW);
						#else
						sum += log(SCORE_FACTOR * ds_sample->num_data / (mid_k[k] + 1)) / (k + 1);
						#endif
					#else
						#ifdef SCORE_POW
						sum += pow(log((double)trunc_K / (mid_k[k] + 1)) / (k + 1), SCORE_POW);
						#else
						sum += log((double)trunc_K / (mid_k[k] + 1)) /  (k + 1);
						#endif
					#endif
				#endif
// answerの設定は不要？
				if(k == 0) {
					answer[q].data_num = q + 1;
					answer[q].dist = mid_k[0] + 1;
				}
			}
		#endif
	}
#endif // USE_QUICK_SELECT_IN_EVALUATION

	#ifndef NUM_NN
	*prec = (double)100 * num_success / resampling_size;
	#else
	*prec = (double)100 * num_success / resampling_size / NUM_NN;
	#endif

	clock_gettime(CLOCK_METHOD, &tp2);
	time_for_eval+= e_time(&tp1, &tp2);
	count_eval++;
	sum_eval += resampling_size;

	#ifndef NUM_NN
	return (mode % 2 == 1 ? sum / resampling_size: *prec);
	#else
	return (mode % 2 == 1 ? sum / resampling_size / NUM_NN: *prec);
	#endif
}
#endif

#ifdef USING_CORRELATION
// AIRやLSによるピボット探索時に用いる 質問とサンプルデータ間の実距離とpriorityの相関関係によるピボットの評価
// 事前にquery_sketchやsketchは求めておくこと（priorityは除く）		
double evaluation_by_correlation_of_distance_and_priority(int resampling_size, struct_work_for_pivot_selection *work)
{
	struct_dataset *ds_sample = work->ds_sample;
	sketch_type *sketch = work->sketch;
    struct_query_sketch **query_sketch = work->query_sketch;
	int num_data = ds_sample->num_data; // サンプルデータセットのデータ数

	double sa, sb, sa2, sb2, ava, avb, va, vb, cov;
	sa = sb = sa2 = sb2 = 0;

//	#ifdef TRAINING_PARALLEL
//	#pragma omp parallel for reduction (+: 	sa, sb, sa2, sb2) schedule(static)
//	#endif
	for(int q = 0; q < resampling_size; q++) {
		for(int i = 0; i < num_data; i++) {
			query_sketch[q]->priority[i] = priority(sketch[i], query_sketch[q]);
			#ifdef TAKE_SQRT
			double di = sqrt(query_sketch[q]->distance[i]);
			double pr = sqrt(query_sketch[q]->priority[i]);
			#else
			double di = query_sketch[q]->distance[i];
			double pr = query_sketch[q]->priority[i];
			#endif
			sa += di;
			sa2 += di * di;
			sb += pr;
			sb2 += pr * pr;
		}
	}
	int n = resampling_size * num_data;
	ava = sa / n;
	va = sa2 - n * ava * ava;
	avb = sb / n;
	vb = sb2 - n * avb * avb;
	cov = 0;

//	#ifdef TRAINING_PARALLEL
//	#pragma omp parallel for reduction (+: cov) schedule(static)
//	#endif
	for(int q = 0; q < resampling_size; q++) {
		for(int i = 0; i < num_data; i++) {
			#ifdef TAKE_SQRT
			double di = sqrt(query_sketch[q]->distance[i]);
			double pr = sqrt(query_sketch[q]->priority[i]);
			#else
			double di = query_sketch[q]->distance[i];
			double pr = query_sketch[q]->priority[i];
			#endif
			cov += (di - ava) * (pr - avb);
		}
	}
	return cov / sqrt(va * vb);
}
#endif

#ifdef NARROW_SKETCH
// スケッチからバケット表（idxとbkt）を作成する
// sk = スケッチ，num_data = データ数
// idx, bkt = バケット表の配列へのポインタ
// スケッチ sk[0], sk[1], ... , sk[num_data - 1] をスケッチを整数と見て昇順に並べたとき（実際にソートするわけでなはい）
// bkt[s] = スケッチ s の最左位置
// idx[i] = スケッチの昇順で i 番目のスケッチの元の位置（スケッチを相対ソートしたときのインデックスに相当する）
// つまり，idx[0], ... , idx[num_data - 1] は，0, ... , num_data - 1 の並べ替えで，
// sk[idx[0]] <= sk[idx[1]] <= ... <= sk[idx[num_data - 1]] になっている（相対ソート）
// スケッチ s は，スケッチ順の並びで，bkt[s], bkt[s] + 1, ... , bkt[s + 1] - 1 の位置にある．
// スケッチ s は，元の並びでは，idx[bkt[s]], idx[bkt[s] + 1], ... , idx[bkt[s + 1] - 1] に現れている．
// スケッチ s の出現数は，bkt[s + 1] - bkt[s] である．bkt[s] = bkt[s + 1] のときは，s の出現数は 0 である．
void make_idx_bkt(sketch_type sk[], int num_data, int **idx, int **bkt)
{
	unsigned int bkt_size = (1U << PJT_DIM);

	if(*idx == NULL) *idx = (int *)malloc(sizeof(int) * num_data);
	if(*bkt == NULL) *bkt = (int *)malloc(sizeof(int) * (bkt_size + 2));

	int *bucket = *bkt + 1;
	for(int i = 0; i < bkt_size + 1; i++) bucket[i] = 0;
	for(int i = 0; i < num_data; i++) bucket[sk[i] + 1]++;
	for(int i = 0; i < bkt_size; i++) bucket[i + 1] += bucket[i];
	for(int i = 0; i < num_data; i++) (*idx)[bucket[sk[i]]++] = i;
	(*bkt)[0] = 0;
}
#endif

/*
static int comp(const void *a, const void *b)
{
	if(*((unsigned int *) a) < *((unsigned int *) b))
		return -1;
	else if(*((unsigned int *) a) == *((unsigned int *) b))
		return 0;
	else
		return 1;
}

dist_type compute_rad(ftr_type center, int dim, int samplesize, int *count_tbl)
{
	int i;
	dist_type result;

	for(i = 0; i < samplesize; i++){	
		count_tbl[i] = DISTANCE(sample[i], piv, dim);
	}
	qsort(count_tbl, samplesize, sizeof(dist_type), comp);
	int x;
	if(samplesize % 2 == 1) {
		x = (samplesize + 1) / 2;
		result = count_tbl[x];
	}
	else {
		x = samplesize / 2;
		result = (count_tbl[x] + count_tbl[x + 1]) / 2;
	}
	return result;
}
*/

int difference_QBP(int dim, ftr_type c1, ftr_type c2) {
	int i, d = 0;
	for(i = PART_START(dim); i <= PART_END(dim); i++) {
		d += (c1[i] != c2[i]);
	}
	return d;
}

// used部分だけでの違いを求める
int difference_SQBP(ftr_type c1, ftr_type c2, int used[], int num_used) {
	int i, d = 0;
	for(i = 0; i < num_used; i++) {
		d += (c1[used[i]] != c2[used[i]]);
	}
	return d;
}

int difference_CSQBP(ftr_type c1, ftr_type c2, int j_start, int num_j) {
	int i, d = 0;
	for(i = 0; i < num_j; i++) {
		int j = j_start + i;
		if(j >= FTR_DIM) j = 0;
		d += (c1[j] != c2[j]);
	}
	return d;
}

void pre_rotation_dataset(struct_dataset *ds, int *rotation)
{
	for(int i = 0; i < ds->num_data; i++) {
		pre_rotation_ftr(ds->ftr_id[i].ftr, rotation);
	}
}

#ifdef EVAL_BY_RANK_SCORE

#define TRIAL 3
// 距離（dist_type）の配列を相対的にソートする．idxを入れ替える．
int find_pivot_for_dist(int idx[], dist_type d[], int i, int j)
{
   int k;

	for(int t = 0; t < TRIAL; t++) {
		k = random() % (j - i + 1) + i;
		if(d[idx[i]] != d[idx[k]]) {
			return (d[idx[i]] > d[idx[k]] ? i : k);
		}
	}
	for(k = i + 1; k <= j; k++) {
		if(d[idx[i]] != d[idx[k]]) {
			return (d[idx[i]] > d[idx[k]] ? i : k);
		}
	}
	return -1;
}

int partition_by_pivot_for_dist(int idx[], dist_type d[], int i, int j, dist_type piv)
{
   int left, right;
   int temp;
   left = i;   right = j;
   do {
      while(d[idx[left]] < piv) left++;
      while(d[idx[right]] >= piv) right--;
      if (left < right) { 
         temp = idx[left];
         idx[left] = idx[right];
         idx[right] = temp;
      }
   } while(left <= right);
   return left;
}

void quick_sort_for_dist(int idx[], dist_type d[], int i, int j)
{
	int pivotindex, k;
	pivotindex = find_pivot_for_dist(idx, d, i, j);
	if (pivotindex >= 0) {
		k = partition_by_pivot_for_dist(idx, d, i, j, d[idx[pivotindex]]);
		quick_sort_for_dist(idx, d, i, k - 1);
		quick_sort_for_dist(idx, d, k, j);
	}
}

void rank_for_dist(int idx[], int rank[], int n)
{
    for(int i = 0; i < n; i++) rank[idx[i]] = i;
}

void start_score_by_ranking(void)
{
	time_for_score_by_ranking = time_for_priority = 0;
}

#ifdef SCORE_OF_AEVRAGE
// mode = 0 -> 再サンプリングのみ，mode = 1 -> 全体）
double score_by_ranking(struct_work_for_pivot_selection *work, int mode)
{
	clock_gettime(CLOCK_METHOD, &tp_sc_1);
    int nq, nd;
	sketch_type *sketch = work->sketch;
	struct_query_sketch **query_sketch = work->query_sketch;
    dist_type **r_dist, **p_dist = work->projected_distance;
    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        r_dist = work->real_distance;
    } else {
        nq = work->sample_query->num_samples; nd = work->sample_data->num_samples;
        r_dist = work->real_distance;
    }
	double sum = 0;

	#ifdef _OPENMP
	#pragma omp parallel for 
	#endif
	for(int q = 0; q < nq; q++) {
		for(int i = 0; i < nd; i++) {
			p_dist[query_sketch[q]->query.query_num][i] = priority(sketch[i], query_sketch[q]);
		}
	}

    #ifdef _OPENMP
    #pragma omp parallel for reduction (+: sum) schedule(static)
    #endif
	for(int q = 0; q < nq; q++) {
		int d_idx[nd], p_idx[nd], d_rank[nd], p_rank[nd]; // 距離と射影距離のソート用インデックスとランク表
		dist_type r_temp[nd], p_temp[nd];
		for(int i = 0; i < nd; i++) {
			d_idx[i] = p_idx[i] = i;
			r_temp[i] = r_dist[query_sketch[q]->query.query_num][work->d_idx[i]];
			p_temp[i] = p_dist[query_sketch[q]->query.query_num][work->d_idx[i]];
		}
		quick_sort_for_dist(d_idx, r_temp, 0, nd - 1); // 質問[q]とデータ間の実距離を相対ソート
		rank_for_dist(d_idx, d_rank, nd); // d_rank[i] = 質問[q]とデータ[i]間の実距離の順位
//		printf("r_dist, q, i, r_dist(q,i)\n");
//		for(int i = 0; i < nd; i++) {
//			printf("r_dist, %d, %d, %d\n", query_sketch[q]->query.query_num, work->d_idx[i], r_temp[i]);
//		}
//		for(int i = 0; i < nd; i++) {
//			printf("rank, %d, %d, %d\n", q, i, d_rank[i]);
//		}
		quick_sort_for_dist(p_idx, p_temp, 0, nd - 1); // 射影距離を相対ソート
		rank_for_dist(p_idx, p_rank, nd); //　射影距離の順位
//		for(int i = 0; i < nd; i++) {
//			printf("p_dist, %d, %d, %d\n", q, p_idx[i], p_dist[q][p_idx[i]]);
//		}
//		for(int i = 0; i < nd; i++) {
//			printf("rank, %d, %d, %d\n", q, i, p_rank[i]);
//		}
		double score = 0, best = 0;
		for(int i = 0; i < nd; i++) {
			#ifdef RANK_SCORE_POW
			#if RANK_SCORE_POW == 0
			score += log((double)nd / (p_rank[i] + 1)) / log(d_rank[i] + 2);
			best += log((double)nd / (d_rank[i] + 1)) / log(d_rank[i] + 2);
			#else
			score += log((double)nd / (p_rank[i] + 1)) / pow(d_rank[i] + 1, RANK_SCORE_POW);
			best += log((double)nd / (d_rank[i] + 1)) / pow(d_rank[i] + 1, RANK_SCORE_POW);
			#endif
			#else
			score += log((double)nd / (p_rank[i] + 1)) / (d_rank[i] + 1);
			best += log((double)nd / (d_rank[i] + 1)) / (d_rank[i] + 1);
			#endif
//			printf("p_rank, %d, %d, d_rank, %d, %d, sc, %10.8lf\n", i, p_rank[i], i, d_rank[i], log((double)nd / (p_rank[i] + 1)) / (d_rank[i] + 1));
		}
//		printf("score, %d, %10.8lf\n", q, score / nd);
		sum += score / best;
//		sum += score;
	}

//	printf("score_by_ranking, %10.8lf\n", sum / nq);
//	getchar();
	clock_gettime(CLOCK_METHOD, &tp_sc_2);
	time_for_score_by_ranking += e_time(&tp_sc_1, &tp_sc_2);
	return sum / nq;
}
#else
// mode = 0 -> 再サンプリングのみ，mode = 1 -> 全体）
double score_by_ranking(struct_work_for_pivot_selection *work, int mode)
{
	clock_gettime(CLOCK_METHOD, &tp_sc_1);
    int nq, nd;
	sketch_type *sketch = work->sketch;
	struct_query_sketch **query_sketch = work->query_sketch;
    dist_type **r_dist, **p_dist = work->projected_distance;
    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        r_dist = work->real_distance;
    } else {
        nq = work->sample_query->num_samples; nd = work->sample_data->num_samples;
        r_dist = work->real_distance;
    }

	#ifdef _OPENMP
	#pragma omp parallel for 
	#endif
	for(int q = 0; q < nq; q++) {
		for(int i = 0; i < nd; i++) {
			p_dist[query_sketch[q]->query.query_num][i] = priority(sketch[i], query_sketch[q]);
		}
	}

	static int *d_idx = NULL;
	if(d_idx == NULL) d_idx = malloc(sizeof(int) * work->sample_query->num_samples * work->sample_data->num_samples);
	static int *p_idx = NULL;
	if(p_idx == NULL) p_idx = malloc(sizeof(int) * work->sample_query->num_samples * work->sample_data->num_samples);
	static int *d_rank = NULL;
	if(d_rank == NULL) d_rank = malloc(sizeof(int) * work->sample_query->num_samples * work->sample_data->num_samples);
	static int *p_rank = NULL;
	if(p_rank == NULL) p_rank = malloc(sizeof(int) * work->sample_query->num_samples * work->sample_data->num_samples);
	static dist_type *r_temp = NULL;
	if(r_temp == NULL) r_temp = malloc(sizeof(dist_type) * work->sample_query->num_samples * work->sample_data->num_samples);
	static dist_type *p_temp = NULL;
	if(p_temp == NULL) p_temp = malloc(sizeof(dist_type) * work->sample_query->num_samples * work->sample_data->num_samples);

	int k = 0;
	for(int q = 0; q < nq; q++) {
		for(int i = 0; i < nd; i++) {
			d_idx[k] = p_idx[k] = k;
			r_temp[k] = r_dist[query_sketch[q]->query.query_num][work->d_idx[i]];
			p_temp[k] = p_dist[query_sketch[q]->query.query_num][work->d_idx[i]];
			k++;
		}
	}
	quick_sort_for_dist(d_idx, r_temp, 0, nq * nd - 1); // 質問[q]とデータ間の実距離を相対ソート
	rank_for_dist(d_idx, d_rank, nq * nd); // d_rank[i] = 質問[q]とデータ[i]間の実距離の順位
	quick_sort_for_dist(p_idx, p_temp, 0, nq * nd - 1); // 射影距離を相対ソート
	rank_for_dist(p_idx, p_rank, nq * nd); //　射影距離の順位
	double score = 0, best = 0;
	for(int i = 0; i < nq * nd; i++) {
		#ifdef RANK_SCORE_POW
		#if RANK_SCORE_POW == 0
		score += log((double)nq * nd / (p_rank[i] + 1)) / log(d_rank[i] + 2);
		best += log((double)nq * nd / (d_rank[i] + 1)) / log(d_rank[i] + 2);
		#else
		score += log((double)nq * nd / (p_rank[i] + 1)) / pow(d_rank[i] + 1, RANK_SCORE_POW);
		best += log((double)nq * nd / (d_rank[i] + 1)) / pow(d_rank[i] + 1, RANK_SCORE_POW);
		#endif
		#else
		score += log((double)nq * nd / (p_rank[i] + 1)) / (d_rank[i] + 1);
		best += log((double)nq * nd / (d_rank[i] + 1)) / (d_rank[i] + 1);
		#endif
	}
	clock_gettime(CLOCK_METHOD, &tp_sc_2);
	time_for_score_by_ranking += e_time(&tp_sc_1, &tp_sc_2);
	return score / best;
}
#endif

int d_idx[NUM_SAMPLE_DATA], p_idx[NUM_SAMPLE_DATA];
int d_rank[NUM_SAMPLE_DATA], p_rank[NUM_SAMPLE_DATA]; // 距離と射影距離のソート用インデックスとランク表
dist_type r_temp[NUM_SAMPLE_DATA], p_temp[NUM_SAMPLE_DATA];
int d_idx2[NUM_SAMPLE_DATA], p_idx2[NUM_SAMPLE_DATA];
//int d_idx[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_idx[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA];
//int d_rank[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_rank[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA]; // 距離と射影距離のソート用インデックスとランク表
//dist_type r_temp[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_temp[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA];
//int d_idx2[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_idx2[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA];
//int d_rank2[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_rank2[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA]; // 距離と射影距離のソート用インデックスとランク表
//int d_idx3[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_idx3[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA];
//int d_rank3[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_rank3[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA]; // 距離と射影距離のソート用インデックスとランク表
//int d_idx4[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA], p_idx4[NUM_SAMPLE_QUERIES][NUM_SAMPLE_DATA];

#if defined(USE_QUICK_SELECT_PARA_WORK) && defined(_OPENMP)
work_select_para *work_sel = NULL;
#endif

// mode = 0 -> 再サンプリングのみ，mode = 1 -> 全体）
double score_by_kNN_ranking(struct_work_for_pivot_selection *work, int mode)
{
//	fprintf(stderr, "score_by_kNN_ranking start\n");

	#if defined(USE_QUICK_SELECT_PARA_WORK) && defined(_OPENMP)
	int nt = omp_get_max_threads();
	if(nt > 8) nt = 8;
    if(work_sel == NULL) work_sel = new_work_select_para(nt);
	#endif

	clock_gettime(CLOCK_METHOD, &tp_sc_1);
    int nq, nd;
	sketch_type *sketch = work->sketch;
	struct_query_sketch **query_sketch = work->query_sketch;
    dist_type **r_dist, **p_dist = work->projected_distance;
    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        r_dist = work->real_distance;
    } else {
        nq = work->sample_query->num_samples; nd = work->sample_data->num_samples;
        r_dist = work->real_distance;
    }
	double sum = 0;

	#ifdef _OPENMP
	#pragma omp parallel for 
	#endif
	for(int q = 0; q < nq; q++) {
		for(int i = 0; i < nd; i++) {
			p_dist[query_sketch[q]->query.query_num][i] = priority(sketch[i], query_sketch[q]);
		}
	}
//	fprintf(stderr, "start main loop in score_by_kNN_ranking\n");

//    #ifdef _OPENMP
//    #pragma omp parallel for reduction (+: sum) schedule(static)
//    #endif
	for(int q = 0; q < nq; q++) {
//		int d_idx[nd], p_idx[nd], d_rank[nd], p_rank[nd]; // 距離と射影距離のソート用インデックスとランク表
//		dist_type r_temp[nd], p_temp[nd];
		#ifdef _OPENMP
		#pragma omp parallel for 
		#endif
//		fprintf(stderr, "query_sketch[%d] ", q);
		for(int i = 0; i < nd; i++) {
			d_idx[i] = p_idx[i] = i;
			d_idx2[i] = p_idx2[i] = i;
//			d_idx3[i] = p_idx3[i] = i;
//			d_idx4[i] = p_idx4[i] = i;
			r_temp[i] = r_dist[query_sketch[q]->query.query_num][work->d_idx[i]];
			p_temp[i] = p_dist[query_sketch[q]->query.query_num][work->d_idx[i]];
//			p_temp[i] = priority(sketch[i], query_sketch[q]);
		}
//		fprintf(stderr, "... OK\n");
#ifndef NUM_NN_FOR_EVAL
#define NUM_NN_FOR_EVAL 100
#endif
		int k = NUM_NN_FOR_EVAL;
		if(k > nd) k = nd;
		#ifdef USE_QUICK_SELECT
//		printf("quick_select\n"); exit(0);
		quick_select_k(d_idx, r_temp, 0, nd - 1, k); // 質問[q]とデータ間の実距離のtop-kを選ぶ
		quick_sort_for_dist(d_idx, r_temp, 0, k - 1);
//		for(int x = 0; x < k; x++) { printf("(1) r_temp[%d] = %d\n", d_idx[x], r_temp[d_idx[x]]); }
		rank_for_dist(d_idx, d_rank, nd); // d_rank[i] = 質問[q]とデータ[i]間の実距離の順位
//		for(int x = 0; x < k; x++) { printf("(1) d_rank[%d] = %d\n", d_idx[x], d_rank[d_idx[x]]); }
		quick_select_k(p_idx, p_temp, 0, nd - 1, k); // 射影距離のtop-kを選ぶ
		quick_sort_for_dist(p_idx, p_temp, 0, k - 1);
//		for(int x = 0; x < k; x++) { printf("(1) p_temp[%d] = %d\n", p_idx[x], p_temp[p_idx[x]]); }
		rank_for_dist(p_idx, p_rank, nd); //　射影距離の順位
//		for(int x = 0; x < k; x++) { printf("(1) p_rank[%d] = %d\n", p_idx[x], p_rank[p_idx[x]]); }
		#elif defined(USE_QUICK_SELECT_PARA_WORK) && defined(_OPENMP)
//		#ifdef USE_QUICK_SELECT_PARA_WORK
//		printf("quick_select_para_work\n");
        quick_select_k_para_work(d_idx2, r_temp, nd, k, work_sel);
        int k2 = get_top_k_from_work_para(d_idx, d_idx2, work_sel);
		quick_sort_for_dist(d_idx, r_temp, 0, k2 - 1);
//		for(int x = 0; x < k2; x++) { printf("r_temp[%d] = %d\n", d_idx2[x], r_temp[d_idx2[x]]); }
		for(int x = 0; x < nd; x++) d_rank[x] = k2;
		rank_for_dist(d_idx, d_rank, k2); // d_rank[i] = 質問[q]とデータ[i]間の実距離の順位
//		for(int x = 0; x < k2; x++) { printf("d_rank2[%d] = %d\n", d_idx2[x], d_rank2[d_idx2[x]]); }
        quick_select_k_para_work(p_idx2, p_temp, nd, k, work_sel);
        int k3 = get_top_k_from_work_para(p_idx, p_idx2, work_sel);
		quick_sort_for_dist(p_idx, p_temp, 0, k3 - 1);
//		for(int x = 0; x < k3; x++) { printf("p_temp[%d] = %d\n", p_idx2[x], p_temp[p_idx2[x]]); }
		for(int x = 0; x < nd; x++) p_rank[x] = k3;
		rank_for_dist(p_idx, p_rank, k3); //　射影距離の順位
//		for(int x = 0; x < k3; x++) { printf("p_rank2[%d] = %d\n", p_idx2[x], p_rank2[p_idx2[x]]); }
//		#endif
		#else
		quick_sort_for_dist(d_idx, r_temp, 0, nd - 1); // 質問[q]とデータ間の実距離を相対ソート
		rank_for_dist(d_idx, d_rank, nd); // d_rank[i] = 質問[q]とデータ[i]間の実距離の順位
		quick_sort_for_dist(p_idx, p_temp, 0, nd - 1); // 射影距離を相対ソート
		rank_for_dist(p_idx, p_rank, nd); //　射影距離の順位
		#endif
/*
		for(int x = 0; x < k; x++) {
			printf("q = %d, d_idx[%d] = %d, r_temp = %d, p_idx[%d] = %d, p_temp = %d\n", q, x, d_idx[x], r_temp[d_idx[x]], x, p_idx[x], r_temp[p_idx[x]]);
			printf("j (d_idx[%d]) = %d, m = %d\n", x, d_idx[x], p_rank[d_idx[x]]);
			printf("q = %d, d_idx2[%d] = %d, r_temp = %d, p_idx2[%d] = %d, p_temp = %d\n", q, x, d_idx2[x], r_temp[d_idx2[x]], x, p_idx2[x], r_temp[p_idx2[x]]);
			printf("j (d_idx2[%d]) = %d, m = %d\n", x, d_idx2[x], p_rank2[d_idx2[x]]);
			printf("q = %d, d_idx3[%d] = %d, r_temp = %d, p_idx3[%d] = %d, p_temp = %d\n", q, x, d_idx3[x], r_temp[d_idx3[x]], x, p_idx3[x], r_temp[p_idx3[x]]);
			printf("j (d_idx3[%d]) = %d, m = %d\n", x, d_idx3[x], p_rank3[d_idx3[x]]);
		}
*/
//		exit(0);
/*
		for(int i = 0; i < k; i++) {
			printf("d_idx[%d] = %d, p_idx[%d] = %d\n", i, d_idx[i], i, p_idx[i]);
		}
*/		
		double score = 0, best = 0;
		for(int i = 0; i < k; i++) {
			int j = d_idx[i]; // 実距離で順位 i のデータの idx，i = 0, 1, ... 
			int m = p_rank[j]; // 実距離で順位 i のデータの射影距離での順位（0, 1, ... )
//			printf("i = %d, m = %d\n", i, m);
			if(m < k) score += log((double)nd / (m + 1)) / (i + 1);
//			score += log((double)nd / (m + 1)) / (i + 1);
			best += log((double)nd / (i + 1)) / (i + 1);
		}
//		getchar();
		if(score > best) {
			printf("!!!score = %10.8lf, best = %10.8lf: nd = %d\n", score, best, nd);
			for(int i = 0; i < k; i++) {
				int j = d_idx[i]; // 実距離で順位 i のデータの idx，i = 0, 1, ... 
				int m = p_rank[j]; // 実距離で順位 i のデータの射影距離での順位（0, 1, ... )
				printf("i = %d, j = %d, m = %d, log = %10.8lf, log_best = %10.8lf\n", i , j, m, log((double)nd / (m + 1)) / (i + 1), log((double)nd / (i + 1)) / (i + 1));
			}
			getchar();
		}
		sum += score / best;
	}
	clock_gettime(CLOCK_METHOD, &tp_sc_2);
	time_for_score_by_ranking += e_time(&tp_sc_1, &tp_sc_2);
	return sum / nq;
}

#endif // EVAL_BY_RANK_SCORE

#endif // USE_AIR

#ifndef TERNARY_QUANTIZATION
void make_pivot_center_for_QBP(int dim, ftr_type quantized, ftr_type center, ftr_type med)
{
//  pivot = ピボット群
//  dim = 求める中心点を用いる次元（スケッチのビット番号）
//	center = データベースから乱択した点
//	med = 中央値
//	QBP と PQBP の両方に対応（SQBP でもQBP用を使用する）
//  NUM_PART = PQBP の部分空間数，1 のときは QBP
//  PQBPでは使用する部分（PART_START(dim) から PART_END(dim)）だけを量子化する
	for(int i = 0; i < FTR_DIM; i++) {
		if(i >= PART_START(dim) && i <= PART_END(dim)) {
			#ifdef QBP_BY_DOUBLE // 量子化せずに2倍したベクトルを用いる
			int v = center[i] * 2;
			if(v < -127) v = -127;
			if(v > 127) v = 127;
			quantized[i] = v;
			#else
			#if FTR_ELEMENT_IS_SIGNED
			quantized[i] = (center[i] < med[i]) ? FTR_MIN : FTR_MAX;
			#else
//			fprintf(stderr, "center[%d] = %u, med[%d] = %u\n", i, center[i], i, med[i]);
//			quantized[i] = (med[i] == 0 ? 0 : ((center[i] < med[i]) ? FTR_MIN : FTR_MAX));
			quantized[i] = (center[i] < med[i]) ? FTR_MIN : FTR_MAX;
//			fprintf(stderr, "center[%d] = %u, med[%d] = %u, quantized[%d] = %u\n", i, center[i], i, med[i], i, quantized[i]);
			#endif
			#endif
		} else {
			quantized[i] = 0; // 	未使用部分
		}
//		printf("dim = %d, i = %d, center = %d, med = %d, quantized = %d\n", dim, i, center[i], med[i], quantized[i]);
	}
//	getchar();
}
#else
void make_pivot_center_for_QBP(int dim, ftr_type quantized, ftr_type center, double ave[], double stdev[])
{
//  pivot = ピボット群
//  dim = 求める中心点を用いる次元（スケッチのビット番号）
//	center = データベースから乱択した点
//	med = 中央値
//	QBP と PQBP の両方に対応（SQBP でもQBP用を使用する）
//  NUM_PART = PQBP の部分空間数，1 のときは QBP
//  PQBPでは使用する部分（PART_START(dim) から PART_END(dim)）だけを量子化する
	for(int i = 0; i < FTR_DIM; i++) {
		if(i >= PART_START(dim) && i <= PART_END(dim)) {
			#ifdef QBP_BY_DOUBLE // 量子化せずに2倍したベクトルを用いる
			int v = center[i] * 2;
			if(v < -127) v = -127;
			if(v > 127) v = 127;
			quantized[i] = v;
			#else
			double tq = 0.01 * TERNARY_QUANTIZATION;
			if(center[i] < ave[i] - tq * stdev[i]) {
				quantized[i] = FTR_MIN;
			} else if(center[i] < ave[i] + tq * stdev[i]) {
				quantized[i] = (ftr_element_type)ave[i];
			} else {
				quantized[i] = FTR_MAX;
			}
			#endif
		} else {
			quantized[i] = 0; // 	未使用部分
		}
	}
}
#endif

void make_pivot_center_for_SQBP(pivot_type *pivot, int dim, ftr_type center, ftr_type med)
{
//  pivot = ピボット群
//  dim = 求める中心点を用いる次元（スケッチのビット番号）
//	center = データベースから乱択した点
//	med = 中央値
//	QBP と PQBP の両方に対応（SQBP でもQBP用を使用する）
//  NUM_PART = PQBP の部分空間数，1 のときは QBP
//  PQBPでは使用する部分（PART_START(dim) から PART_END(dim)）だけでなくすべてを量子化する
//  SQBPでは使用か未使用にかかわらずすべてを量子化し，used（使用次元表）とnum_used（使用次元数）を設定する．
	for(int i = 0; i < FTR_DIM; i++) {
		pivot->p[dim][i] = center[i] < med[i] ? FTR_MIN : FTR_MAX; // まず，使用しないところもすべて2量子化しておく
	}
	#ifdef PARTITION_TYPE_SQBP
		for(int j = 0; j < FTR_DIM; j++) pivot->used[dim][j] = j; // 使用する次元の表の初期化．使用次元の選択はこの表をshuffleしたりして行う．
		pivot->num_used[dim] = SELECT_DIM * 1.25 - random() % (int)(SELECT_DIM * 0.5); // SELECT_DIM を少しだけ揺らいだ個数にする
		if(pivot->num_used[dim] > FTR_DIM) {
			pivot->num_used[dim] = FTR_DIM;  // すべて使用
		} else {
			shuffle(pivot->used[dim], FTR_DIM, pivot->num_used[dim]); // 使用する次元を選ぶ
		}
	#endif
}

// ピボットの半径を求める．
// pivot 		= ピボット群
// dim 			= ピボットの次元番号（スケッチの何番目のビットかを表すもので，スケッチ幅 w ではない） 
//                PQBP のときに部分距離を求めるために使用する．
// sample 		= 半径計算のためのサンプル点
// 【方法】pivot->p[dim] と sample[0], ... , sample[sample->num_samples - 1] の距離の中央値を求める．
dist_type compute_rad(pivot_type *pivot, int dim, ftr_sample *sample)
{
	dist_type r;
	static dist_type *sample_dist = NULL;
	if(sample_dist == NULL) {
		sample_dist = malloc(sizeof(dist_type) * sample->num_samples);
	}
	static int *idx = NULL;
	if(idx == NULL) {
		idx = malloc(sizeof(int) * sample->num_samples);
	}

	for(int i = 0; i < sample->num_samples; i++) {
		#if defined(PARTITION_TYPE_PQBP)
		sample_dist[i] = PART_DISTANCE_PIVOT(sample->ftr[i], pivot->p[dim], PART_START(dim), PART_DIM(dim));
		#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
		def = 0;
//		printf("sub_dist_L2 is used. pivot->start = %d, num_j = %d\n", pivot->j_start[dim], pivot->num_j[dim]); getchar();
		sample_dist[i] = sub_dist_L2(sample->ftr[i], pivot, dim);
		#else
//		fprintf(stderr, "DISTANCE_PIVOT\n");
		sample_dist[i] = DISTANCE_PIVOT(sample->ftr[i], pivot->p[dim], FTR_DIM);
//		printf("sample_dist[%d], %d\n", i, sample_dist[i]);
		#endif
		idx[i] = i;
	}
	if(sample->num_samples >= 1000) {
		#ifdef _OPENMP
		int nt = omp_get_max_threads();
		#else
		int nt = 1;
		#endif
		r = get_threshold_k(idx, sample_dist, sample->num_samples, sample->num_samples / 2, nt);  // 半径計算(get_thresholdを用いて中央値を求めている)
//		r = get_threshold_k(idx, sample_dist, sample->num_samples, 3 * sample->num_samples / 9 + random() % (2 * sample->num_samples / 9), nt);  // 半径計算(中央値より少しずらしたものを半径にする)
	} else {
		insertion_sort(sample_dist, sample->num_samples); // 半径計算に使用するサンプル数が少ないときは insertion_sort を用いて中央値を計算する
		r = sample_dist[sample->num_samples / 2];
	}

	return r;
}

// ピボットの半径を求める．ただし，ほぼ半々の分割とは限らず，ある程度アンバランスな分割になるような半径を求める．
// pivot 		= ピボット群
// dim 			= ピボットの次元番号（スケッチの何番目のビットかを表すもので，スケッチ幅 w ではない） 
//                PQBP のときに部分距離を求めるために使用する．
// sample 		= 半径計算のためのサンプル点
// 【方法】pivot->p[dim] と sample[0], ... , sample[sample->num_samples - 1] から乱択した SAMPLE_NUM_UNBALANCED_RAD 個の点との距離の平均を求める．
// #ifdef USE_MED ==> 平均ではなく，中央値を用いる．
#ifndef SAMPLE_NUM_UNBALANCED_RAD
#define SAMPLE_NUM_UNBALANCED_RAD 10
#endif

#ifdef USE_MED
// 再サンプルの中央値を用いる．
dist_type compute_unbalanced_rad(pivot_type *pivot, int dim, ftr_sample *sample)
{
	dist_type r;
	static dist_type *sample_dist = NULL;
	static int *sample_idx = NULL;
	static int num_samples = 0;
	if(sample_dist == NULL || sample->num_samples > num_samples) {
		if(sample_dist != NULL) {
			free(sample_dist);
		}
		sample_dist = malloc(sizeof(dist_type) * sample->num_samples);
		num_samples = sample->num_samples;
		if(sample_idx != NULL) {
			free(sample_idx);
		}
		sample_idx = malloc(sizeof(int) * num_samples);
		for(int i = 0; i < num_samples; i++) {
			sample_idx[i] = i;
		}
	}

	shuffle(sample_idx, num_samples, SAMPLE_NUM_UNBALANCED_RAD);

	static int *idx = NULL;
	if(idx == NULL) {
		idx = malloc(sizeof(int) * SAMPLE_NUM_UNBALANCED_RAD);
	}

	for(int i = 0; i < SAMPLE_NUM_UNBALANCED_RAD; i++) {
		#ifdef USE_PD_SKETCH
		sample_dist[i] = dist_pivot_L2(sample->ftr[sample_idx[i]], pivot->p[dim], pivot->num_axis[dim], pivot->axis[dim]);
		#elif defined(PARTITION_TYPE_PQBP)
		sample_dist[i] = PART_DISTANCE_PIVOT(sample->ftr[sample_idx[i]], pivot->p[dim], PART_START(dim), PART_DIM(dim));
		#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
//		printf("sub_dist_L2 is used. pivot->start = %d, num_j = %d\n", pivot->j_start[dim], pivot->num_j[dim]); getchar();
		sample_dist[i] = sub_dist_L2(sample->ftr[sample_idx[i]], pivot, dim);
		#else
		sample_dist[i] = DISTANCE_PIVOT(sample->ftr[sample_idx[i]], pivot->p[dim], FTR_DIM);
		#endif
		idx[i] = i;
	}
	if(SAMPLE_NUM_UNBALANCED_RAD >= 1000) {
		#ifdef _OPENMP
		int nt = omp_get_max_threads();
		#else
		int nt = 1;
		#endif
		r = get_threshold_k(idx, sample_dist, SAMPLE_NUM_UNBALANCED_RAD, SAMPLE_NUM_UNBALANCED_RAD / 2, nt);  // 半径計算(get_thresholdを用いて中央値を求めている)
//		r = get_threshold_k(idx, sample_dist, sample->num_samples, 3 * sample->num_samples / 9 + random() % (2 * sample->num_samples / 9), nt);  // 半径計算(中央値より少しずらしたものを半径にする)
	} else {
		insertion_sort(sample_dist, SAMPLE_NUM_UNBALANCED_RAD); // 半径計算に使用するサンプル数が少ないときは insertion_sort を用いて中央値を計算する
		r = sample_dist[SAMPLE_NUM_UNBALANCED_RAD / 2];
	}

	return r;
}
#else
// 再サンプルの平均を用いる．
dist_type compute_unbalanced_rad(pivot_type *pivot, int dim, ftr_sample *sample)
{
	dist_type sample_dist;
	double sum;

	static int *idx = NULL;
	if(idx == NULL) {
		idx = malloc(sizeof(int) * sample->num_samples);
		for(int i = 0; i < sample->num_samples; i++) {
			idx[i] = i;
		}
	}

	shuffle(idx, sample->num_samples, SAMPLE_NUM_UNBALANCED_RAD);

	sum = 0;
	for(int i = 0; i < SAMPLE_NUM_UNBALANCED_RAD; i++) {
		#ifdef USE_PD_SKETCH
		sample_dist = dist_pivot_L2(sample->ftr[idx[i]], pivot->p[dim], pivot->num_axis[dim], pivot->axis[dim]);
		#elif defined(PARTITION_TYPE_PQBP)
		sample_dist = PART_DISTANCE_PIVOT(sample->ftr[idx[i]], pivot->p[dim], PART_START(dim), PART_DIM(dim));
		#elif defined(PARTITION_TYPE_SQBP) || defined(PARTITION_TYPE_CSQBP)
//		printf("sub_dist_L2 is used. pivot->start = %d, num_j = %d\n", pivot->j_start[dim], pivot->num_j[dim]); getchar();
		sample_dist = sub_dist_L2(sample->ftr[idx[i]], pivot, dim);
		#else
		sample_dist = DISTANCE_PIVOT(sample->ftr[idx[i]], pivot->p[dim], FTR_DIM);
		#endif
		sum += sample_dist;
	}

	return sum / SAMPLE_NUM_UNBALANCED_RAD;
}
#endif

void insert(int a[], int i)
{
	int j;
	int temp = a[i]; // a[i] を a[0], ... , a[i - 1] に挿入
	for (j = i; j > 0 && a[j-1] > temp; j--) {
		a[j] = a[j - 1];
	}
	a[j] = temp;
}

static int comp_int(const void *a, const void *b) {

	if(*(int *)a < *(int *)b)
		return -1;
	else if(*(int *)a == *(int *)b)
		return 0;
	else
		return 1;
	
}

//  n 個の整数（0, 1, ... , n - 1) から m 個を乱択するためのシャッフル
// 使い方：
// 1. 準備
//    n 個の整数（0, 1, ... , n - 1) が入った配列を用意する．（arrayとする）
// 2. shuffle(array, n, m)で array の要素をシャッフルする．
// 3. array[0], array[1], ... , array[m - 1] が求める整数
void shuffle(int a[], int n, int m)
{
	int i, r, t;
	if(n > m) {
		for(i = 0; i < m; i++) {
			//	a[0], ... , a[i], ... , a[r + i], ... , a[n - 1] 
			r = random() % (n - i); 
			t = a[i];
			a[i] = a[r + i];
			a[r + i] = t;
		}
	}
	qsort(a, m, sizeof(int), comp_int);
}

