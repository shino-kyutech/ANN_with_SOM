// v12: 直積分解をIncremental（各射影軸に割当てる特徴軸を1本から始めて，徐々に増やしていく）に行う．
// #define USE_PD ＋ #define USE_PD_INC
// まずは，LAION2Bの768次元に対する384-bit射影像（192次元2ビット量子化SMAP）をターゲットとする．
// 射影次元が特徴次元より小さいので，各射影軸に1本の特徴軸しか割当てないとすると，未使用の特徴軸が出てくるが，
// その中でも射影評価が高い軸の選び方を求める．768から192を選ぶ組合せは，膨大（1.2E186）である．
// 乱択した192本を初期状態とする．ピボットの中心は，1次元射影のときは，FTR_MINでもFTR_MAXでもほぼ同じ分割になるので，FTR_MINにしておく．
// ピボットの半径は，サンプルとの距離（射影次元のみの部分距離）の中央値を用いる（これは，少し揺らぎを持たせる方がよいかもしれない）
// Mic のumbalancedを参考にして再考する必要があるかもしれないが，当面は情報量最大（エントロピー最大）となる中央値による分割を用いる．
// 
// つぎからは，SMAP_DIM = 1 にして，作成済みのピボットを初期値として，使用する特徴軸を追加していく．
// ただし，初期値のピボットで使用していた特徴軸は削除しないで，それ以外の追加を試みる．
// 
// v12_0: まず，準備段階として，未使用の特徴軸がある段階での射影性能を調べてみる．Seedを変えて性能の様子を見てみる．
// 
// v11: 直積分解も含めてAIRで探索する．
// #define USE_PD
// #define USE_PD_2 // 割当て変更（AIRの状態近傍系）の flip, add, or remove の割合を現在割当てられている特徴軸数に応じて変化させる．
// #ifndef USE_PD_2 // 割当て変更（AIRの状態近傍系）を flip : add : remove = 1 : 1 : 1 の割合で行う．
// 【注意】これ以降は，実際の実装と異なるので，これを使用し続けるのであれば，記述を書き換えること．
// 直積分解（product decomposition）の表を用いる．
// ただし，特徴軸は一つの射影軸でのみ使用するものとし，各射影軸が用いる特徴軸数は均等とする．
//
// 射影軸に割り当てられている特徴軸はピボットに付随するものとして，ピボット構造体内で保持する．
/*
typedef struct {
	ftr_type  p[SMAP_DIM];	// BP, QBP の中心点
	#ifdef USE_PD
	int *axis[SMAP_DIM];
	int num_axis[SMAP_DIM];
	#endif
	partition_type type;				// 基礎分割関数（GHP = 0, BP = 1, QBP = 2, PQBP = 3, SQBP = 4）（定数は enum で定義されている）
} smap_pivot_type;
*/
// （例）FTR_DIM = 12, SMAP_NUM_PART = 4, SMAP_DIM = 4, smap_pivot_type *pv;
// 初期割当では，連続した特徴軸を均等に割り当てる．
// このときは，pv->num_axis[0] = pv->num_axis[1] = ... = pv->num_axis[3] = 3,
// pv->axis[0] = {0, 1, 2}, pv->axis[1] = {3, 4, 5}, ... , pv->axis[3] = {9, 10, 11} のようになる．
// SMAP_NUM_PART = 2 のように SMAP_DIM より分割数が少ないときは，初期割当では，同じ分割に複数の射影軸が対応する．
// この例では，num_axis[*] = FTR_DIM / SMAP_NUM_PART = 6 となり，
// axis[0] = axis[1] = {0, 1, ... , 5}, axis[2] = axis[3] = {6, 7, ... , 11} のようになる．
// このとき，特徴軸が複数の射影軸に割り当てられていることに注意．
//
// AIRを進めていくと，これらはシャッフルされていくので，たとえば，つぎのようになる．
// （不要？）p_dec = {1, 0, 2, 1, 0, 1, 0, 3, 2, 3, 2, 3}; // （飛び飛びの特徴軸が割り当てられる）
// このときは，used_axis[0] = {1, 4, 6}, ... , used_axis[3] = {7, 9, 11} のようになる．
// AIRにおける状態は，射影を決めるためのものであるので，直積分解情報とピボットからの組と考える（p_dec, used_axis, pivot） 
// v11での状態近傍は，射影軸の特徴軸数を均等にするために，異なる二つの射影軸 j_0, j_1 に対して，それぞれが使用している特徴軸 f_0, f_1　
// を交換（swap）したものとする．射影軸の組合せは SMAP_DIM * (SMAP_DIM - 1) / 2 通りで，特徴軸はそれぞれ FTR_DIM / SMAP_DIM ある．
// 状態の近傍の総数 = SMAP_DIM * (SMAP_DIM - 1) / 2 * (FTR_DIM / SMAP_DIM) ^ 2 = 4 * 3 / 2 * 3 * 3
// 実際には，交換する特徴軸に対して，ピボットの中心の座標値がMINとMAXの2通りあるので，遷移先の候補数は，4倍になる．
// 射影軸から2個を乱択し，それぞれの射影軸が使用している特徴軸の1個を乱択し，それらを交換する．
//
// j_0 = random() % SMAP_DIM;  k_0 = random() % NUM_AXIS; // (例) j_0 = 0, k_0 = 1 => used_axis[0] = {1, 4, 6} の 4 が選ばれている
// do { 
//    j_1 = random() & SMAP_DIM;
// } while(j_0 == j_1);
// k_1 = random() % NUM_AXIS;                               // (例) j_1 = 3, k_1 = 2 =>  used_axis[3] = {7, 9, 11} の 11 が選ばれている
// 
// 特徴軸 4 が射影軸 0 に，特徴軸 11 が射影軸 3 に割り当てられている．
// この割り当てを交換する．
// 
// （不要？）int f_0 = used_axix[j_0][k_0];               // 交換前に射影軸 j_0 に割り当てられていた特徴軸
// （不要？）int f_1 = used_axix[j_1][k_1];               // 交換前に射影軸 j_1 に割り当てられていた特徴軸
// （不要？）p_dec[f_0] = j_1; p_dec[f_1] = j_0;
// int t = used_axis[j_0][k_0];
// used_axis[j_0][k_0] = used_axis[j_1][k_1];
// used_axis[j_1][k_1] = t;
// pivot[j_i][used_axis[j_i][k_i]] = FTR_MIN or FTR_MAX;
// （案1）選んだ射影軸と特徴軸に対して，ピボットの中心をFTR_MIN or FTR_MAXで乱択し，現状態より高評価であれば遷移．
// #define RANDOM_CLIMB
// （案2）現状態と選んだ射影軸と特徴軸に対して，ピボットの中心をFTR_MIN or FTR_MAXとした4通りの状態のうち最高評価に遷移．
// #define STEEPEST_CLIMB
// 
// v10: AIRの全面見直し
// (a)  sketchのプログラムと同居できるようにする．
//      サブディレクトリ smap_only に置かなくても，他の sketch 用と同じディレクトリにおけるようにする．
//      解決すべき主な点は，射影次元を与えるためのマクロ名をsketchとsmapで別のものにする．（double-filtering用の検索プログラムでは解決済み）
// (a) 途中経過の評価が間違っている（と思われる）．
//      中間での評価が以上に低い．
//      終盤で遷移が起こっていない（num_acceptが増えない）のに評価が少しずつ上昇する．
//
// v9: すでに求めているピボットから始めてLSのみで改善する機能を追加．
//      改良機能を用いるとき：
//          INPUT_PIVOT_FILE に保存済みのピボットファイル（csv）を与える．
//          NUM_TRIAL_AIR を 0 にする．
//
// v8: NUM_TRIAL_LS (局所探索) に対応
// v6: TERNARY_QUANTIZATION と IGNORE_MED に対応
// v6: tiny_int を unsigned char で表現し，char2tiny を char (8-bit) 単位でビット列の詰め合わせを行うようにして，
// 8-bit 境界を跨いだ詰め合わせは行わず，端数がでても詰め合わせはせずに，右詰めにする．
// (ねらい：表関数を引くときにビット列操作を行わなくて済むようにする)
// マクロ TINY_IN_CHAR を定義してコンパイルすること．
// 
// v5: QUANTIZE_BIT = 3 に対応する．v4では，8の約数のみに対応していた．
// 射影距離計算のための表関数を8-bit単位以外にも対応するように変更．
// 例えば，QUANTIZE_BIT = 3 のときに，2個分まとめた6-bit単位，あるいは，3個分まとめた9-bit単位に対応するようにする．
// 何個まとめるかは，マクロ TABLE_UNIT で指定する．これまでのように，8の約数とするときは，TABLE_UNIT = 8 / QUANTIZE_BIT とする（指定不要） 
// ただし，QUANTIZE_BIT が 8 の約数でないときは，TABLE_UNIT を適切に指定した方がよい．
// 未指定のときは，8ビットに収まるものにしかならない．たとえば，QUANTIZE_BIT = 3 のときは，TABLE_UNIT は 2 となり，6ビット毎の表になる．
// TABLE_UNIT = 3 とすれば，9ビット用の表にできる．ただし，使用メモリが増えるので，速度が向上するかどうかは要検証．
// v4: qpsmap の圧縮表現を用いる．v3 までは，qpsmap の射影像は，各次元を 8-bit 整数で表現していた．
//      ビット列を圧縮すれば，qpsmap の大きさを小さくでき，メモリ局所性の向上が期待できる．
//      さらに，射影距離計算の表関数による高速化の効果の向上も期待できる．
//      まずは，圧縮表現と非圧縮表現の両方を比較して，圧縮表現を用いても射影距離計算が正しく計算できることを確認する．
//      その後で，速度向上があるかどうかを確認する．(速度向上は確認できた．特に，量子化が1-bitのときに高速化の効果は最大となる．8-bitにまとめるので最大で8倍近い)
// v3: v2 との違い: log * log スコアの計算において，質問からの実距離や射影距離で上位（SCORE_TOPで指定）のものを求める際に kNN_buffer を用いる．
//      kNN_buffer を用いても効果は確認できなかった．（当面，quick_select あるいは quick_select_answer を用いることにする）
// v2 では，quick_select_k を用いている．
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "parm.h"
#include "config.h"
#include "ftr.h"
#include "bit_op.h"
#include "e_time.h"
#include "sketch.h"
#include "quick.h"
#include "pivot_selection.h"
#include "smap.h"

#ifndef SMAP_DIM
#define SMAP_DIM 12
#endif

#ifndef P_DISTANCE
#define P_DISTANCE projected_dist_L1
#endif

// work space for find_qpsmap_by_AIR
typedef struct {
    smap_pivot_type *pivot;
    #if defined(USE_PD_INC) && defined(INPUT_PIVOT_FILE)
    int fixed_num_axis[SMAP_DIM];
    #endif
    struct_dataset *ds_sample, *ds_query, *ds_sample_QBP; // サンプルのデータセット（データ用，質問用，QBPの種用）
    dist_type **real_distance; // real_distance[q][i] = DISTANCE(query[q], data[i])
    dist_type **projected_distance; // projected_distance[q][i] = projected_dist_L1(query[q], data[i])
    #ifdef SCORE_TOP
    int **nn; // nn[q][k] = i <=> データ i が質問 q の第 k 近傍（ただし，k = 0, 1, ... , SCORE_TOP - 1;
    int (*nn0)[SCORE_TOP]; // nn[q][k] = i <=> データ i が質問 q の第 k 近傍（ただし，k = 0, 1, ... , SCORE_TOP - 1;
    // nn: 全体評価用，nn0: 再サンプル評価用
    int nn_resample; // nn0 が再サンプルに対して計算済みかどうか（計算済み => 1, 未計算 => 0）
    #endif
    #ifdef USE_LOG_LOG_SCORE_KNN_BUFFER
	kNN_buffer *b_pool[NUM_THREADS], *top_k;
	dist_type k_nearest[NUM_THREADS], top_k_nearest;
    #endif
    ftr_type med; // median of ds_sample
    #ifdef TERNARY_QUANTIZATION
    double *ave, *stdev; // ave and stdev of ds_sample
    #endif
    unsigned int *q_idx; // index of query for shuffle
    unsigned int *d_idx; // index of data for shuffle
    unsigned char *resampled;  // resampled[i] = "if data[i] is included in resampled data"
    int num_resampled_data, num_resampled_queries;
//    smap_type *projected_data, *projected_query;
    smap_type *projected_query; // データの射影像は量子化したもののみ使用
    unsigned char (*quantized_projected_data)[SMAP_DIM];
    int range;
    double slice[SMAP_DIM], offset[SMAP_DIM];
    unsigned int (*table)[SMAP_DIM][1 << QUANTIZE_BIT];  // 非圧縮表現のデータの射影距離計算のための表．
                                                        // ただし，データの量子化射影像を圧縮表現する場合でも，差分計算のためにこの表が必要．
    // データの圧縮表現の qpsmap とそのための表関数（QUANTIZE_BIT = 1, 2, 4 のときのみ．8の約数でない場合は未対応）
    // SMAP_DIM が 8 / QUANTIZE_BIT で割り切れないときは，未対応
    #ifndef TINY_IN_CHAR
    tiny_int (*packed_qpsmap_data)[(SMAP_DIM * QUANTIZE_BIT + 31) / 32]; // 量子化射影像はデータのみ．質問は量子化していない射影像だけを使用する．
    #else
    #ifdef TABLE_UNIT
    tiny_int (*packed_qpsmap_data)[(SMAP_DIM + TABLE_UNIT - 1) / TABLE_UNIT]; // char単位でビット列を詰め合わせる．
    #else
    tiny_int (*packed_qpsmap_data)[(SMAP_DIM + (8 / QUANTIZE_BIT) - 1) / (8 / QUANTIZE_BIT)]; // char単位でビット列を詰め合わせる．
    #endif
    #endif

//  unsigned int (*table_for_packed)[(SMAP_DIM + TABLE_UNIT - 1) / TABLE_UNIT][1 << (QUANTIZE_BIT * TABLE_UNIT)]; // qpsmapと質問の射影距離のための表関数
    #if !defined(UMPACKED_SMAP) && !defined(USE_TABLE_FOR_UMPACKED)
        #ifdef QUANTIZE_MIXED_MOD3
        #ifdef USE_PACKED_6BIT
        unsigned int (*table_for_packed)[44][64]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
        #else
        unsigned int (*table_for_packed)[(SMAP_DIM + 2) / 3][256]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
        #endif
        #elif defined(USE_PACKED_3BIT) || defined(USE_PACKED_6BIT)
        unsigned int (*table_for_packed)[(SMAP_DIM * QUANTIZE_BIT + QUANTIZE_BIT * TABLE_UNIT - 1)/ (QUANTIZE_BIT * TABLE_UNIT)][1 << QUANTIZE_BIT * TABLE_UNIT]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
        #elif defined(TINY_IN_CHAR) && defined(TABLE_UNIT)
        unsigned int (*table_for_packed)[(SMAP_DIM + TABLE_UNIT - 1) / TABLE_UNIT][1 << QUANTIZE_BIT * TABLE_UNIT]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
        #else
        unsigned int (*table_for_packed)[SMAP_DIM * QUANTIZE_BIT / 8][256]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
        #endif
    #endif

} struct_work_for_qpsmap;

double time_for_real_distance_calc = 0;

// #define CHECK_MALLOC

struct_work_for_qpsmap *new_work(void) {
    struct_work_for_qpsmap *work = (struct_work_for_qpsmap *)MALLOC(sizeof(struct_work_for_qpsmap));
	char *sample_dataset 	= SAMPLE_DATASET;
	char *query_file 		= QUERY_FILE;
	char *sample_dataset_QBP = SAMPLE_DS_QBP;
	fprintf(stderr, "SEED = %d\n", SEED);
	srandom(SEED);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

	work->ds_sample = read_dataset_n(1, &sample_dataset);
	int num_data = work->ds_sample->num_data;
	fprintf(stderr, "read sample dataset OK, num_data = %d\n", num_data);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    work->ds_sample_QBP = read_dataset_n(1, &sample_dataset_QBP);
	fprintf(stderr, "read sample dataset for QBP OK, num_data = %d\n", work->ds_sample_QBP->num_data);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

	work->med = get_median(work->ds_sample_QBP);
	#ifdef TERNARY_QUANTIZATION
	get_ave_stdev(work->ds_sample_QBP, &(work->ave), &(work->stdev));
//    for(int j = 0; j < FTR_DIM; j++) {
//        fprintf(stderr, "%d, %lf, %lf\n", j, work->ave[j], work->stdev[j]);
//    }
//    getchar();
	#endif

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    #if defined(PARTITION_TYPE_PQBP) || defined(PARTITION_TYPE_QBP)
        #ifdef PARTITION_TYPE_PQBP
        work->pivot = new_smap_pivot(PQBP); // PSMAPではPQBPを流用する（半径は無視する）
        #else
        work->pivot = new_smap_pivot(QBP);
        #endif
        #ifdef INPUT_PIVOT_FILE
            read_smap_pivot(INPUT_PIVOT_FILE, work->pivot); // すでに求めていたピボットを初期値として使用する．
            fprintf(stderr, "Read pivot from %s OK\n", INPUT_PIVOT_FILE);

            #ifdef USE_PD_INC
            for(int dim = 0; dim < SMAP_DIM; dim++) {
                work->fixed_num_axis[dim] = work->pivot->num_axis[dim];
//              fprintf(stderr, "fixed_num_axis[%d] = %d\n", dim, work->fixed_num_axis[dim]);
            }
            #endif

        #else
            #ifdef TERNARY_QUANTIZATION
            select_random_pivot_for_psmap(work->pivot, work->ave, work->stdev, work->ds_sample_QBP);
            #else
            select_random_pivot_for_psmap(work->pivot, work->med, work->ds_sample_QBP);
            #endif
        #endif
/*
        for(int i = 0; i < SMAP_DIM; i++) {
            printf("pivot[%d], ", i);
            for(int j = 0; j < FTR_DIM; j++) {
                printf("%4d,", work->pivot->p[i][j]);
            }
            printf("\n");
        }
        exit(0); getchar();
*/
    #elif defined(PARTITION_TYPE_CSQBP)
        work->pivot = new_smap_pivot(CSQBP); // PSMAPではPQBPを流用する（半径は無視する）
        select_random_pivot_for_psmap(work->pivot, work->med, work->ds_sample_QBP);
        #ifndef CS_SMAP_NUM_PART
        #define CS_SMAP_NUM_PART (SMAP_DIM / CS_PART_DIM) // CSQBP の部分空間の個数
        #define CS_PART_SKIP (FTR_DIM / CS_SMAP_NUM_PART)// CSQBP の部分空間の開始次元の間隔
        #endif
        int dim = 0;
        for(int pn = 0; pn < CS_SMAP_NUM_PART; pn++) {
            for(int pj = 0; pj < CS_PART_DIM; pj++) {
                work->pivot->j_start[dim] = pn * CS_PART_SKIP;
                work->pivot->num_j[dim] = CS_PART_FTR_DIM;
                dim++;
            }
        }
    #endif
	fprintf(stderr, "set random pivot or read pivot OK.\n");

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    work->ds_query = read_dataset_n(1, &query_file);
	int num_queries = work->ds_query->num_data;
	fprintf(stderr, "read query OK, num_queries = %d\n", num_queries);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    work->real_distance = MALLOC(sizeof(dist_type *) * num_queries);
    work->projected_distance = MALLOC(sizeof(dist_type *) * num_queries);
    for(int q = 0; q < num_queries; q++) {
        work->real_distance[q] = MALLOC(sizeof(dist_type) * num_data);
        work->projected_distance[q] = MALLOC(sizeof(dist_type) * num_data);
    }
	fprintf(stderr, "malloc real and projected distance OK, num_data = %d\n", num_data);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    #ifdef _OPENMP
	#pragma omp parallel for
    #endif
    for(int q = 0; q < num_queries; q++) {
        for(int i = 0; i < num_data; i++) {
            work->real_distance[q][i] = real_dist_L2(work->ds_query->ftr_id[q].ftr, work->ds_sample->ftr_id[i].ftr);
        }
    }
	fprintf(stderr, "compute real distance OK, numqueries = %d, num_data = %d\n", num_queries, num_data);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    #ifdef SCORE_TOP
    work->nn = MALLOC(sizeof(int *) * num_queries);
    work->nn0 = MALLOC(sizeof(int (*)[SCORE_TOP]) * num_queries * SCORE_TOP);
    for(int q = 0; q < num_queries; q++) {
        work->nn[q] = MALLOC(sizeof(int) * num_data);
        for(int i = 0; i < num_data; i++) {
            work->nn[q][i] = i;
        }
        quick_select_k(work->nn[q], work->real_distance[q], 0, num_data - 1, SCORE_TOP);
        quick_sort(work->nn[q], work->real_distance[q], 0, SCORE_TOP - 1);
    }
    fprintf(stderr, "prepare nn for all queries OK. SCORE_TOP = %d\n", SCORE_TOP);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    #endif

    #ifdef USE_LOG_LOG_SCORE_KNN_BUFFER
	for(int t = 0; t < NUM_THREADS; t++) {
		if((work->b_pool[t] = new_kNN_buffer(SCORE_TOP)) == NULL) {
			fprintf(stderr, "cannot allocate new kNN buffer\n");
			exit(0);
		}
		work->k_nearest[t] = make_empty_kNN_buffer(work->b_pool[t]);
        work->top_k = new_kNN_buffer(SCORE_TOP);
        work->top_k_nearest = make_empty_kNN_buffer(work->top_k);
	}
    fprintf(stderr, "prepare kNN_buffer OK. NUM_THREADS = %d\n", NUM_THREADS);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    #endif

	clock_gettime(CLOCK_METHOD, &tp2);
	time_for_real_distance_calc += e_time(&tp1, &tp2);
	fprintf(stderr, "compute nn for queries OK: time = %10.4lf\n", time_for_real_distance_calc);

    work->quantized_projected_data = MALLOC(sizeof(unsigned char) * SMAP_DIM * num_data);
	fprintf(stderr, "malloc quantized_projected_data OK.\n");

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    #ifndef TINY_IN_CHAR
    work->packed_qpsmap_data = MALLOC(sizeof(int) * ((SMAP_DIM * QUANTIZE_BIT + 31) / 32) * num_data);
    #else
    #ifdef TABLE_UNIT
    work->packed_qpsmap_data = MALLOC(sizeof(char) * ((SMAP_DIM + TABLE_UNIT - 1) / TABLE_UNIT) * num_data);
    #else
    work->packed_qpsmap_data = MALLOC(sizeof(char) * ((SMAP_DIM + (8 / QUANTIZE_BIT) - 1) / (8 / QUANTIZE_BIT)) * num_data);
    #endif
    #endif
	fprintf(stderr, "malloc packed quantized_projected_data OK.\n");

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    work->projected_query = MALLOC(sizeof(smap_type) * num_queries);
    for(int q = 0; q < num_queries; q++) {
        work->projected_query[q] = MALLOC(sizeof(smap_element_type) * SMAP_DIM);
    }
	fprintf(stderr, "malloc projected_query OK.\n");

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    // 再サンプリングのためにshuffle用のインデックスを用意する．
    work->q_idx = MALLOC(sizeof(unsigned int) * num_queries);
    for(int q = 0; q < num_queries; q++) work->q_idx[q] = q;
	fprintf(stderr, "initiallize q_idx OK. num_queries = %d\n", num_queries);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    work->d_idx = MALLOC(sizeof(unsigned int) * num_data);
    for(int i = 0; i < num_data; i++) work->d_idx[i] = i;
	fprintf(stderr, "initiallize d_idx OK. num_data = %d\n", num_data);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    // データが前回の再サンプリングに含まれているかどうか
    work->resampled = MALLOC(sizeof(unsigned int) * num_data);
    for(int i = 0; i < num_data; i++) {
        work->resampled[i] = 0;
    }
	fprintf(stderr, "malloc resampled OK. num_data = %d\n", num_data);

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    // 初期のピボットで質問を射影する．
    for(int q = 0; q < num_queries; q++) {
        psmap(work->projected_query[q], work->ds_query->ftr_id[q].ftr, work->pivot);
    }

    // 量子化のための部分距離の事前調査（各射影次元の平均，標準偏差，量子化の刻み幅）を行う．
    // ※ compute_parmeters_for_qpsmapを用いるようにした方がよいかも
    work->range = 1 << QUANTIZE_BIT; 
    for(int j = 0; j < SMAP_DIM; j++) {
        double sum = 0, sum2 = 0;
        double ave, stdev;
        for(int q = 0; q < num_queries; q++) {
            smap_element_type x = work->projected_query[q][j];
            sum += x;
            sum2 += x * x;
        }
        ave = sum / num_queries;
        stdev = sqrt(sum2 / num_queries - ave * ave);
        #ifndef QUANTIZE_MIXED
        work->slice[j] = stdev * 2 * QUANTIZE_RANGE / work->range;
        #else
        work->slice[j] = stdev * 2 * QUANTIZE_RANGE / (j % 2 == 0 ? 4 : work->range);
        #endif
        work->offset[j] = ave - QUANTIZE_RANGE * stdev;
        if(j == 0) {
            fprintf(stderr, "dim = %d, ave = %.2lf, stdev = %.2lf, slice = %.2lf, offset = %.2lf\n", j, ave, stdev, work->slice[j], work->offset[j]);
        }
    }

    fprintf(stderr, "malloc for table: work->range = %d ", work->range);
    work->table = MALLOC(sizeof(int) * SMAP_DIM * num_queries * work->range);
    fprintf(stderr, "OK\n");
    for(int q = 0; q < num_queries; q++) {
        make_table_for_query(work->projected_query[q], work->table[q], work->offset, work->slice);
    }

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    fprintf(stderr, "QUANTIZE_BIT = %d, TABLE_UNIT = %d, size of table for packed = %d\n", QUANTIZE_BIT, TABLE_UNIT, SMAP_DIM / TABLE_UNIT * (1 << (QUANTIZE_BIT * TABLE_UNIT)));
    fprintf(stderr, "malloc for table for packed ");
//    work->table_for_packed = MALLOC(sizeof(int) * SMAP_DIM * num_queries / TABLE_UNIT * (1 << (QUANTIZE_BIT * TABLE_UNIT)));
    work->table_for_packed = MALLOC(sizeof(int) * num_queries * ((SMAP_DIM + TABLE_UNIT - 1) / TABLE_UNIT) * (1 << (QUANTIZE_BIT * TABLE_UNIT)));
    fprintf(stderr, "OK\n");
    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif
    for(int q = 0; q < num_queries; q++) {
//        fprintf(stderr, "make table for packed data: q = %d", q);
        make_table_for_packed_data(work->table[q], work->table_for_packed[q], work->offset, work->slice);
//        fprintf(stderr, "OK\n");
    }

    #ifdef CHECK_MALLOC
	use_system("VmSize"); getchar();
    #endif

    fprintf(stderr, "make quantized images of data using initial pivots ... ");
    #ifdef _OPENMP
	#pragma omp parallel for
    #endif
    for(int i = 0; i < num_data; i++) {
        q_uchar_psmap(work->quantized_projected_data[i], work->ds_sample->ftr_id[i].ftr, work->pivot, work->offset, work->slice);
    }
    fprintf(stderr, "OK\n");

    fprintf(stderr, "make packed quantized images of data ... ");
    #ifdef _OPENMP
	#pragma omp parallel for
    #endif
    for(int i = 0; i < num_data; i++) {
        char2tiny(work->quantized_projected_data[i], work->packed_qpsmap_data[i], SMAP_DIM, QUANTIZE_BIT);
    }
    fprintf(stderr, "OK\n");

    printf("QUANTIZE_BIT = %d, TABLE_UNIT = %d\n", QUANTIZE_BIT, TABLE_UNIT);

    for(int q = 0; q < 10; q++) {
        for(int i = 0; i < 10; i++) {
            dist_type d1 = projected_dist_table(work->table[q], work->quantized_projected_data[i]);
            dist_type d2 = projected_dist_packed_table(work->table_for_packed[q], work->packed_qpsmap_data[i]);

            if(d1 != d2) {
                fprintf(stderr, "p_dist[%d][%d] confliction!, d1 = %u, d2 = %u\n", q, i, d1, d2);
                unsigned char *a = work->quantized_projected_data[i], *b = work->packed_qpsmap_data[i];
                for(int x = 0; x < 6; x++) {
                    printf("qpsmap[%d] = %d, ", x, a[x]);
                }
                printf("\n");
                for(int x = 0; x < 6; x++) {
                    printf("packed_qpsmap[%d] = ", x); print_bin_w(b[x], 8); printf(", ");
                }
                printf("\n");
                dist_type dd1 = 0, dd2 = 0;
                for(int x = 0; x < SMAP_DIM; x++) {
                    printf("table[%d][%d][%d] = %u\n", q, x, a[x], work->table[q][x][a[x]]);
                    dd1 += work->table[q][x][a[x]];
                }
                for(int x = 0; x < (SMAP_DIM + TABLE_UNIT - 1) / TABLE_UNIT; x++) {
                    printf("p_table[%d][%d][%d] = %u\n", q, x, b[x], work->table_for_packed[q][x][b[x]]);
                    dd2 += work->table_for_packed[q][x][b[x]];
                }
                fprintf(stderr, "d1 = %u, d2 = %u, dd1 = %u, dd2 = %u\n", d1, d2, dd1, dd2);
                exit(0);
            }

        }
    }
    fprintf(stderr, "no error in projected distance using table and table for packed\n");

    return work;
}

double time_for_resampling = 0;
// データ，質問を再サンプリングする．
// それぞれのインデックスd_idx，q_idxをshuffleして，再サンプリングに選ぶもののインデックスを求める．
// 再サンプルに対するデータや質問の射影像を求めておく．
// つぎの再標本までは，pivotの変更に関係する部分のみ再計算する．
// 質問については，量子化射影像間の射影距離計算のための表関数を用意しておく．
// データの射影像については，量子化したものを求めておく．
// 再サンプルのための近傍解 nn0 の計算は，evaluateで行う．ここでは，未計算であることをセットするのみ．
void resample_data_and_query(struct_work_for_qpsmap *work)
{
	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    shuffle((int *)work->q_idx, work->ds_query->num_data, work->num_resampled_queries);
    #ifdef SCORE_TOP
    work->nn_resample = 0; // nn0 は未計算．再サンプル直後の eval で計算する．
    #endif
    shuffle((int *)work->d_idx, work->ds_sample->num_data, work->num_resampled_data);
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for(int i = 0; i < work->num_resampled_data; i++) {
        int j = work->d_idx[i];
        if(work->resampled[j]) {
            continue; // 直前の再サンプリングに含まれているので射影像は計算済み
        }
        q_uchar_psmap(work->quantized_projected_data[j], work->ds_sample->ftr_id[j].ftr, work->pivot, work->offset, work->slice);
        char2tiny(work->quantized_projected_data[j], work->packed_qpsmap_data[j], SMAP_DIM, QUANTIZE_BIT);
    }

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for(int i = 0; i < work->ds_sample->num_data; i++) {
        work->resampled[i] = 0;
    }
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for(int i = 0; i < work->num_resampled_data; i++) {
        work->resampled[work->d_idx[i]] = 1;
    }

	clock_gettime(CLOCK_METHOD, &tp2);
	time_for_resampling += e_time(&tp1, &tp2);
}

double time_for_modify = 0;

// データ，質問の再サンプリングのpivotの変更次元部分の射影像を変更する．
void modify_projected_data_and_query(struct_work_for_qpsmap *work, int dim)
{
	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    // qpsmap では，質問データを量子化パラメータ（slice, offset）を求めるサンプルとしても使用するので，再サンプリングだけでなく全体を変更する．
    // 量子化パラメータについては，初期ピボットで求めたものを用いるようにしてみる．ここでは，更新しない．

    double sum = 0, sum2 = 0;
    double ave, stdev;
    int num_queries = work->ds_query->num_data;
    #ifdef _OPENMP
    #pragma omp parallel for reduction (+: sum, sum2)
    #endif
    for(int q = 0; q < num_queries; q++) {
        work->projected_query[q][dim] = psmap_dim(dim, work->ds_query->ftr_id[q].ftr, work->pivot);
        smap_element_type x = work->projected_query[q][dim];
        sum += x;
        sum2 += x * x;
    }
    ave = sum / num_queries;
    stdev = sqrt(sum2 / num_queries - ave * ave);
    #ifndef QUANTIZE_MIXED
    work->slice[dim] = stdev * 2 * QUANTIZE_RANGE / work->range;
    #else
    work->slice[dim] = stdev * 2 * QUANTIZE_RANGE / (dim % 2 == 0 ? 4 : work->range);
    #endif
    work->offset[dim] = ave - QUANTIZE_RANGE * stdev;

//    fprintf(stderr, "modify projected_query, table, and p_table ... ");

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for(int q = 0; q < work->ds_query->num_data; q++) {
        work->projected_query[q][dim] = psmap_dim(dim, work->ds_query->ftr_id[q].ftr, work->pivot);
        #ifndef QUANTIZE_MIXED
        for(int k = 0; k < work->range; k++) 
        #else
        for(int k = 0; k < (dim % 2 == 0 ? 4 : work->range); k++) 
        #endif
        {
            // 射影距離計算のための表関数 work->table[q][dim][k] を更新する．
            int prev = work->table[q][dim][k]; // 更新前の値
            #ifdef PLUS_HALF
            int next = pow(abs(work->projected_query[q][dim] - ((k + PLUS_HALF) * work->slice[dim] + work->offset[dim])), 2); 
            #else
            int next = pow(abs(work->projected_query[q][dim] - (k * work->slice[dim] + work->offset[dim])), 2); 
            #endif
            work->table[q][dim][k] = next; // 更新後の値

            // この変更により影響を受ける圧縮表現射影データと質問の距離を計算するための p_table (work->table_for_packed[q]) を変更する．
            int jj = dim / TABLE_UNIT; // table[dim][k] を加えるのは p_table[jj]
            // dim は TABLE_UNIT 個ずつまとめたときの jj-番目（0 から数える）のグループに属する．
            int jl = dim % TABLE_UNIT;
            int nu = ((jj + 1) * TABLE_UNIT) > SMAP_DIM ? SMAP_DIM - jj * TABLE_UNIT : TABLE_UNIT;
            // dim が属するグループに射影次元がいくつ属しているか，端数でないときは TABLE_UNIT
            int jr = nu - 1 - jl;
            // dim はグループ内で，左から数えて jl 番目（0 から数える），右から数えて jr 番目．
            int mask = ((1 << QUANTIZE_BIT) - 1) << (jr * QUANTIZE_BIT);
            // mask = 0.0 0.0 ... 1.1 ... // QUANTIZE-bit 整数を並べて，左から jr 番目が all-1，それ以外は 0
            // QUANTIZE-bit を詰め合わせた整数 kk から，右から jr 番目の整数を取り出すには，
            // kk と mask の & を取り，それを jr * QUANTIZE ビット右シフトすればよい
            for(int kk = 0; kk < (1 << (QUANTIZE_BIT * TABLE_UNIT)); kk++) {
                if(((kk & mask) >> (jr * QUANTIZE_BIT)) == k) {
                    work->table_for_packed[q][jj][kk] = work->table_for_packed[q][jj][kk] - prev + next;
                }
            }

//            make_table_for_packed_data(work->table[q], work->table_for_packed[q], work->offset, work->slice);
//          for(int b = 0; b < (SMAP_DIM + TABLE_UNIT - 1) / TABLE_UNIT; b++) {
//              for(int c = 0; c < 1 << QUANTIZE_BIT * TABLE_UNIT; c++) {
//                  if(work->table_for_packed[q][b][c] != temp_table_for_packed[b][c]) {
//                      fprintf(stderr, "modification error: q = %d, b = %d, c = %d\n", q , b, c);
//                      getchar();
//                  }
//              }
//          }
//          fprintf(stderr, "modification OK: q = %d\n", q);
//          getchar();
        }
    }

//    fprintf(stderr, "OK\n");

//    fprintf(stderr, "modify quantized_projected_data and packed_data ... ");

    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for(int i = 0; i < work->num_resampled_data; i++) {
        int j = work->d_idx[i];
//        if(j > work->ds_sample->num_data) {
//            fprintf(stderr, "d_idx error: d_idx[%d] = %d, num_data = %d\n", i, j, work->ds_sample->num_data);
//            getchar();
//        }
        work->quantized_projected_data[j][dim] = q_psmap_dim(dim, work->ds_sample->ftr_id[j].ftr, work->pivot, work->offset[dim], work->slice[dim]);
        modify_tiny_int(work->packed_qpsmap_data[j], dim, QUANTIZE_BIT, work->quantized_projected_data[j][dim]);
//      char2tiny(work->quantized_projected_data[j], work->packed_qpsmap_data[j], SMAP_DIM, QUANTIZE_BIT);
    }

//    fprintf(stderr, "OK\n");

	clock_gettime(CLOCK_METHOD, &tp2);
	time_for_modify += e_time(&tp1, &tp2);
}

double time_for_evalutation = 0;

double time_for_computing_projected_distance = 0;

// 質問とデータ間の実距離と射影距離の相関係数を計算する（mode = 0: 再サンプルされた質問とデータのみ，mode = 1: 全質問と全データ）
double correlation_of_real_and_projected_distance(struct_work_for_qpsmap *work, int mode)
{
	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    int nq, nd;
    double sa = 0, sa2 = 0, ava, va;
    double sb = 0, sb2 = 0, avb, vb;
    double correl;

    dist_type **r_dist = work->real_distance, **p_dist = work->projected_distance;
    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        double n = (double) nq * nd;
        unsigned int *q_idx = work->q_idx, *d_idx = work->d_idx;
        
        // 実距離の平均avaと分散vaを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: sa, sa2) schedule(static)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dist_type di = r_dist[q_idx[q]][d_idx[i]];
                sa += di;
                sa2 += (double) di * di;
            }
        }
        ava = sa / n;               // 実距離の平均
        va = sa2 / n - ava * ava;   // 実距離の分散

        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: sb, sb2) schedule(static)
        #endif
        for(int i = 0; i < nd; i++) {
            int ii = work->d_idx[i];
            for(int q = 0; q < nq; q++) {
                int qq = work->q_idx[q];
                dist_type pr = sqrt(projected_dist_table(work->table[qq], work->quantized_projected_data[ii]));
                p_dist[qq][ii] = pr;
                sb += pr;
                sb2 += (double) pr * pr;
            }
        }
        avb = sb / n;               // 射影距離の平均
        vb = sb2 / n - avb * avb;   // 射影距離の分散

        double cov = 0;
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: cov) schedule(static)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dist_type di = r_dist[q_idx[q]][d_idx[i]];
                dist_type pr = p_dist[q_idx[q]][d_idx[i]];
                cov += (di - ava) * (pr - avb);
            }
        }
        cov = cov / n;              // 実距離と射影距離の共分散
        correl = cov / sqrt(va * vb); // 相関係数
    } else { // mode = 1 -> すべての質問とデータに対して求める
        nq = work->ds_query->num_data; nd = work->ds_sample->num_data;
        double n = (double) nq * nd;

        // 質問の射影像をすべて求める．（質問の射影像は，ピボットを変更するたびに更新するので，ここでは不要）

        // データの量子化射影像をすべて求める．
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int i = 0; i < nd; i++) {
            if(work->resampled[i]) continue;
            q_uchar_psmap(work->quantized_projected_data[i], work->ds_sample->ftr_id[i].ftr, work->pivot, work->offset, work->slice);
        }
        
        // 実距離の平均avaと分散vaを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: sa, sa2) schedule(static)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dist_type di = r_dist[q][i];
                sa += di;
                sa2 += (double) di * di;
            }
        }
        ava = sa / n;               // 実距離の平均
        va = sa2 / n - ava * ava;   // 実距離の分散

        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: sb, sb2) schedule(static)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dist_type pr = sqrt(projected_dist_table(work->table[q], work->quantized_projected_data[i]));
                p_dist[q][i] = pr;
                sb += pr;
                sb2 += (double) pr * pr;
            }
        }
        avb = sb / n;               // 射影距離の平均
        vb = sb2 / n - avb * avb;   // 射影距離の分散

        double cov = 0;
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: cov) schedule(static)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                double di = r_dist[q][i];
                double pr = p_dist[q][i];
                cov += (di - ava) * (pr - avb);
            }
        }
        cov = cov / n;              // 実距離と射影距離の共分散
        correl = cov / sqrt(va * vb); // 相関係数
    }

    clock_gettime(CLOCK_METHOD, &tp2);
    time_for_evalutation += e_time(&tp1, &tp2);

    return correl;
}

#ifndef EVAL_PIVOT
// #define EVAL_PIVOT correlation_of_real_and_projected_distance
#define EVAL_PIVOT log_score_nn
#endif

#ifdef USE_LOG_SCORE
// 質問の最近傍が射影距離で何番目になるかを用いたスコアによってピボットを評価する（mode = 0: 再サンプルされた質問とデータのみ，mode = 1: 全質問と全データ）
double log_score_nn(struct_work_for_qpsmap *work, int mode)
{
    static int first = 1;
    if(first) {
        printf("log_score_nn (1): USE_LOG_SCORE\n");
        first = 0;
    }

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    int nq, nd;
    double score = 0.0;

    dist_type **r_dist = work->real_distance, **p_dist = work->projected_distance;
    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        unsigned int *q_idx = work->q_idx, *d_idx = work->d_idx;
        
        // 質問の実距離での最近傍を求める
        unsigned int nn[nq];
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int q = 0; q < nq; q++) {
            nn[q] = 0;
            dist_type d_nn = r_dist[q_idx[q]][d_idx[nn[q]]];
            for(int i = 1; i < nd; i++) {
                dist_type di = r_dist[q_idx[q]][d_idx[i]];
                if(di < d_nn) {
                    nn[q] = i;
                    d_nn = di;
                }
            }
        }

        // 質問とデータの射影距離を求める
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int i = 0; i < nd; i++) {
            int ii = work->d_idx[i];
            for(int q = 0; q < nq; q++) {
                int qq = work->q_idx[q];
                dist_type pr = sqrt(projected_dist_table(work->table[qq], work->quantized_projected_data[ii]));
                p_dist[qq][ii] = pr;
            }
        }

        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score) schedule(static)
        #endif
        for(int q = 0; q < nq; q++) {
            unsigned int n_low = 0; // 最近傍の射影距離より小さい射影距離のデータ数
            unsigned int n_eq = 0; // 最近傍の射影距離と等しい射影距離のデータ数
            dist_type pr_nn = p_dist[q_idx[q]][d_idx[nn[q]]]; // 最近傍の射影距離
            for(int i = 0; i < nd; i++) {
                dist_type pr = p_dist[q_idx[q]][d_idx[i]];
                if(pr < pr_nn) {
                    n_low++;
                } else if(pr == pr_nn) {
                    n_eq++;
                }
            }
            unsigned int p_rank = n_low + (n_eq + 1) / 2;
            score += log(nd / p_rank);
        }
        score /= nq;
    } else { // mode = 1 -> すべての質問とデータに対して求める
        nq = work->ds_query->num_data; nd = work->ds_sample->num_data;

        // データの量子化射影像をすべて求める．
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int i = 0; i < nd; i++) {
            if(work->resampled[i]) continue;
            q_uchar_psmap(work->quantized_projected_data[i], work->ds_sample->ftr_id[i].ftr, work->pivot, work->offset, work->slice, work->range);
        }
        
        // 質問の実距離での最近傍を求める
        unsigned int nn[nq];
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int q = 0; q < nq; q++) {
            nn[q] = 0;
            dist_type d_nn = r_dist[q][nn[q]];
            for(int i = 1; i < nd; i++) {
                dist_type di = r_dist[q][i];
                if(di < d_nn) {
                    nn[q] = i;
                    d_nn = di;
                }
            }
        }

        // 質問とデータの射影距離を求める
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int i = 0; i < nd; i++) {
            for(int q = 0; q < nq; q++) {
                dist_type pr = sqrt(projected_dist_table(work->table[q], work->quantized_projected_data[i]));
                p_dist[q][i] = pr;
            }
        }

        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score) schedule(static)
        #endif
        for(int q = 0; q < nq; q++) {
            unsigned int n_low = 0; // 最近傍の射影距離より小さい射影距離のデータ数
            unsigned int n_eq = 0; // 最近傍の射影距離と等しい射影距離のデータ数
            dist_type pr_nn = p_dist[q][nn[q]]; // 最近傍の射影距離
            for(int i = 0; i < nd; i++) {
                dist_type pr = p_dist[q][i];
                if(pr < pr_nn) {
                    n_low++;
                } else if(pr == pr_nn) {
                    n_eq++;
                }
            }
            unsigned int p_rank = n_low + (n_eq + 1)/ 2;
            score += log(nd / p_rank);
        }
        score /= nq;
    }

    clock_gettime(CLOCK_METHOD, &tp2);
    time_for_evalutation += e_time(&tp1, &tp2);

    return score;
}
#endif // USE_LOG_SCORE

#ifdef USE_LOG_LOG_SCORE
#if defined(USE_LOG_LOG_SCORE_QUICK_SORT)
// 質問のk近傍が射影距離でk'番目になるかを用いたスコアによってピボットを評価する（mode = 0: 再サンプルされた質問とデータのみ，mode = 1: 全質問と全データ）
double log_score_nn(struct_work_for_qpsmap *work, int mode)
{
    static int first = 1;
    if(first) {
        printf("log_score_nn (2): USE_LOG_LOG_SCORE && USE_LOG_LOG_SCORE_QUICK_SORT\n");
        first = 0;
    }

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    int nq = work->ds_query->num_data, nd = work->ds_sample->num_data;
    static int (*nn)[nd] = NULL, (*pr)[nd] = NULL;
    if(nn == NULL) nn = MALLOC(sizeof(int) * nq * nd); // nn[q][k] = i <=> 第 k 近傍 = データ i が質問 q の 
    if(pr == NULL) pr = MALLOC(sizeof(int) * nq * nd); // pr[q][i] = k <=> データ i が質問 q の射影距離での第 k 近傍
    static dist_type (*dd)[nd] = NULL;
    if(dd == NULL) dd = MALLOC(sizeof(dist_type) * nq * nd);
    static int (*pnn)[nd] = NULL;
    if(pnn == NULL) pnn = MALLOC(sizeof(int) * nq * nd);
    dist_type **r_dist = work->real_distance; //, **p_dist = work->projected_distance;
    double score = 0.0;
    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        unsigned int *q_idx = work->q_idx, *d_idx = work->d_idx;
        
        // 質問 q の k 近傍データの番号を求める（k は 0 から数える）．
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i]= r_dist[q_idx[q]][d_idx[i]];
                nn[q][i] = i;
            }
            quick_sort(nn[q], dd[q], 0, nd - 1);
        }

        // 質問 q からのデータ i の射影距離での順位 k（0から数える）を求める．
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i] = sqrt(projected_dist_table(work->table[q_idx[q]], work->quantized_projected_data[d_idx[i]]));
                pnn[q][i] = i;
            }
            quick_sort(pnn[q], dd[q], 0, nd - 1);
            for(int k = 0; k < nd; k++) {
                pr[q][pnn[q][k]] = k;
            }
        }

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            #ifdef SCORE_TOP
            int kk = SCORE_TOP > nd ? nd : SCORE_TOP;
            #else
            int kk = nd;
            #endif
            for(int k = 0; k < kk; k++) {
                // k近傍のデータ番号は，nn[q][k]
                // その射影距離での順位は，prank[q][nn[q][k]]
                #ifdef USE_LOG_LOG2_SCORE
                sc += log((double)nd / (k + 1)) * log((double)nd / ((k > pr[q][nn[q][k]] ? k : pr[q][nn[q][k]]) + 1));
                #else
                sc += log((double)nd / (k + 1)) * log((double)nd / (pr[q][nn[q][k]] + 1));
                #endif
            }
            sc /= kk;
            score += sc;
        }
        score /= nq;
    } else { // mode = 1 -> すべての質問とデータに対して求める
        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i]= r_dist[q][i];
                nn[q][i] = i;
            }
            quick_sort(nn[q], dd[q], 0, nd - 1);
        }

        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i] = sqrt(projected_dist_table(work->table[q], work->quantized_projected_data[i]));
                pnn[q][i] = i;
            }
            quick_sort(pnn[q], dd[q], 0, nd - 1);
            for(int k = 0; k < nd; k++) {
                pr[q][pnn[q][k]] = k;
            }
        }

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            #ifdef SCORE_TOP
            int kk = SCORE_TOP > nd ? nd : SCORE_TOP;
            #else
            int kk = nd;
            #endif
            for(int k = 0; k < kk; k++) {
                // k近傍のデータ番号は，nn[q][k]
                // その射影距離での順位は，prank[q][nn[q][k]]
                #ifdef USE_LOG_LOG2_SCORE
                sc += log((double)nd / (k + 1)) * log((double)nd / ((k > pr[q][nn[q][k]] ? k : pr[q][nn[q][k]]) + 1));
                #else
                sc += log((double)nd / (k + 1)) * log((double)nd / (pr[q][nn[q][k]] + 1));
                #endif
            }
            sc /= kk;
            score += sc;
        }
        score /= nq;
    }

    clock_gettime(CLOCK_METHOD, &tp2);
    time_for_evalutation += e_time(&tp1, &tp2);

    return score;
}
#elif defined(USE_LOG_LOG_SCORE_QUICK_SELECT) && defined(SCORE_TOP)
// 質問のk近傍が射影距離でk'番目になるかを用いたスコアによってピボットを評価する（mode = 0: 再サンプルされた質問とデータのみ，mode = 1: 全質問と全データ）
double log_score_nn(struct_work_for_qpsmap *work, int mode)
{
    static int first = 1;
    if(first) {
        printf("log_score_nn (3): USE_LOG_SCORE && USE_LOG_LOG_SCORE_QUICK_SELECT && SCORE_TOP\n");
        first = 0;
    }

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    int nq = work->ds_query->num_data, nd = work->ds_sample->num_data;
    
    static int (*pr)[nd] = NULL;
    if(pr == NULL) pr = MALLOC(sizeof(int) * nq * nd); // pr[q][i] = k <=> データ i が質問 q の射影距離での第 k 近傍
    static dist_type (*dd)[nd] = NULL;
    if(dd == NULL) dd = MALLOC(sizeof(dist_type) * nq * nd);
    static int (*pnn)[nd] = NULL;
    if(pnn == NULL) pnn = MALLOC(sizeof(int) * nq * nd);
    
    dist_type **r_dist = work->real_distance; //, **p_dist = work->projected_distance;
    double score = 0.0;

    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        unsigned int *q_idx = work->q_idx, *d_idx = work->d_idx;
        int **nn = work->nn0;
        int k = SCORE_TOP > nd ? nd : SCORE_TOP;
        if(work->nn_resample == 0) {
            // 質問 q の k 近傍データの番号を求める（k は 0 から数える）．
            #ifdef _OPENMP
            #pragma omp parallel for
    //        #pragma omp parallel for schedule(static, NUM_CHUNK)
            #endif
            for(int q = 0; q < nq; q++) {
                for(int i = 0; i < nd; i++) {
                    dd[q][i]= r_dist[q_idx[q]][d_idx[i]];
                    nn[q][i] = i;
                }
                quick_select_k(nn[q], dd[q], 0, nd - 1, k);
                quick_sort(nn[q], dd[q], 0, k - 1);
            }
            work->nn_resample = 1;
        }

        // 質問 q からのデータ i の射影距離での順位 k（0から数える）を求める．
        #ifdef _OPENMP
        #pragma omp parallel for
//        #pragma omp parallel for schedule(static, NUM_CHUNK)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i] = projected_dist_table(work->table[q_idx[q]], work->quantized_projected_data[d_idx[i]]);
                pnn[q][i] = i;
            }
            quick_select_k(pnn[q], dd[q], 0, nd - 1, k);
            quick_sort(pnn[q], dd[q], 0, k - 1);
            for(int kk = 0; kk < k; kk++) {
                pr[q][nn[q][kk]] = k;
            }
            for(int kk = 0; kk < k; kk++) {
                pr[q][pnn[q][kk]] = kk;
            }
        }

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
//        #pragma omp parallel for schedule(static, NUM_CHUNK)  reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            for(int kk = 0; kk < k; kk++) {
                // kk近傍のデータ番号は，nn[q][kk]
                // その射影距離での順位は，prank[q][nn[q][kk]]
                #ifdef LINEAR_SCORE
                sc += (double)k / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1);
                #else
                sc += log((double)(k + 1) / (kk + 1)) * log((double)(k + 1) / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1));
                #endif
            }
            sc /= k;
            score += sc;
        }
        score /= nq;
    } else { // mode = 1 -> すべての質問とデータに対して求める
        int k = SCORE_TOP > nd ? nd : SCORE_TOP;
        int **nn = work->nn;

        #ifdef _OPENMP
        #pragma omp parallel for
//        #pragma omp parallel for schedule(static, NUM_CHUNK)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i] = projected_dist_table(work->table[q], work->quantized_projected_data[i]);
                pnn[q][i] = i;
            }
            quick_select_k(pnn[q], dd[q], 0, nd - 1, k);
            quick_sort(pnn[q], dd[q], 0, k - 1);
            for(int kk = 0; kk < k; kk++) {
                pr[q][nn[q][kk]] = k;
            }
            for(int kk = 0; kk < k; kk++) {
                pr[q][pnn[q][kk]] = kk;
            }
        }

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
//        #pragma omp parallel for schedule(static, NUM_CHUNK) reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            for(int kk = 0; kk < k; kk++) {
                // kk近傍のデータ番号は，nn[q][kk]
                // その射影距離での順位は，prank[q][nn[q][kk]]
                #ifdef LINEAR_SCORE
                sc += (double)k / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1);
                #else
                sc += log((double)(k + 1) / (kk + 1)) * log((double)(k + 1) / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1));
                #endif
            }
            sc /= k;
            score += sc;
        }
        score /= nq;
    }

    clock_gettime(CLOCK_METHOD, &tp2);
    time_for_evalutation += e_time(&tp1, &tp2);

    return score;
}

#elif defined(USE_LOG_LOG_SCORE_QUICK_SELECT_ANSWER)
// 質問のk近傍が射影距離でk'番目になるかを用いたスコアによってピボットを評価する（mode = 0: 再サンプルされた質問とデータのみ，mode = 1: 全質問と全データ）
double log_score_nn(struct_work_for_qpsmap *work, int mode)
{
    static int first = 1;
    if(first) {
        printf("log_score_nn (4): USE_LOG_SCORE && USE_LOG_LOG_SCORE_QUICK_SELECT_ANSWER\n");
        first = 0;
    }

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

//    fprintf(stderr, "USE_LOG_LOG_SCORE_QUICK_SELECT_ANSWER: mode = %d\n", mode);// exit(0);

    int nq = work->ds_query->num_data, nd = work->ds_sample->num_data;
    
    static int (*pr)[nd] = NULL;
    if(pr == NULL) pr = MALLOC(sizeof(int) * nq * nd); // pr[q][i] = k <=> データ i が質問 q の射影距離での第 k 近傍
    static answer_type (*dd)[nd] = NULL;
    if(dd == NULL) dd = MALLOC(sizeof(answer_type) * nq * nd);
    static int (*pnn)[nd] = NULL;
    if(pnn == NULL) pnn = MALLOC(sizeof(int) * nq * nd);

    dist_type **r_dist = work->real_distance; //, **p_dist = work->projected_distance;
    double score = 0.0;

    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        unsigned int *q_idx = work->q_idx, *d_idx = work->d_idx;
        int (*nn)[SCORE_TOP] = work->nn0;
        answer_type (*dd0)[nd] = (answer_type (*)[nd])dd;
        int k = SCORE_TOP > nd ? nd : SCORE_TOP;

        if(work->nn_resample == 0) {
            // 質問 q の k 近傍データの番号を求める（k は 0 から数える）．
            #ifdef _OPENMP
            #pragma omp parallel for // num_threads(8) // schedule(static, 1)
            #endif
            for(int q = 0; q < nq; q++) {
                for(int i = 0; i < nd; i++) {
                    dd0[q][i].dist= r_dist[q_idx[q]][d_idx[i]];
                    dd0[q][i].data_num = i;
                }
                quick_select_k_answer(dd0[q], 0, nd - 1, k);
                quick_sort_answer(dd0[q], 0, k - 1);
                for(int j = 0; j < k; j++) nn[q][j] = dd0[q][j].data_num;
            }
            work->nn_resample = 1;
        }

    	struct timespec tp3, tp4;
	    clock_gettime(CLOCK_METHOD, &tp3);

        // 質問 q からのデータ i の射影距離での順位 k（0から数える）を求める．
        #ifdef _OPENMP
        #pragma omp parallel for // schedule(static, 1)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd0[q][i].dist = projected_dist_packed_table(work->table_for_packed[q_idx[q]], work->packed_qpsmap_data[d_idx[i]]);
                dd0[q][i].data_num = i;
            }
            quick_select_k_answer(dd0[q], 0, nd - 1, k);
            quick_sort_answer(dd0[q], 0, k - 1);
            for(int kk = 0; kk < k; kk++) {
                pr[q][nn[q][kk]] = k;
            }
            for(int kk = 0; kk < k; kk++) {
                pr[q][dd0[q][kk].data_num] = kk;
            }
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        time_for_computing_projected_distance += e_time(&tp3, &tp4);

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            for(int kk = 0; kk < k; kk++) {
                sc += log((double)(k + 1) / (kk + 1)) * log((double)(k + 1) / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1));
            }
            sc /= k;
            score += sc;
        }
        score /= nq;
    } else { // mode = 1 -> すべての質問とデータに対して求める
        int k = SCORE_TOP > nd ? nd : SCORE_TOP;
        int **nn = work->nn;

    	struct timespec tp3, tp4;
	    clock_gettime(CLOCK_METHOD, &tp3);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static, 1)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i].dist = projected_dist_packed_table(work->table_for_packed[q], work->packed_qpsmap_data[i]);
                dd[q][i].data_num = i;
            }
            quick_select_k_answer(dd[q], 0, nd - 1, k);
            quick_sort_answer(dd[q], 0, k - 1);
            for(int kk = 0; kk < k; kk++) {
                pr[q][nn[q][kk]] = k;
            }
            for(int kk = 0; kk < k; kk++) {
                pr[q][dd[q][kk].data_num] = kk;
            }
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        time_for_computing_projected_distance += e_time(&tp3, &tp4);

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            for(int kk = 0; kk < k; kk++) {
                sc += log((double)(k + 1) / (kk + 1)) * log((double)(k + 1) / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1));
            }
            sc /= k;
            score += sc;
        }
        score /= nq;
    }

    clock_gettime(CLOCK_METHOD, &tp2);
    time_for_evalutation += e_time(&tp1, &tp2);

    return score;
}
#elif defined(USE_LOG_LOG_SCORE_KNN_BUFFER)
// 質問のk近傍が射影距離でk'番目になるかを用いたスコアによってピボットを評価する（mode = 0: 再サンプルされた質問とデータのみ，mode = 1: 全質問と全データ）
double log_score_nn(struct_work_for_qpsmap *work, int mode)
{
    static int first = 1;
    if(first) {
        printf("log_score_nn (5): USE_LOG_SCORE && USE_LOG_LOG_SCORE_KNN_BUFFER\n");
        first = 0;
    }

	struct timespec tp1, tp2;
	clock_gettime(CLOCK_METHOD, &tp1);

    int nq = work->ds_query->num_data, nd = work->ds_sample->num_data;
    
    static int (*pr)[nd] = NULL;
    if(pr == NULL) pr = MALLOC(sizeof(int) * nq * nd); // pr[q][i] = k <=> データ i が質問 q の射影距離での第 k 近傍
    static dist_type (*dd)[nd] = NULL;
    if(dd == NULL) dd = MALLOC(sizeof(dist_type) * nq * nd);
    static int (*pnn)[nd] = NULL;
    if(pnn == NULL) pnn = MALLOC(sizeof(int) * nq * nd);
    
    dist_type **r_dist = work->real_distance; //, **p_dist = work->projected_distance;
    double score = 0.0;

    if(mode == 0) {
        nq = work->num_resampled_queries; nd = work->num_resampled_data;
        unsigned int *q_idx = work->q_idx, *d_idx = work->d_idx;
        int **nn = work->nn0;
        int k = SCORE_TOP > nd ? nd : SCORE_TOP;
        if(work->nn_resample == 0) {
            int nt = omp_get_max_threads();
            for(int q = 0; q < nq; q++) {
                for(int t = 0; t < nt; t++) {
                    work->k_nearest[t] = make_empty_kNN_buffer(work->b_pool[t]);
                }
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static, 1)
                #endif
                for(int i = 0; i < nd; i++) {
                    int t = omp_get_thread_num();
                    answer_type ans;
                    ans.data_num = i;
                    ans.dist = r_dist[q_idx[q]][d_idx[i]];
        			work->k_nearest[t] = push_kNN_buffer(&ans, work->b_pool[t]);
                }
                for(int t = 0; t < nt; t++) {
           			work->k_nearest[t] = flush_kNN_buffer(work->b_pool[t]);
                }
                work->top_k_nearest = merge_kNN_buffer(work->top_k, work->b_pool, nt);
                for(int i = 0; i < k; i++) nn[q][i] = work->top_k->buff[i].data_num;
            }
            work->nn_resample = 1;
        }

        int nt = omp_get_max_threads();
        // 質問 q からのデータ i の射影距離での順位 k（0から数える）を求める．
        #ifdef _OPENMP
        #pragma omp parallel for // schedule(static, 1)
        #endif
        for(int q = 0; q < nq; q++) {
            for(int t = 0; t < nt; t++) {
                work->k_nearest[t] = make_empty_kNN_buffer(work->b_pool[t]);
            }
            #ifdef _OPENMP
            #pragma omp parallel for// schedule(static, 1)
            #endif
            for(int i = 0; i < nd; i++) {
                int t = omp_get_thread_num();
                answer_type ans;
                ans.data_num = i;
                ans.dist = projected_dist_table(work->table[q_idx[q]], work->quantized_projected_data[d_idx[i]]);
                work->k_nearest[t] = push_kNN_buffer(&ans, work->b_pool[t]);
            }
            for(int t = 0; t < nt; t++) {
                work->k_nearest[t] = flush_kNN_buffer(work->b_pool[t]);
            }
            work->top_k_nearest = merge_kNN_buffer(work->top_k, work->b_pool, nt);
            for(int i = 0; i < k; i++) pnn[q][i] = work->top_k->buff[i].data_num;
            for(int kk = 0; kk < k; kk++) {
                pr[q][nn[q][kk]] = k;
            }
            for(int kk = 0; kk < k; kk++) {
                pr[q][pnn[q][kk]] = kk;
            }
        }

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            for(int kk = 0; kk < k; kk++) {
                sc += log((double)(k + 1) / (kk + 1)) * log((double)(k + 1) / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1));
            }
            sc /= k;
            score += sc;
        }
        score /= nq;
    } else { // mode = 1 -> すべての質問とデータに対して求める
        int k = SCORE_TOP > nd ? nd : SCORE_TOP;
        int **nn = work->nn;

        #ifdef _OPENMP
        #pragma omp parallel for
        #endif
        for(int q = 0; q < nq; q++) {
            for(int i = 0; i < nd; i++) {
                dd[q][i] = projected_dist_table(work->table[q], work->quantized_projected_data[i]);
                pnn[q][i] = i;
            }
            quick_select_k(pnn[q], dd[q], 0, nd - 1, k);
            quick_sort(pnn[q], dd[q], 0, k - 1);
            for(int kk = 0; kk < k; kk++) {
                pr[q][nn[q][kk]] = k;
            }
            for(int kk = 0; kk < k; kk++) {
                pr[q][pnn[q][kk]] = kk;
            }
        }

        // log * log スコアを求める
        #ifdef _OPENMP
        #pragma omp parallel for reduction (+: score)
        #endif
        for(int q = 0; q < nq; q++) {
            double sc = 0.0;
            for(int kk = 0; kk < k; kk++) {
                sc += log((double)(k + 1) / (kk + 1)) * log((double)(k + 1) / ((kk > pr[q][nn[q][kk]] ? kk : pr[q][nn[q][kk]]) + 1));
            }
            sc /= k;
            score += sc;
        }
        score /= nq;
    }

    clock_gettime(CLOCK_METHOD, &tp2);
    time_for_evalutation += e_time(&tp1, &tp2);

    return score;
}
#endif

#endif // USE_LOG_LOG_SCORE

int dbg = 0;
// QPsmap（座標分割（直積）Simple-Map）をAIRで最適化する．
// データの射影像には，PSMAPで射影して量子化したものを復元したものを用いる．
// 評価指標（目的関数）には，質問とサンプルデータ間の実距離とQPSMAPによる射影距離を用いたscoreを用いる．
void find_qpsmap_by_AIR(struct_work_for_qpsmap *work)
{
	int i0 = N0;    // 初期再サンプリングサイズ（データ）
	int q0 = Q0;    // 初期再サンプリングサイズ（質問）
	int reuse = REUSE;
	double Tr;
	int num_queries = work->ds_query->num_data;
	int max_num_queries = num_queries;
    int num_data = work->ds_sample->num_data;
    int max_num_data = num_data;
    #ifdef USE_HALF
    max_num_queries /= USE_HALF;
    max_num_data /= USE_HALF;
    #endif
	int num_accept = 0;
    #ifdef USE_PD
    int num_accept_by_flip = 0, num_accept_by_add = 0, num_accept_by_remove = 0;
    #endif
    double eval_best, eval_init;

	int num_trial_AIR = NUM_TRIAL_AIR;
    if(num_trial_AIR == 0) {
        work->num_resampled_queries = max_num_queries;
        work->num_resampled_data = max_num_data;
        resample_data_and_query(work);
        eval_best = EVAL_PIVOT(work, 0);
        #if defined(USE_PD) && !defined(USE_PD_INC)
        printf("(1-0) Eval = %12.8lf%%, #query = %5d, #data = %5d, accept = %d, by_flip = %d, by_add = %d, by_remove = %d, add - remove = %d, %10d\n", 
            eval_best, work->num_resampled_queries, work->num_resampled_data, num_accept, num_accept_by_flip, num_accept_by_add, num_accept_by_remove, num_accept_by_add - num_accept_by_remove, 0);
        #else
        printf("(1-0) Eval = %12.8lf%%, #query = %5d, #data = %5d, accept = %d, %10d\n", 
            eval_best, work->num_resampled_queries, work->num_resampled_data, num_accept, 0);
        #endif
    }
	eval_best = eval_init = EVAL_PIVOT(work, 1);
	printf("(1-1) Eval = %12.8lf%%, #query = %5d, #data = %5d\n", eval_init, num_queries, num_data);

	for(int i = 0, reuse_c = 0; i < num_trial_AIR + NUM_TRIAL_LS; i++, reuse_c = (reuse_c + 1) < reuse ? reuse_c + 1 : 0) {
		if(i < num_trial_AIR && reuse_c == 0) { // AIR では，REUSE回毎に再サンプリングを行う．
			int Ti = i + REUSE;
			if(Ti > num_trial_AIR) Ti = num_trial_AIR - 1;
			Tr = 1 - (double)Ti / (num_trial_AIR == 0 ? 1 : num_trial_AIR); // Tr = remain; 1 - Tr = progress;
			if(T_POWER >= 1.0) {
				Tr = pow(Tr, T_POWER);
			} else {
				Tr = Tr * pow(T_POWER, 1 - Tr); // remain^aplha * beta^progress; alpha = 1, beta = T_POWER;
			}
			work->num_resampled_queries = (double)max_num_queries / ((double)(max_num_queries - q0) / q0 * Tr * Tr + 1);
			work->num_resampled_data = (double)max_num_data / ((double)(max_num_data - i0) / i0 * Tr * Tr + 1);
//            fprintf(stderr, "resample_data_and_query ... ");
            resample_data_and_query(work);
//            fprintf(stderr, "OK\n");
//            fprintf(stderr, "EVAL after resampling ... ");
			eval_best = EVAL_PIVOT(work, 0);
//            fprintf(stderr, "OK\n");
            #if defined(USE_PD) && !defined(USE_PD_INC)
        	printf("(3) Eval = %12.8lf%%, #query = %5d, #data = %5d, accept = %d, by_flip = %d, by_add = %d, by_remove = %d, add - remove = %d, %10d\r", 
                eval_best, work->num_resampled_queries, work->num_resampled_data, num_accept, num_accept_by_flip, num_accept_by_add, num_accept_by_remove, num_accept_by_add - num_accept_by_remove, i);
            #else
        	printf("(3) Eval = %12.8lf%%, #query = %5d, #data = %5d, accept = %d, %10d\r", 
                eval_best, work->num_resampled_queries, work->num_resampled_data, num_accept, i);
            #endif
		} else if(i == num_trial_AIR) {
//          printf("Goto local search: NUM_TRIAL_LS = %d, num_resampled_queries = %d, num_resampled_data = %d\n", NUM_TRIAL_LS, work->num_resampled_queries, work->num_resampled_data);
            printf("Goto local search: NUM_TRIAL_LS = %d, num_queries = %d, num_data = %d\n", NUM_TRIAL_LS, num_queries, num_data);
            work->num_resampled_queries = num_queries;
            work->num_resampled_data = num_data;
            resample_data_and_query(work);
			eval_best = EVAL_PIVOT(work, 0);

            double eval_total = EVAL_PIVOT(work, 1);
            printf("eval_best = %12.8lf, eval_total  %12.8lf\n", eval_best, eval_total);
        }

        // 現在のpivot群を近傍に移動する．
        #ifdef USE_PD
            #ifdef USE_PD_INC
                #ifdef INPUT_PIVOT_FILE
                    int flip_or_add_or_remove;
                    int ftr_dim_0, ftr_dim_k;
                    int pjt_dim = random() % SMAP_DIM;
                    ftr_element_type temp;
                    if(work->fixed_num_axis[pjt_dim] == work->pivot->num_axis[pjt_dim]) {
                        // Add: 使用軸を1本だけ増やしてみる
                        flip_or_add_or_remove = 1;
                        int k = random() % (FTR_DIM - work->fixed_num_axis[pjt_dim]) + work->fixed_num_axis[pjt_dim];
                        // 追加する軸は k 番目のもので，work->fixed_num_axis[pjt_dim] 番目に置く
                        ftr_dim_0 = work->pivot->axis[pjt_dim][work->fixed_num_axis[pjt_dim]];
                        ftr_dim_k = work->pivot->axis[pjt_dim][k];
                        work->pivot->axis[pjt_dim][work->fixed_num_axis[pjt_dim]] = ftr_dim_k;
                        work->pivot->axis[pjt_dim][k] = ftr_dim_0;
                        // 新しく使う軸 ftr_dim_k のことろを FTR_MIN または FTR_MAX に変更
                        work->pivot->p[pjt_dim][ftr_dim_k] = (random() % 2 ? FTR_MIN : FTR_MAX);
                        work->pivot->num_axis[pjt_dim]++;
                    } else {
                        // すでに1本増やしているので，FLIPしてみるか，削除する
                        ftr_dim_0 = work->pivot->axis[pjt_dim][work->fixed_num_axis[pjt_dim]];
                        if(random() % 2) {
                            // Flip
                            flip_or_add_or_remove = 0;
                            work->pivot->p[pjt_dim][ftr_dim_0] = (work->pivot->p[pjt_dim][ftr_dim_0] == FTR_MIN ? FTR_MAX : FTR_MIN);
                        } else {
                            // Remove: 増やした使用軸を削除する
                            flip_or_add_or_remove = 2;
                            temp = work->pivot->p[pjt_dim][ftr_dim_0];
                            work->pivot->p[pjt_dim][ftr_dim_0] = work->med[pjt_dim];
                            work->pivot->num_axis[pjt_dim]--;
                        }
                    }
                #else
                    int pjt_dim = random() % SMAP_DIM;                      // 変更する射影軸（0, ... , SMAP_DIM - 1)
                    int num_axis = work->pivot->num_axis[pjt_dim];          // 射影軸が使用している特徴次元数
                    int exchange = 1; // 0 -> flip, 1 -> exchange
                    int k0 = random() % num_axis;                           // 射影軸で使用している特徴次元を乱択
                    int ftr_dim_0 = work->pivot->axis[pjt_dim][k0];
                    int k1 = random() % (FTR_DIM - num_axis) + num_axis;    // 射影軸で未使用の特徴次元を乱択 
                    int ftr_dim_k = work->pivot->axis[pjt_dim][k1];
                    if(num_axis >= 2 && random() % 2) {
                        // 乱択したところをflipする．
                        work->pivot->p[pjt_dim][ftr_dim_0] = work->pivot->p[pjt_dim][ftr_dim_0] == FTR_MIN ? FTR_MAX : FTR_MIN;
                        exchange = 0;
                    } else {
                        // 使用している特徴次元数が1のときは，未使用の特徴次元と交換
                        // pjt_dim のピボットで使用している特徴軸 axis[pjt_dim][0] と 1 から FTR_DIM - 1 から乱択した k に対して，axis[pjt_dim][k] を交換．
                        work->pivot->axis[pjt_dim][k0] = ftr_dim_k;
                        work->pivot->axis[pjt_dim][k1] = ftr_dim_0;
                        // 元使っていた軸 ftr_dim_0 のところを未使用に変更
                        work->pivot->p[pjt_dim][ftr_dim_0] = work->med[ftr_dim_0];
                        // 新しく使う軸 ftr_dim_k のことろを FTR_MIN or FTR_MAX に変更
                        work->pivot->p[pjt_dim][ftr_dim_k] = random() % 2 ? FTR_MIN : FTR_MAX;
                    }
                #endif
            #elif defined(USE_PD_2)
                int k, f = 0, g = 0;
                ftr_element_type temp = 0;
                // 射影次元 pjt_dim を乱択
                int pjt_dim = random() % SMAP_DIM;
                int flip_or_add_or_remove; // filip か add か move を覚えておいて，回数を記録したり，元に戻すときに備える．
                // axis[pjt_dim][r], r = 0, ... , FTR_DIM - 1 から乱択し，
                // r < num_axis[pjt_dim] (pjt_dim で使用している特徴次元数) ならば，flip または remove
                // そうでなければ，add
                k = random() % FTR_DIM;
                int n = work->pivot->num_axis[pjt_dim];
                if(k < n) {
                    if(n == 1 || random() % 2) {
                        // flip
                        flip_or_add_or_remove = 0;
                        f = work->pivot->axis[pjt_dim][k];            // 選ばれた特徴軸番号
                        temp = work->pivot->p[pjt_dim][f];            // 選ばれたピボット中心の軸番号 f の特徴値
                        work->pivot->p[pjt_dim][f] = (temp == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
                    } else {
                        // remove
                        flip_or_add_or_remove = 2;
                        f = work->pivot->axis[pjt_dim][k];
                        g = work->pivot->axis[pjt_dim][n - 1];
                        work->pivot->axis[pjt_dim][n - 1] = f;
                        work->pivot->axis[pjt_dim][k] = g;
                        temp = work->pivot->p[pjt_dim][f];
                        work->pivot->p[pjt_dim][f] = work->med[pjt_dim];
                        work->pivot->num_axis[pjt_dim]--;
                    }
                } else { // add
                    flip_or_add_or_remove = 1;
                    f = work->pivot->axis[pjt_dim][k];
                    g = work->pivot->axis[pjt_dim][n];
                    work->pivot->axis[pjt_dim][n] = f;
                    work->pivot->axis[pjt_dim][k] = g;
                    temp = work->pivot->p[pjt_dim][f];
                    work->pivot->p[pjt_dim][f] = (random() % 2 == 0 ? FTR_MAX : FTR_MIN);
                    work->pivot->num_axis[pjt_dim]++;
                }
            #else
                int pjt_dim = 0;
                int k = 0, f = 0, g = 0;
                ftr_element_type temp = 0;
                int flip_or_add_or_remove = random() % 2;
                if(flip_or_add_or_remove == 0) { // Flip
                    // 一つの射影軸を乱択，それに割り当てられている特徴軸を乱択（使用している軸の k 番目で，特徴軸番号は f） 
                    pjt_dim = random() % SMAP_DIM;
                    k = random() % work->pivot->num_axis[pjt_dim];  // 割り当てられている軸の個数が num_axis で，その配列の何番目かを表す
                    f = work->pivot->axis[pjt_dim][k];            // 選ばれた特徴軸番号
                    temp = work->pivot->p[pjt_dim][f];            // 選ばれたピボット中心の軸番号 f の特徴値
                    work->pivot->p[pjt_dim][f] = (temp == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
                } else if(flip_or_add_or_remove == 1) { // add or remove
                    // 射影軸 pjt_dim を乱択
                    pjt_dim = random() % SMAP_DIM;
                    int n = work->pivot->num_axis[pjt_dim];
                    if(n == 1) {
                        flip_or_add_or_remove = 1; // add (割り当て数が 1 のときは，追加のみ)
                    } else if(n == FTR_DIM) {
                        flip_or_add_or_remove = 2; // remove（すべての特徴軸が割り当てられているときは，削除のみ）
                    } else {
                        flip_or_add_or_remove = random() % 2 + 1; // 1 -> add, 2 -> remove
                    }
                    if(flip_or_add_or_remove == 1) {
                        // add
                        //      0 ... ,  n, ... , k, ... , FTR_DIM - 1
                        // axis   ... ,  g, ... , f, ...
                        // その射影軸に割り当てられていない FTR_DIM - n 本の特徴軸から f (k 番目) を乱択して，それを追加
                        k = random() % (FTR_DIM - n) + n;
                        f = work->pivot->axis[pjt_dim][k];
                        g = work->pivot->axis[pjt_dim][n];
                        work->pivot->axis[pjt_dim][n] = f;
                        work->pivot->axis[pjt_dim][k] = g;
                        temp = work->pivot->p[pjt_dim][f];
                        work->pivot->p[pjt_dim][f] = (random() % 2 == 0 ? FTR_MAX : FTR_MIN);
                        work->pivot->num_axis[pjt_dim]++;
                    } else {
                        // remove
                        //      0 ... k ... n-1
                        // axis   ... f ... g
                        // その射影軸に割り当てられている特徴軸 f (k 番目) を乱択して，それを削除
                        k = random() % n;
                        f = work->pivot->axis[pjt_dim][k];
                        g = work->pivot->axis[pjt_dim][n - 1];
                        work->pivot->axis[pjt_dim][n - 1] = f;
                        work->pivot->axis[pjt_dim][k] = g;
                        temp = work->pivot->p[pjt_dim][f];
                        work->pivot->p[pjt_dim][f] = work->med[pjt_dim];
                        work->pivot->num_axis[pjt_dim]--;
                    }
                }
            #endif
        #else
            int pjt_dim = random() % SMAP_DIM;   // 射影次元番号pjt_dim（SMAPの何次元目かを表す番号，0, ... , SMAP_DIM - 1）を乱択
            #ifdef BY_FLIP
                int x = random() % (SMAP_PART_DIM(pjt_dim)) + SMAP_PART_START(pjt_dim);
    //            fprintf(stderr, "try FLIP: dim = %d, SMAP_PART_DIM = %d, SMAP_PART_START = %d, x = %d ... ", pjt_dim, SMAP_PART_DIM(pjt_dim), SMAP_PART_START(pjt_dim), x);
                ftr_element_type temp = work->pivot->p[pjt_dim][x];
                #ifdef TERNARY_QUANTIZATION
                if(temp == FTR_MIN) {
                    work->pivot->p[pjt_dim][x] = (random() % 2 ? FTR_MAX : work->med[pjt_dim]);
                } else if(temp == FTR_MAX) {
                    work->pivot->p[pjt_dim][x] = (random() % 2 ? FTR_MIN : work->med[pjt_dim]);
                } else {
                    work->pivot->p[pjt_dim][x] = (random() % 2 ? FTR_MAX : FTR_MIN);
                }
                #else
                work->pivot->p[pjt_dim][x] = (work->pivot->p[pjt_dim][x] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
                #endif
    //            fprintf(stderr, "OK\n");
            #else
                ftr_element_type p_temp[FTR_DIM];
                memcpy(p_temp, work->pivot->p[pjt_dim], sizeof(ftr_element_type) * FTR_DIM); // 元の中心点をバックアップ
                int c = random() % work->ds_sample_QBP->num_data;   // QBP の元を乱択
                #ifdef TERNARY_QUANTIZATION
                double tq = 0.01 * TERNARY_QUANTIZATION;
                for(int i = 0; i < FTR_DIM; i++) {
                    if(i >= SMAP_PART_START(pjt_dim) && i < SMAP_PART_START(pjt_dim) + SMAP_PART_DIM(pjt_dim)) {
                        if(work->ds_sample_QBP->ftr_id[c].ftr[i] < work->ave[i] - tq * work->stdev[i]) {
                            work->pivot->p[pjt_dim][i] = FTR_MIN;
                        } else if(work->ds_sample_QBP->ftr_id[c].ftr[i] < work->ave[i] + tq * work->stdev[i]) {
                            work->pivot->p[pjt_dim][i] = (ftr_element_type)work->ave[i];
                        } else {
                            work->pivot->p[pjt_dim][i] = FTR_MAX;
                        }
                    } else {
                        work->pivot->p[pjt_dim][i] = (ftr_element_type)work->ave[i];
                    }
                }
                #else
                for(int i = 0; i < FTR_DIM; i++) {
                    if(i >= SMAP_PART_START(pjt_dim) && i < SMAP_PART_START(pjt_dim) + SMAP_PART_DIM(pjt_dim)) {
                        work->pivot->p[pjt_dim][i] = work->ds_sample_QBP->ftr_id[c].ftr[i] < work->med[i] ? FTR_MIN : FTR_MAX;
                    } else {
                        work->pivot->p[pjt_dim][i] = (ftr_element_type)work->med[i];
                    }
                }
                #endif
            #endif
        #endif

        modify_projected_data_and_query(work, pjt_dim); // 変更したピボットに関係する部分のみ計算

        if(i >= num_trial_AIR) {
            #ifdef _OPENMP
            #pragma omp parallel for
            #endif
            for(int i = 0; i < num_data; i++) {
                q_uchar_psmap(work->quantized_projected_data[i], work->ds_sample->ftr_id[i].ftr, work->pivot, work->offset, work->slice);
                char2tiny(work->quantized_projected_data[i], work->packed_qpsmap_data[i], SMAP_DIM, QUANTIZE_BIT);
            }
        }

        double eval_current = EVAL_PIVOT(work, 0);

//        if(i >= num_trial_AIR) {
//            double eval_current_total = EVAL_PIVOT(work, 1);
//            printf("eval_best = %12.8lf, eval_current = %12.8lf, eval_current_total = %12.8lf\n", eval_best, eval_current, eval_current_total);
//        }

		if(eval_current > eval_best) { // 前より評価が良くなっていれば
			num_accept++;
            #if defined(USE_PD) && ((defined(USE_PD_INC) && defined(INPUT_PIVOT_FILE)) || defined(USE_PD_2))
            if(flip_or_add_or_remove == 0) {
                num_accept_by_flip++;
            } else if(flip_or_add_or_remove == 1) {
                num_accept_by_add++;
            } else {
                num_accept_by_remove++;
            }
            #endif
/*
            if(i >= NUM_TRIAL_AIR) {
                #if defined(USE_PD) && ((defined(USE_PD_INC) && defined(INPUT_PIVOT_FILE)) || defined(USE_PD_2))
                printf("i = %6d, eval_init = %12.8lf%%, eval = %12.8lf%%, current = %12.8lf%%, num_accept = %8d, by_flip = %d, by_add = %8d, by_remove = %8d, add - remove = %d, LOCAL SEARCH\n", i, eval_init, eval_best, eval_current, num_accept, num_accept_by_flip, num_accept_by_add, num_accept_by_remove, num_accept_by_add - num_accept_by_remove);
                #else
                printf("i = %6d, eval_init = %12.8lf%%, eval = %12.8lf%%, current = %12.8lf%%, num_accept = %8d, LOCAL SEARCH\n", i, eval_init, eval_best, eval_current, num_accept);
                #endif
            }
*/
			eval_best = eval_current;
		} else { // else 良くなっていなければ，以下の手順で元に戻す
//            fprintf(stderr, "restore pivot before FLIP ... ");
            #ifdef USE_PD
                #ifndef USE_PD_INC
                    if(flip_or_add_or_remove == 0) { // flip
                        work->pivot->p[pjt_dim][f] = temp;
                    } else if(flip_or_add_or_remove == 1) {
                        // add
                        //      0 ... ,  n, ... , k, ... , FTR_DIM - 1
                        // axis   ... ,  g, ... , f, ...
                        // その射影軸に割り当てられていない FTR_DIM - n 本の特徴軸から f (k 番目) を乱択して，それを追加
                        // 特徴値を元に戻す
                        work->pivot->p[pjt_dim][f] = temp;
                        work->pivot->num_axis[pjt_dim]--;
                    } else {
                        // remove
                        //      0 ... k ... n-1
                        // axis   ... f ... g
                        // その射影軸に割り当てられている特徴軸 f (k 番目) を乱択して，それを削除
                        work->pivot->p[pjt_dim][f] = temp;
                        work->pivot->num_axis[pjt_dim]++;
                    }
                #elif defined(INPUT_PIVOT_FILE)
                    if(flip_or_add_or_remove == 0) { // flip
                        work->pivot->p[pjt_dim][ftr_dim_0] = (work->pivot->p[pjt_dim][ftr_dim_0] == FTR_MIN ? FTR_MAX : FTR_MIN);
                    } else if(flip_or_add_or_remove == 1) {
                        // add
                        work->pivot->p[pjt_dim][ftr_dim_k] = work->med[pjt_dim];
                        work->pivot->num_axis[pjt_dim]--;
                    } else {
                        // remove
                        work->pivot->p[pjt_dim][ftr_dim_0] = temp;
                        work->pivot->num_axis[pjt_dim]++;
                    }
                #else
                    if(exchange) {
    //                  printf("restore pivot before change ... "); getchar();
                        // 交換した特徴軸を元に戻す
                        work->pivot->axis[pjt_dim][k0] = ftr_dim_0;
                        work->pivot->axis[pjt_dim][k1] = ftr_dim_k;
                        // 元使っていた軸 ftr_dim_0 のところを FTR_MIN に戻す
                        work->pivot->p[pjt_dim][ftr_dim_0] = FTR_MIN;
                        // 新しく使う軸 ftr_dim_k のことろを未使用に戻す
                        work->pivot->p[pjt_dim][ftr_dim_k] = work->med[ftr_dim_k];
                    } else {
                        work->pivot->p[pjt_dim][ftr_dim_0] = work->pivot->p[pjt_dim][ftr_dim_0] == FTR_MIN ? FTR_MAX : FTR_MIN;
                    }
                #endif
            #else
                #ifdef BY_FLIP
                    #ifdef TERNARY_QUANTIZATION
                    work->pivot->p[pjt_dim][x] = temp;
                    #else
                    work->pivot->p[pjt_dim][x] = (work->pivot->p[pjt_dim][x] == FTR_MIN ? FTR_MAX : FTR_MIN);	// FTR_MIN <=> FTR_MAX のフリップ
                    #endif
                #else
                    memcpy(work->pivot->p[pjt_dim], p_temp, sizeof(ftr_element_type) * FTR_DIM); // 元の中心点をバックアップから復元
                #endif
            #endif
//          fprintf(stderr, "i = %d, modify to restore ... ", i);
            modify_projected_data_and_query(work, pjt_dim);
//          fprintf(stderr, "OK\n");

            if(i >= num_trial_AIR) {
                #ifdef _OPENMP
                #pragma omp parallel for
                #endif
                for(int i = 0; i < num_data; i++) {
                    q_uchar_psmap(work->quantized_projected_data[i], work->ds_sample->ftr_id[i].ftr, work->pivot, work->offset, work->slice);
                    char2tiny(work->quantized_projected_data[i], work->packed_qpsmap_data[i], SMAP_DIM, QUANTIZE_BIT);
                }
            }

		}

        if(i >= NUM_TRIAL_AIR && (i - NUM_TRIAL_AIR) % (NUM_TRIAL_LS / 10) == 0) {
            #if defined(USE_PD) && ((defined(USE_PD_INC) && defined(INPUT_PIVOT_FILE)) || defined(USE_PD_2))
            printf("i = %6d, eval_init = %12.8lf%%, eval = %12.8lf%%, current = %12.8lf%%, num_accept = %8d, by_flip = %d, by_add = %8d, by_remove = %8d, add - remove = %d, LOCAL SEARCH\n", i, eval_init, eval_best, eval_current, num_accept, num_accept_by_flip, num_accept_by_add, num_accept_by_remove, num_accept_by_add - num_accept_by_remove);
            #else
            printf("i = %6d, eval_init = %12.8lf%%, eval = %12.8lf%%, current = %12.8lf%%, num_accept = %8d, LOCAL SEARCH\n", i, eval_init, eval_best, eval_current, num_accept);
            #endif
        }

        #if NUM_TRIAL_AIR > 0
		if(i < NUM_TRIAL_AIR && (((i < NUM_TRIAL_AIR * 0.9) && (i % (NUM_TRIAL_AIR / 10) == 0)) || ((i >= NUM_TRIAL_AIR * 0.9) && (i % (NUM_TRIAL_AIR / 100) == 0)))) {
        	printf("\n(4) Eval = %12.8lf%%, #query = %5d, #data = %5d, i = %10d\n", 
                eval_best, work->num_resampled_queries, work->num_resampled_data, i);
//            fprintf(stderr, "eval for INTERMEDIATE ... ");

            int temp_nq = work->num_resampled_queries;
            int temp_nd = work->num_resampled_data;
            work->num_resampled_queries = work->ds_query->num_data;
            work->num_resampled_data = work->ds_sample->num_data;
            resample_data_and_query(work);
            #ifdef _OPENMP
            #pragma omp parallel for
            #endif
            for(int i = 0; i < num_data; i++) {
                q_uchar_psmap(work->quantized_projected_data[i], work->ds_sample->ftr_id[i].ftr, work->pivot, work->offset, work->slice);
                char2tiny(work->quantized_projected_data[i], work->packed_qpsmap_data[i], SMAP_DIM, QUANTIZE_BIT);
            }
            double eval = EVAL_PIVOT(work, 0);
//            fprintf(stderr, "OK\n");
//            double eval = EVAL_PIVOT(work, 1);
            #if defined(USE_PD) && ((defined(USE_PD_INC) && defined(INPUT_PIVOT_FILE)) || defined(USE_PD_2))
			printf("i = %6d, eval_init = %12.8lf%%, eval = %12.8lf%%, num_accept = %8d, by_flip = %d, by_add = %8d, by_remove = %8d, add - remove = %d, INTERMEDIATE\n", i, eval_init, eval, num_accept, num_accept_by_flip, num_accept_by_add, num_accept_by_remove, num_accept_by_add - num_accept_by_remove);
            #else
			printf("i = %6d, eval_init = %12.8lf%%, eval = %12.8lf%%, num_accept = %8d, INTERMEDIATE\n", i, eval_init, eval, num_accept);
            #endif
//            fprintf(stderr, "OK\n");
//			printf("eval_1 = %12.8lf%%\n", eval_1);
            work->num_resampled_queries = temp_nq;
            work->num_resampled_data = temp_nd;
		}
        #endif
	}

    work->num_resampled_queries = work->ds_query->num_data;
    work->num_resampled_data = work->ds_sample->num_data;
    resample_data_and_query(work);
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for(int i = 0; i < num_data; i++) {
        q_uchar_psmap(work->quantized_projected_data[i], work->ds_sample->ftr_id[i].ftr, work->pivot, work->offset, work->slice);
        char2tiny(work->quantized_projected_data[i], work->packed_qpsmap_data[i], SMAP_DIM, QUANTIZE_BIT);
    }
    double eval_fin = EVAL_PIVOT(work, 0);

    #if defined(USE_PD) && ((defined(USE_PD_INC) && defined(INPUT_PIVOT_FILE)) || defined(USE_PD_2))
	printf("MARK, num_trial_AIR, %d, SMAP_DIM, %d, SMAP_NUM_PART, %d, Num_accept, %8d, by_flip = %8d, by_add, %8d, by_remove, %8d, add - remove = %d\n", num_trial_AIR, SMAP_DIM, SMAP_NUM_PART, num_accept, num_accept_by_flip, num_accept_by_add, num_accept_by_remove, num_accept_by_add - num_accept_by_remove);
    #else
	printf("MARK, num_trial_AIR, %d, SMAP_DIM, %d, SMAP_NUM_PART, %d, Num_accept, %8d\n", num_trial_AIR, SMAP_DIM, SMAP_NUM_PART, num_accept);
    #endif
	printf("Initial evaluation, %12.8lf, Final evaluation, %10.8lf\n", eval_init, eval_fin);
}


// QBP原理によるPSmapを求め，AIRによる最適化を行う．
int main(int argc, char *argv[])
{
    #ifdef _OPENMP
    #if defined(NUM_THREADS) && NUM_THREADS > 1
    omp_set_num_threads(NUM_THREADS);
    #endif
    #endif

    struct_work_for_qpsmap *work = new_work();

    #ifdef PARTITION_TYPE_CSQBP
    for(int dim = 0; dim < SMAP_DIM; dim++) {
        printf("j = %d, start = %d, num_j = %d\n", dim, work->pivot->j_start[dim], work->pivot->num_j[dim]);
    }
    #endif

    find_qpsmap_by_AIR(work);

	printf("time for real distance calc = %10.4lf\n", time_for_real_distance_calc);
	printf("time for resampling = %10.4lf\n", time_for_resampling);
	printf("time for modify = %10.4lf\n", time_for_modify);
	printf("time for eval = %10.4lf\n", time_for_evalutation);
	printf("time for computing projected distance = %10.4lf\n", time_for_computing_projected_distance);

	char *pivot_file		= PIVOT_FILE;
    write_smap_pivot(pivot_file, work->pivot);

	return 0;
}
