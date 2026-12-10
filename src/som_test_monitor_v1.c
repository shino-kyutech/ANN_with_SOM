// v8: 2次フィルタリングでQPSMAPを使用する
// v7: パラメタ（GRID_STRIDE，REFINEMENT_STEPS，NUM_K_FOR_BMU，NUM_SEED_CANDIDATES，NUM_K_FOR_FINAL_SELECTION）
//      を入力させて，検索実行する対話型
//      マクロではなく，引数とするように関数群を見直して，ライブラリを v5 から v6 に変更する．
// v6: 最終のNN選択の前にスケッチフィルタリングを挿入
//      スケッチフィルタリングによって，質問のBMU候補をGRID-STRIDE法で間引かれたユニットから選ぶ．
//      質問とユニットととの距離により候補を絞り込んでBMUのSEED候補を選ぶ．
//      SEED 候補とその周辺のユニットに格納されているデータとスケッチを用いて，NN候補を選ぶ（とりあえず，NUM_K_FOR_BMU個）
//      NN候補からNNをベクトル距離によって選択する．
// v5: このプログラムの初代バージョン（v1, ... , v4 はない）
// データをSOMを索引の一部として用いたNN検索プログラム
// 
// １．SOMを利用した索引
//     索引構築：データをそのBMUの位置に対応するバケットに格納する．
//     検索：質問のBMUを求めて，その位置に対応するバケットに格納されたデータからNNを求める．
//      精度向上のためには，質問のBMUの周辺のユニットに対応するバケットに格納されたデータも検索対象とする．
// ２．必要なもの
// (1) SOM ファイル（.som） 
// (2) データセット（.ftr）複数のftrファイルをmain関数の引数で与える．
// (3) 質問例（.ftr）
// (4) 正解情報（.csv）
// (5) BMU_BKT ファイル（.bmubkt）SOM のBMUを用いたバケットファイル（オプション）．指定しなければ，このプログラム中で作成する．
/*
somを読込む．
ピボットを読込む．
SOMユニットの重みベクトルのスケッチを求める．
データセットを読込む（ここでは，RAMに全部読み込む）．
BMU_BKT が与えられていれば，読込む（load_bmu_bkt）．
なければ，バッチ型ANN-BMU選択を用いて，全データのBMUを求め（map_dataset），bmu_bktを作る（build_bmu_bkt）．
（あまり時間がかかるようであれば，バケットは事前に作成してファイルに保存したものを使う）
質問と正解を読込む．

検索
	質問のスケッチのBMUを求める．
	ただし，最終の選択の前のSLIDE-REFINEMENTのSEEDを求めるところまで．
	BMU選択のときのSLIDE-REFINEMENTのやり方で，SEEDユニットから初めて，その周辺を訪問．
	（SEEDは複数あるので，マルチスレッドで並列処理する）
*/

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <errno.h>
#include <unistd.h>
#include <sys/resource.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "parm.h"
#include "config.h"
#include "ftr.h"
#include "sketch.h"
#include "smap.h"
#include "quick.h"
#include "bit_op.h"
#include "e_time.h"
#include "som.h"

int main(int argc, char *argv[])
{
	int num_ftr_files = argc - 1;
	char **dataset_ftr_filename = argv + 1;
    char *som_file = SOM_FILE;
	char *qr_file = QUERY_FILE;
	char *an_file = ANSWER_FILE;

    make_bitcnt_tbl(8);

    // 作成済み SOM を読み込む．
    fprintf(stderr, "load som ... ");
    som_t *som = new_som(0, 0); // weight と info は割り当てない．
    load_som_weight(som_file, som); // ファイルから読み込むときに，weight は割り当てる．
    new_som_info(som);
    int grid_x, W, grid_y, H;
    grid_x = W = som->grid_x; grid_y = H = som->grid_y;
    fprintf(stderr, "grid_x = %d, grid_y = %d\n", grid_x, grid_y);

	fprintf(stderr, "FTR_DIM = %d, PJT_DIM = %d\n", FTR_DIM, PJT_DIM);

    #ifdef PIVOT_FILE
	char *pivot_file = PIVOT_FILE;
    // スケッチのためのピボットを準備する．
	#if defined(PARTITION_TYPE_QBP)
	pivot_type *pivot = new_pivot(QBP);
	#elif defined(PARTITION_TYPE_PQBP)
	pivot_type *pivot = new_pivot(PQBP);
	#endif
	read_pivot(pivot_file, pivot);
	fprintf(stderr, "read pivot OK\n");

    // SOMユニットの重みのスケッチを求める．
    fprintf(stderr, "compute sketches for SOM weights ... ");
    som->sketch = MALLOC(sizeof(sketch_type) * grid_y * grid_x);
    #if defined(_OPENMP) && NUM_THREADS > 1
    #pragma omp parallel for
    #endif
    for(int y = 0; y < grid_y; y++) {
        for(int x = 0; x < grid_x; x++) {
            #if SOM_DATA_TYPE == DATA_DOUBLE
            SKETCH_OF(som, y, x) = data_to_sketch_double(WEIGHT_OF(som, y, x), pivot);
            #elif SOM_DATA_TYPE == DATA_FLOAT
            SKETCH_OF(som, y, x) = data_to_sketch_float(WEIGHT_OF(som, y, x), pivot);
            #elif SOM_DATA_TYPE == DATA_UINT8
            SKETCH_OF(som, y, x) = data_to_sketch(WEIGHT_OF(som, y, x), pivot);
            #endif
        }
    }
    fprintf(stderr, "OK\n");
    #endif

    // 複数に分かれた特徴データファイル対応の読込の準備（質問の正解のデータに対するBMUを求めるために使用する）
    // あらかじめ全部読み込む（FTR_ON_MAIN_MEMORY）か2次記憶に置いたまま（FTR_ON_SECONDARY_MEMORY）
    #ifdef FTR_ON_MAIN_MEMORY
    struct_dataset *ds_dataset = read_dataset_n(num_ftr_files, dataset_ftr_filename);
    int num_data = ds_dataset->num_data;
    printf("read dataset file (%s ... ) OK. the number of data = %d\n", dataset_ftr_filename[0], ds_dataset->num_data);
    // idx 番目のデータは ds_dataset->ftr_id[idx].ftr 
    #else
    fprintf(stderr, "open ftr files (filename = %s, num_files = %d)\n", dataset_ftr_filename[0], num_ftr_files);
    int block_size = 1; // 連続読込みはしない
    struct_multi_ftr *mf = open_multi_ftr(num_ftr_files, dataset_ftr_filename, block_size);
    int num_data = mf->num_data;
    // idx 番目のデータは，get_next_ftr_id_from_multi_ftr(mf, &idx, 0, num_candidates)->ftr
    // ただし，読み込んだもののバッファは，open_multi_ftr で確保した mf->ftr_id なので，このメモリを使いまわししないこと
    #endif

    char *sketch_file = SKETCH_FILE;
    sketch_type *sketch = MALLOC(sizeof(sketch_type) * num_data);
    load_sketch(sketch_file, sketch, num_data);

    int *bmu_idx_sorted = MALLOC(sizeof(int) * num_data);
    int *bkt = MALLOC(sizeof(int) * (H * W + 2));

    #ifdef BMU_BKT_FILE
    load_bmu_bkt(BMU_BKT_FILE, num_data, H * W, bmu_idx_sorted, bkt);
    #else

    #ifndef GRID_STRIDE_AT_MAPPING
    #define GRID_STRIDE_AT_MAPPING 4
    #define REFINEMENT_STEPS_AT_MAPPING 2
    #endif

    // データのbmuを求める．
    int *bmu_idx = MALLOC(sizeof(int) * ds_dataset->num_data);
    map_dataset(som, ds_dataset, pivot, bmu_idx, GRID_STRIDE_AT_MAPPING, REFINEMENT_STEPS_AT_MAPPING);
    // bmuによるバケット表を作成する
    build_bmu_bkt(bmu_idx, ds_dataset->num_data, H * W, bmu_idx_sorted, bkt);
    fprintf(stderr, "build_bmu_bkt OK\n");
    // これ以降では，bmu_idx は不要なので，ここでFREEしてよい．
    #endif

    // BMU-BKT の統計情報を表示する．
    stats_bmu_bkt(num_data, H * W, bkt);

    // BMU-BKT のバケットの重心を求める．空のときは，SOMの重みベクトルにする．
    #ifdef USE_CENTER_BKT
    ftr_element_type **center = MALLOC(sizeof(ftr_element_type *) * H * W);
    for(int idx = 0; idx < H * W; idx++) {
        center[idx] = MALLOC(sizeof(ftr_element_type) * FTR_DIM);
        if(bkt[idx] == bkt[idx + 1]) {
            // バケットが空
            for(int m = 0; m < FTR_DIM; m++) center[idx][m] = som->weight[idx][m];
            continue;
        }
        double sum[FTR_DIM] = {0};
        for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
            int j = bmu_idx_sorted[i];
            ftr_element_type *ftr;
            #ifdef FTR_ON_MAIN_MEMORY
            ftr = ds_dataset->ftr_id[j].ftr;
            #else
            ftr = get_next_ftr_id_from_multi_ftr(mf, &j, 0, 1)->ftr; 
            #endif
            for(int m = 0; m < FTR_DIM; m++) { sum[m] += ftr[m]; }
        }
        // 大きさを500に正規化する．
        double norm = 0;
        for(int m = 0; m < FTR_DIM; m++) {
            norm += sum[m] * sum[m];
        }
        double ratio = 500 / sqrt(norm);
        for(int m = 0; m < FTR_DIM; m++) { center[idx][m] = lrint(ratio * sum[m]); }
    }
    #endif

    #ifdef SMAP_PIVOT_FILE
    // 2次フィルタリングで sketch ではなく，qpsmap を使用する

    // QPSMAPのピボット読込み
    char *smap_pivot_file = SMAP_PIVOT_FILE;
    smap_pivot_type *smap_pivot = new_smap_pivot(PQBP);
    read_smap_pivot(smap_pivot_file, smap_pivot);

    // 保存された qpsmap を読込む．
    tiny_int (*packed_qpsmap_data)[PACKED_QPSMAP_SIZE]; // 圧縮形式の量子化射影像はデータのみ．質問は量子化していない射影像だけを使用する．
    packed_qpsmap_data = MALLOC(sizeof(tiny_int) * PACKED_QPSMAP_SIZE * num_data);
	fprintf(stderr, "malloc packed quantized images of data OK.\n");
	use_system("VmSize");
    char *qpsmap_file = QPSMAP_FILE;
    qpsmap_header qpsmap_hd;
    FILE *fp_qpsmap = fopen(qpsmap_file, "r");
    if(!fp_qpsmap) {
        fprintf(stderr, "cannot open qpsmap file = %s\n", qpsmap_file);
        return -1;
    }
    double offset[SMAP_DIM], slice[SMAP_DIM]; // 2nd filtering で用いる qpsmap のためのパラメタ
    if(!read_qpsmap(&qpsmap_hd, offset, slice, (tiny_int *)packed_qpsmap_data, num_data, fp_qpsmap)) {
        return -1;
    }
	fprintf(stderr, "read qpsmap (packed quantized images) of data OK.\n");
    fclose(fp_qpsmap);

    #ifdef QPSMAP_ARRANGEMENT_ASIS
    tiny_int (*temp)[PACKED_QPSMAP_SIZE]; // 圧縮形式の量子化射影像はデータのみ．質問は量子化していない射影像だけを使用する．
    temp = MALLOC(sizeof(tiny_int) * PACKED_QPSMAP_SIZE * num_data);
    fprintf(stderr, "qpsmap arrangement is as is. Sorting in bmu_idx order ... ");
    for(int i = 0; i < num_data; i++) {
        memcpy(temp[i], packed_qpsmap_data[bmu_idx_sorted[i]], sizeof(tiny_int) * PACKED_QPSMAP_SIZE);
    }
    FREE(packed_qpsmap_data, sizeof(tiny_int) * PACKED_QPSMAP_SIZE * num_data);
    packed_qpsmap_data = temp;
    fprintf(stderr, "OK\n");
    #endif

    #endif

    // 質問とその正解情報を準備する．
    int num_queries;
	struct_dataset *ds_query = read_dataset_n(1, &qr_file);
	num_queries = ds_query->num_data;
    printf("read query file (%s) OK. the number of queries = %d\n", qr_file, num_queries);
    answer_type_NN *correct_answer = read_correct_answer_NN(an_file, num_queries);
    printf("read correct answer (%s) OK. \n", an_file);

    #ifndef MAX_NUM_CANDIDATES
    #define MAX_NUM_CANDIDATES 500000
    #endif
    // フィルタリングやSEED選択で用いる候補を格納する配列を準備する．
    static answer_type *candidates = NULL;
    if(candidates == NULL) candidates = MALLOC(sizeof(answer_type) * MAX_NUM_CANDIDATES);

//    #ifdef SKETCH_FILTERING_BEFORE_FINAL_SELECTION
//    static kNN_buffer *knn = NULL;
//    if(knn == NULL) knn = new_kNN_buffer(NUM_K_FOR_BMU);
//    #endif

    // 各質問のNNを求める
	FILE *fp = stdin;
	char line[4000], *cmdline, *file_name;

    #ifndef STACK_SIZE
    #define STACK_SIZE 10
    #endif
	FILE *fp_stack[STACK_SIZE]; 
	int fp_stack_top = 0;

	#ifdef INPUT_HYPER_PARAMETER
	if((fp_stack[0] = fopen(INPUT_HYPER_PARAMETER, "rb")) NULL) {
		fprintf(stderr, "cannot open %s\n", INPUT_HYPER_PARAMETER);
		return -1;
	}
	#else
	fp_stack[0] = stdin;
	#endif

    int grid_stride_at_sketch_filtering = 5;            // 最初のスケッチフィルタリング     ユニットの間引き間隔（で質問との非対称距離で選択するとき）
    int num_candidates_by_sketch_filtering = 100;         //                                スケッチフィルタリングで選択する候補数
    int num_seed_candidates = 6;                        // SEED候補数（最初のスケッチフィルタリングで選択した候補からユニット重みとの距離で選択する候補）
//  int num_candidates_by_refinement_using_sketch;	// 
    int refinement_steps = 3;                           // SEED候補を選び直すとき，最終選択前に候補を
    int num_candidates_before_final_selection = 100;      // SEED候補とその周辺のバケットから非対称距離（priority）によって選択する最終の候補数（そこから最後にNNを選択する）
	char *prompt[] = { "grid_stride", "nc(1st sketch_filtering)", "num_seeds", "refinement_steps", "nc_final(final sketch filtering)" }; 		// 入力プロンプト
	char *comfirm = "\"q\" to quit, any other to re-enter: ";
	int *p_prm[] = {
        &grid_stride_at_sketch_filtering, 
        &num_candidates_by_sketch_filtering, 
        &num_seed_candidates,
        &refinement_steps,
        &num_candidates_before_final_selection };				// 受け取るパラメタ変数のポインタ
	int num_prm = sizeof(p_prm) / sizeof(p_prm[0]);	// パラメタ数

    while(1) {
    	int pn = 0;	// 入力完了したパラメタ数
    	while(pn < num_prm) {
	    	FILE *fp = fp_stack[fp_stack_top];
    		if(fp == stdin) fprintf(stderr, "%s (default = %d) = ", prompt[pn], *(p_prm[pn]));
    		cmdline = fgets(line, 900, fp);
    		if(fp != stdin) fprintf(stderr, "line = %s\n", line); // ファイルからの入力をエコーバック
	        if(cmdline == NULL) {				// EOF 
				if(fp_stack_top == 0) break;	// トップレベルなら終了（この後どうするかに注意）
				fclose(fp);
				fp_stack_top--;					// 一つ上のファイルに戻す
				pn = 0; 						// 最初のパラメタからやり直す
				continue;
			}
			if(line[0] == '<') {	// 入力を切り替える
				for(file_name = line + 1; *file_name == ' '; file_name++);	// '<' に続く空白をスキップ
				file_name[strlen(file_name) - 1] = 0;						// 行末の '\n' を除去
				FILE *fp_temp;
				if(( fp_temp = fopen(file_name, "r")) == NULL) {
					fprintf(stderr, "Cannot open, file = %s\n", file_name);
				} else if(fp_stack_top < STACK_SIZE - 1) {
					fp_stack[++fp_stack_top] = fp = fp_temp;	// ファイルをスタックに積む
				} else {
					fprintf(stderr, "fp stack overflow!\n");
				}
				pn = 0; // 最初のパラメタからやり直す
				continue;
			}
			if(line[0] != '\n') { // 改行のみ -> 直前の値
                char *endptr;
                long val = strtol(line, &endptr, 10);
                if(endptr == line) {
                    fprintf(stderr, "invalid input\n");
                    continue;
                }
                if(val < 0) {				// 負の値が来たら終了
                    if(pn > 0) { pn = 0; continue; }
                    if(fp_stack_top == 0) break;	// トップレベルなら終了（この後どうするかに注意）
                    fclose(fp);
                    fp_stack_top--;					// 一つ上のファイルに戻す
                    pn = 0; 						// 最初のパラメタからやり直す
                    continue;
                }
    	        *(p_prm[pn]) = (int)val;
            } 
	        if(fp == stdin) fprintf(stderr, "%s = %d\n", prompt[pn], *(p_prm[pn]));
            pn++;
		}
		if(pn != num_prm) {
            fprintf(stderr, "quit ? (y/n) ");
            if(getchar() == 'y') break;
            continue;
        }
		if(fp == stdin) {
			// 	入力されたパラメータを表示して確認して，続行か，入力し直すか？（stdin のときのみ）	
			fprintf(stderr, "run with");
			for(int i = 0; i < num_prm; i++) fprintf(stderr, " %s = %d", prompt[i], *(p_prm[i]));
			fprintf(stderr, "\n");
			fprintf(stderr, "%s ", comfirm);
		}
		cmdline = fgets(line, 900, fp);
		if(line[0] == 'q') break;
		if(line[0] != '\n') continue; // 以下を実行しないで，入力ループに戻る．

        // =======================================
        // 入力されたパラメタで以下を実行する．
        // =======================================
        fprintf(stderr, "Before execution\n");
        use_system("VmSize");
        #ifdef ENABLE_STATS
        SOMStage dummy_schedule = { .epochs = 1, .num_inputs = num_queries, .eta0 = 0, .sigma0 = 0 };
        reset_stats(dummy_schedule, som->grid_x, som->grid_y);
        STATS_RECORD.enable_distance_computation_count = 1;
        #endif
        kNN_buffer *knn = new_kNN_buffer(num_candidates_before_final_selection);

        #ifdef SMAP_PIVOT_FILE
        smap_element_type q_smap[SMAP_DIM]; // 質問のSMAP射影像 q_smap （質問ごとに射影像を作成する．∵検索コストに含める必要がある）
        unsigned int table[SMAP_DIM][1 << QUANTIZE_BIT];  // 非圧縮表現のデータの射影距離計算のための表．
        #ifdef QUANTIZE_MIXED_MOD3
            #ifdef USE_PACKED_6BIT
            unsigned int table_for_packed[44][64]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
            #else
            unsigned int table_for_packed[(SMAP_DIM + 2) / 3][256]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
            #endif
        #elif defined(USE_PACKED_3BIT) || defined(USE_PACKED_6BIT)
            unsigned int table_for_packed[(SMAP_DIM * QUANTIZE_BIT + QUANTIZE_BIT * TABLE_UNIT - 1)/ (QUANTIZE_BIT * TABLE_UNIT)][1 << QUANTIZE_BIT * TABLE_UNIT]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
        #else
            unsigned int table_for_packed[SMAP_DIM * QUANTIZE_BIT / 8][256]; // 圧縮形式のqpsmapと質問の射影距離のための表関数
        #endif
        #endif

        struct timespec tp1, tp2;
        clock_gettime(CLOCK_METHOD, &tp1);
        int recall = 0;
        int num_visited_units_at_second_filtering = 0;    // 最終のNN選択前のフィルタリングで訪問したユニット数
        int num_priority = 0;    // 最終のNN選択前のフィルタリングでの priority 計算回数（訪問したバケット内のデータ数の合計）
        int num_visited_units_at_final_NN_selection = 0; // 最終のNN選択時に訪問したユニット（バケット）数．
        int num_probed_ftr = 0; // 最終のNN選択時に距離計算したデータ数（距離計算回数と一致するはず）
        for(int q = 0; q < num_queries; q++) {
            ftr_element_type *qr_ftr = ds_query->ftr_id[q].ftr; // 質問データ
            bmu_result_t dummy = { (grid_t){.x = -1, .y = -1}, .qe = UINT_MAX }; // ここでは，正答率は調べない．（ただし，map_dataset で調べている場合は，注意が必要かも）
            #ifndef SMAP_PIVOT_FILE
                struct_query_sketch qs;
                static query_type query = {.query_num = 0, .ftr = NULL};
                query.query_num++;
                query.ftr = qr_ftr;
//                #ifdef SCORE_P_1ST
//                set_query_sketch_p(&qs, &query, pivot, 0.1 * SCORE_P_1ST);
//                #else
                set_query_sketch(&qs, &query, pivot);
//                #endif
            #else
				// 質問毎に非対称距離計算のための準備をしておく．
				// 2nd filtering のためのデータの圧縮形式の qpsmap との射影距離を計算するための表関数 table_for_packed を作る．
                psmap(q_smap, qr_ftr, smap_pivot); // 質問（ftr）の smap 射影像 q_smap を求める．
                make_table_for_query_p(q_smap, table, offset, slice, 0.1 * SCORE_P_2ND); // 射影像を用いて，射影距離計算の表 table を作成する．
                make_table_for_packed_data(table, table_for_packed, offset, slice); // 圧縮表現データのための表 table_for_packed を作成する．
                
                // 非対称距離の計算は，次のように行う．
                // dist_type p_dist = projected_dist_packed_table(table_for_packed, packed_qpsmap_data[j]);
            #endif


            // スケッチフィルタリングで num_candidates_by_sketch_filtering 個の候補ユニットを求める．
            select_candidates_by_sketch_filtering(som, qr_ftr, pivot, grid_stride_at_sketch_filtering, num_candidates_by_sketch_filtering, candidates, refinement_steps, dummy);

            // 上で選んだ num_candidates_by_sketch_filtering 個の候補ユニットから，実距離によって上位 num_seed_candidates 個のユニットを選ぶ．
            // 【検討事項】ここでの選択に，ユニットの重みベクトルとの距離ではなく，バケット内のデータの重心（大きさは正規化）との距離にしてみてはどうか？
            // 【検討結果】かえって悪くなるみたい．
            #ifndef USE_CENTER_BKT
            select_seed_candidates(som, qr_ftr, candidates, num_candidates_by_sketch_filtering, num_seed_candidates);
            #else
            for(int i = 0; i < num_candidates_by_sketch_filtering; i++) {
                if(candidates[i].data_num < 0) {
                    candidates[i].dist = UINT_MAX;
                } else {
                    candidates[i].dist = distance(center[candidates[i].data_num], qr_ftr, FTR_DIM);
                }
            }
            quick_sort_answer(candidates, 0, num_candidates_by_sketch_filtering - 1);
            #endif
            // 上の選択では，grid_stride >= 2 のときは，間引かれたユニットだけから選択しているので，バケット内のデータを走査する前に，SEED候補ユニットの周辺を調べてSEED候補を選び直す．
            // この refine_seeds で選び直すと，Recallは悪化する．（∵カバーしている範囲が狭くなっているため，SLIDE-REFINEMENTの効果が弱くなる）
            // 【重要】ということなので，この処理の導入は保留
//            if(grid_stride_at_sketch_filtering >= 2) 
//            refine_seeds(som, qr_ftr, candidates, num_seed_candidates, refinement_steps);

            // 上で選んだ num_seed_candidates 個の SEED 候補とその周辺のユニットのバケットに格納されているデータから
            // スケッチの priority によって上位 num_candidates_before_final_selection 個を求める．
            // これによって，実際に距離を調べるデータ数を減らすことができるが，用いているスケッチの選別能力があまり高くないので，
            // Recallを維持するためには， num_candidates_before_final_selection をあまり小さくできない．
            // Double-Filtering で用いていたように，スケッチではなく，もう少し選別能力が高い QPSMAP を用いる方が良いと思われる．

            // 重複訪問を避けるために，訪問済みのユニットを記録する準備．
            static visited_t *vtbl = NULL;
            static int tbl_size = 0;
            if(vtbl == NULL) {
                vtbl = new_visited_table(H * W);
                tbl_size = H * W;
            } else if(H * W > tbl_size) {
                free_visited_table(vtbl);
                vtbl = new_visited_table(H * W);
                tbl_size = H * W;
            }
            CLEAR_VISITED(vtbl);

//          #ifdef SKETCH_FILTERING_BEFORE_FINAL_SELECTION
///*
                make_empty_kNN_buffer(knn);
                for(int c = 0; c < num_seed_candidates; c++) {
                    int idx = candidates[c].data_num;
                    if(idx < 0) continue;
                    for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                        int j = bmu_idx_sorted[i];
                        #ifndef SMAP_PIVOT_FILE
                            dist_type d = priority(sketch[j], &qs);
                        #else
//                            #ifdef QPSMAP_ARRANGEMENT_ASIS
//                            dist_type d = projected_dist_packed_table(table_for_packed, packed_qpsmap_data[j]);
//                            #else
                            dist_type d = projected_dist_packed_table(table_for_packed, packed_qpsmap_data[i]);
//                            #endif
                        #endif
                        answer_type ans = {.data_num = j, .dist = d};
                        push_kNN_buffer(&ans , knn);
                    }
                    SET_VISITED(vtbl, idx);
                    num_visited_units_at_second_filtering++;
                    num_priority += bkt[idx + 1] - bkt[idx];
                    int cx = IDX_TO_X(som->grid_x, candidates[c].data_num);
                    int cy = IDX_TO_Y(som->grid_x, candidates[c].data_num);
                    // (cy, cx) の周辺のユニットに対応するバケットに格納されているデータを調べる．
                    int steps = refinement_steps;
                    for(int dy = -steps; dy <= steps; dy++) {
                        int y = (cy + dy + H) % H; // トーラス対応
                        for(int dx = -steps; dx <= steps; dx++) {
                            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                            int x = (cx + dx + W) % W; // トーラス対応
                            int idx = IDX_OF_Y_X(W, y, x);
                            if(IS_VISITED(vtbl, idx)) continue;
                            SET_VISITED(vtbl, idx);
                            for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                                int j = bmu_idx_sorted[i];
                                #ifndef SMAP_PIVOT_FILE
                                    dist_type d = priority(sketch[j], &qs);
                                #else
//                                    #ifdef QPSMAP_ARRANGEMENT_ASIS
//                                    dist_type d = projected_dist_packed_table(table_for_packed, packed_qpsmap_data[j]);
//                                    #else
                                    dist_type d = projected_dist_packed_table(table_for_packed, packed_qpsmap_data[i]);
//                                    #endif
                                #endif
                                answer_type ans = {.data_num = j, .dist = d};
                                push_kNN_buffer(&ans , knn);
                            }
                            num_visited_units_at_second_filtering++;
                            num_priority += bkt[idx + 1] - bkt[idx];
                        }
                    }
                }
                final_flush_kNN_buffer(knn);

                // 最終のNN選択
                dist_type min_dist = UINT_MAX;
                int nn = -1;

                for(int c = 0; c < num_candidates_before_final_selection; c++) {
                    int j = knn->buff[c].data_num;
                    if(j < 0) continue;
                    #ifdef FTR_ON_MAIN_MEMORY
                    dist_type d = distance(qr_ftr, ds_dataset->ftr_id[j].ftr, FTR_DIM);
                    #else
                    ftr_element_type *ftr = get_next_ftr_id_from_multi_ftr(mf, &j, 0, 1)->ftr; 
                    dist_type d = distance(qr_ftr, ftr, FTR_DIM);
                    #endif
                    if(d < min_dist) {
                        min_dist = d;
                        nn = j;
                    }
                }
// */
/*            #else
                dist_type min_dist = UINT_MAX;
                int nn = -1;
                for(int c = 0; c < num_seed_candidates; c++) {
                    int idx = candidates[c].data_num;
                    if(idx < 0) continue;
                    for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                        int j = bmu_idx_sorted[i];
                        #ifdef FTR_ON_MAIN_MEMORY
                        dist_type d = distance(qr_ftr, ds_dataset->ftr_id[j].ftr, FTR_DIM);
                        #else
                        ftr_element_type *ftr = get_next_ftr_id_from_multi_ftr(mf, &j, 0, 1)->ftr; 
                        dist_type d = distance(qr_ftr, ftr, FTR_DIM);
                        #endif
                        if(d < min_dist) {
                            min_dist = d;
                            nn = j;
                        }
                    }
                    SET_VISITED(vtbl, idx);
                    num_visited_units_at_final_NN_selection++;
                    num_probed_ftr += bkt[idx + 1] - bkt[idx];
                    int cx = IDX_TO_X(som->grid_x, candidates[c].data_num);
                    int cy = IDX_TO_Y(som->grid_x, candidates[c].data_num);
                    // (cy, cx) の周辺のユニットに対応するバケットに格納されているデータからNNを求める．
                    int steps = refinement_steps;
                    for(int dy = -steps; dy <= steps; dy++) {
                        int y = (cy + dy + H) % H; // トーラス対応
                        for(int dx = -steps; dx <= steps; dx++) {
                            if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み
                            int x = (cx + dx + W) % W; // トーラス対応
                            int idx = IDX_OF_Y_X(W, y, x);
                            if(IS_VISITED(vtbl, idx)) continue;
                            SET_VISITED(vtbl, idx);
                            num_visited_units_at_final_NN_selection++;
                            num_probed_ftr += bkt[idx + 1] - bkt[idx];
                            for(int i = bkt[idx]; i < bkt[idx + 1]; i++) {
                                int j = bmu_idx_sorted[i];
                                #ifdef FTR_ON_MAIN_MEMORY
                                dist_type d = distance(qr_ftr, ds_dataset->ftr_id[j].ftr, FTR_DIM);
                                #else
                                ftr_element_type *ftr = get_next_ftr_id_from_multi_ftr(mf, &j, 0, 1)->ftr; 
                                dist_type d = distance(qr_ftr, ftr, FTR_DIM);
                                #endif
                                if(d < min_dist) {
                                    min_dist = d;
                                    nn = j;
                                }
                            }
                        }
                    }
                }
//            #endif
*/
            // 求めたNNが正解かどうかを調べる
            if(nn == correct_answer[q].data_num[0] || min_dist == correct_answer[q].dist[0]) {
                recall++;
            }
        }
        clock_gettime(CLOCK_METHOD, &tp2);

        fprintf(stderr, "After execution\n");
        use_system("VmSize");

        // 後始末
        free_kNN_buffer(knn);
        double search_cost = e_time(&tp1, &tp2);
        fprintf(stderr, "done with");
        for(int i = 0; i < num_prm; i++) fprintf(stderr, " %s = %d", prompt[i], *(p_prm[i]));
        fprintf(stderr, "\n");
        #ifdef SCORE_P_1ST
        printf("Recall = %d (%.2lf%%), Cost = %.2lf (%.2lf (ms/q))", recall, 100.0 * recall / num_queries, search_cost, 1000.0 * search_cost / num_queries);
        printf(": SCORE_P_1ST = %d, SCORE_P_2ND = %d\n", SCORE_P_1ST, SCORE_P_2ND);
        #else
        printf("Recall = %d (%.2lf%%), Cost = %.2lf (%.2lf (ms/q))\n", recall, 100.0 * recall / num_queries, search_cost, 1000.0 * search_cost / num_queries);
        #endif
        printf("number of visited units at second filtering = %d (%.2lf), number of priority computation = %d (%.2lf)\n", 
            num_visited_units_at_second_filtering, (double)num_visited_units_at_second_filtering / num_queries,
            num_priority, (double)num_priority / num_queries);
        printf("number of  visited units (buckets) = %d (%.2lf), number of probed data = %d (%.2lf)\n", 
            num_visited_units_at_final_NN_selection, (double)num_visited_units_at_final_NN_selection / num_queries,
            num_probed_ftr, (double)num_probed_ftr / num_queries);
        print_stats();
    }
    #ifdef PIVOT_FILE
    free_pivot(pivot);
    #endif
    #ifndef BMU_BKT_FILE
    FREE(bmu_idx, sizeof(int) * num_data);
    #endif
    FREE(bmu_idx_sorted, sizeof(int) * num_data);
    FREE(bkt, sizeof(int) * (H * W + 2));

    #ifdef FTR_ON_MAIN_MEMORY
    free_dataset(ds_dataset);
    #else
    close_multi_ftr(mf);
    #endif

    free_dataset(ds_query);
    free_correct_answer_NN(correct_answer, num_queries);
    free_som(som);

    return 0;
}
