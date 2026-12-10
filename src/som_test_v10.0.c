// v10.0: SOMのテスト（BMU選択の実験）をするための会話型モニター化版
// v8: SOM用ライブラリ統合対応（som.h, som.c）
// v7: MNIST 以外（PUBMED23, DEEP1B, ... ) 対応
//     学習（som_train_vxx.c）やライブラリ（som_vxx.c, som_vxx.h）は，v5 なので注意
// v6: バッチ処理（スケッチのGraycode順ソートを用いるヒルベルト森（風）のフィルタリングを使用）
// v5: スケッチフィルタリングに列挙法を用いるオプションを設けた．
// ただし，列挙法のフィルタリングではシングルスレッドのみを用いること．ENUMERATION_BY_SINGLE_THREAD_ONLY を定義しておくこと．
// v4: マップにバッチ処理モードを設けた．
// v2: 学習済み保存SOMをloadし，それにテストデータを与えてマップを作る．
//   som_train_v2 としたので，それに伴う関数群やマクロ制御に対応するように．
// ただし，BMU検索を，通常の全数走査かスケッチを用いた近似NN検索によるBMU選択を用いる（オプションで切替）

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <ctype.h>
#include <signal.h>
#include "ftr.h"
#include "rng.h"
#include "e_time.h"
#include "som.h"
#include "sketch.h"
#include "bit_op.h"

#ifdef INPUT_BMU_FILE
bmu_result_t pre_true_bmu;   // 事前に求めておいた BMU を代入しておいて，select_bmu や select_bmu_by_sketch での評価で使用する．
#endif
/*
プログラムの起動時にしか設定できないもの
    som_data_type
        スケッチに変換関数で用いる距離関数はSOM_DATA_TYPEによって条件付きコンパイルで対応する関数に切り替えるようになっている．
        double => data_to_sketch_double, char => data_to_sketch, float =>  data_to_sketch_float
    訓練例データセットの指定
        複数ファイルに分割されているものからの読込む
        main関数の引数として与える
    ピボット
        最初にPIVOT_FILEが定義されていれば，そのファイルからピボット定義を読込んで準備する．
        ピボットの途中変更は認めない．
        ピボット定義を読込んでいるがSKを用いないでも検索できるようにする．
    MNIST以外のデータセットへの対応（要確認）（当面MNISTのみで行う）
        ラベル付きデータからの合成を前提としているみたい．
    入力数と正解例（後から変更はできない）
    SOM
        テストに用いるSOMも変更できないようにした．
        ※ 変更できるようにしたいが，訓練例とそのSOMに対する正解例も同時に変更できるようにするのは大変なので
モニターで変更して設定できるもの
    BMU選択のためのパラメータ
        grid_stride             // 多段法のときは，第1段目での間引い間隔を g のときには， -g
        num_seed_candidates,    // 単段法では，最終のLS-REFINEMENTに渡すSEEDの個数，多段法では，各段で求める次の段のためのSEED数
        num_k,                  // スケッチを用いるときのフィルタリングで求める候補数（num_seedsより大きくすること）
                                // スケッチを用いないときは 0 とすること
        refinement_steps        // 最終のLS-REFINEMENTのrefinement_steps

v9 から削除した機能
    SHUFFLE_WEIGHTS（重みは集合としては同じだがグリッド上の配置がランダムのとき）
    INPUT_SOM_INFO_FILE（前回の訓練時やテスト時の情報（BMU選択回数，ラベル情報など）を引き継ぐ）
    !INPUT_BMU_FILE（正解のBMUが与えられていないときは内部でBF_BMUを用いて正解を求める）（必ず与えないと使えないようにした）
*/

int main(int argc, char *argv[]) {
//    signal(SIGINT, SIG_IGN);   // Ctrl+C を無視
//    signal(SIGTSTP, SIG_IGN);  // Ctrl+Z を無視
    // 1) テストデータ読み込み（複数の ftr ファイルからの読込みに対応）
    // （注意）MNISTの提供の学習用データ:    mnist_00.ftr, ... , mnist_05.ftr （各10,000件）
    //                   テスト用データ:    mnist_06.ftr （10,000件）
    //    学習用データから合成したデータ:    mnist_07.ftr, ... , mnist_99.ftr （各10,000件）
    // 実行時には，これらから連続する複数（一つでも可）のファイルのデータから合成してテストデータとして用いる．
    // 現状は，MNISTからの合成データのみに対応
    #if SOM_DATA_TYPE == DATA_DOUBLE
    fprintf(stderr, "SOM_DATA_TYPE = double, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_FLOAT
    fprintf(stderr, "SOM_DATA_TYPE = float, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #elif SOM_DATA_TYPE == DATA_UINT8
    fprintf(stderr, "SOM_DATA_TYPE = uint8, sizeof(som_data_t) = %lu\n", sizeof(som_data_t));
    #else
    #error "Unknown SOM_DATA_TYPE"
    #endif

    #if defined(_OPENMP) && NUM_THREADS > 1
    omp_set_num_threads(NUM_THREADS);
    #endif
	int num_ftr_files = argc - 1;
	char **ftr_filename = argv + 1;
	struct_dataset *ds_test; // uchar のデータをそのまま読み込んだもの．
	ds_test = read_dataset_n(num_ftr_files, ftr_filename); // すべての ftr ファイルを読み込む．
    fprintf(stderr, "read dataset for test OK: %s, ... , %s, total number of train data = %d\n", ftr_filename[0], ftr_filename[num_ftr_files - 1], ds_test->num_data);
    #ifdef MNIST
    // ラベル別に参照できるように ref_list を作る．
    ref_list *label_ref = make_label_reference(ds_test);
    fprintf(stderr, "make_label_reference OK\n");
    #else
    // ラベル情報がないデータセットでは ref_list を NULL にする．
    // この部分は未確認
    ref_list *label_ref = NULL;
    fprintf(stderr, "make_label_reference is set to be NULL\n");
    #endif
    fprintf(stderr, "mixing weight w1 : 1 (%d <= w1 <= %d)\n", W1_MIN, W1_MAX);
    work_for_mixing_data *work_test = new_work_for_mixing_data(ds_test, label_ref, W1_MIN, W1_MAX);
    #ifdef MNIST
    fprintf(stderr, "mixing mode = %d: %s\n", MIX_MODE, (MIX_MODE == 0 ? "same label" : (MIX_MODE == 1 ? "diffent label" : "any label")));
    set_mode_of_mixing_data(work_test, MIX_MODE); // mix data with same label
    #endif
    set_rng_for_mixing_data(work_test, SEED);

    struct timespec tp1, tp2;
    int grid_x, grid_y, W, H;

    // 作成済みSOMを読み込んでテストの準備をする．
    fprintf(stderr, "load som ... ");
    clock_gettime(CLOCK_METHOD, &tp1);
    som_t *som = new_som(0, 0); // weight と info は割り当てない．
    load_som_weight(INPUT_SOM_FILE, som); // ファイルから読み込むときに，weight は割り当てる．
    new_som_info(som);
    grid_x = W = som->grid_x; grid_y = H = som->grid_y;
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

    // 参考のためEdge統計を求めて表示する．
    Stats s = compute_neighbor_stats(som->weight, grid_y, grid_x); 
    print_neighbor_stats(&s);

    // BMU正答率（recall）を求めるため正解情報を読込む
    #ifndef INPUT_BMU_FILE
        #error "INPUT_BMU_FILE for Correct BMU for inpus should be defined!"
    #endif
    bmu_result_t *input_bmu = MALLOC(sizeof(bmu_result_t) * NUM_TEST);
    load_bmu(INPUT_BMU_FILE, input_bmu, NUM_TEST, W1_MIN, W1_MAX, MIX_MODE, SEED);
    
    // スケッチのためのピボット定義を読込む．
    // スケッチを用いないでBMU探索をするときは，num_k（スケッチフィルタリングで求める候補数）に0を指定する． 
    #ifndef PIVOT_FILE
    #error "PIVOT_FILE is not defined!"
    #endif
    #if defined(PARTITION_TYPE_QBP)
    pivot_type *pivot = new_pivot(QBP);
    #elif defined(PARTITION_TYPE_PQBP)
    pivot_type *pivot = new_pivot(PQBP);
    #endif
    read_pivot(PIVOT_FILE, pivot);
    fprintf(stderr, "read pivot OK\n");

    // SOMの重みベクトルのスケッチを計算する．
    clock_gettime(CLOCK_METHOD, &tp1);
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
    clock_gettime(CLOCK_METHOD, &tp2);
    fprintf(stderr, "done in %.4lf sec.\n", e_time(&tp1, &tp2));

    #ifdef FILTERING_BY_SKETCH_ENUMERATION_C2N
        #erroe "FILTERING_BY_SKETCH_ENUMERATION_C2N is not supported!"
    #endif

    // 各質問のNNを求める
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
    // Default のパラメータ（スクリプト起動時に設定）

    int grid_stride = GRID_STRIDE_EFFECTIVE;            // 多段法のときは，第1段目での間引い間隔を g のときには， -g
    int num_seed_candidates = NUM_SEED_CANDIDATES;      // 単段法では，最終のLS-REFINEMENTに渡すSEEDの個数，多段法では，各段で求める次の段のためのSEED数
//    double initial_seed_multiplier = INITIAL_SEED_MULTIPLIER; // 現在は "som.c" にある外部変数
    extern double initial_seed_multiplier;
    int seed_multiplier = INITIAL_SEED_MULTIPLIER;      // multiplier の10倍を与える．
    int num_k = NUM_K_FOR_BMU;                          // スケッチを用いるときのフィルタリングで求める候補数（num_seedsより大きくすること）
    int refinement_steps = REFINEMENT_STEPS_EFFECTIVE;  // 最終のLS-REFINEMENTのrefinement_steps 

    char *prompt[] = { "grid_stride", "num_seed_candidates", "initial_seed_multiplier * 10", "num_k", "refinement_steps" }; 		// 入力プロンプト
	char *comfirm = "\"q\" to quit, any other to re-enter: ";
	int *p_prm[] = {
        &grid_stride, 
        &num_seed_candidates, 
        &seed_multiplier, 
        &num_k, 
        &refinement_steps };				// 受け取るパラメタ変数のポインタ
	int num_prm = sizeof(p_prm) / sizeof(p_prm[0]);	// パラメタ数

    while(1) {
    	int pn = 0;	// 入力完了したパラメタ数
        FILE *fp;
    	while(pn < num_prm) {
	    	fp = fp_stack[fp_stack_top];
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
            if(line[0] == 'q') {
                pn = num_prm;
                break;
            } else if(line[0] == '<') {	// 入力を切り替える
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
            if(fp != stdin) {
                char *p = line;
                while(*p && isspace((unsigned char)*p)) p++;
                if(*p == '\0') continue;  // ファイル入力の空行を無視
            }
			if(line[0] != '\n') { // 改行のみ -> 直前の値
                char *endptr;
                long val = strtol(line, &endptr, 10);
                if(endptr == line) {
                    fprintf(stderr, "invalid input\n");
                    continue;
                }
                if(line[0] == 'q') {				// q が来たら終了（この修正は間違い）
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
            // stdin の場合だけ実行確認
            fprintf(stderr, "run with");
            for(int i = 0; i < num_prm; i++)
                fprintf(stderr, " %s = %d", prompt[i], *(p_prm[i]));
            fprintf(stderr, "\n");
            fprintf(stderr, "%s ", comfirm);

            cmdline = fgets(line, 900, fp);
            if(cmdline == NULL) continue;

            if(line[0] == 'q') break;
            if(line[0] != '\n') continue;
        }

        // 入力されたパラメタで以下を実行する．
        initial_seed_multiplier = (double) seed_multiplier / 10; 
        {
            // テストを実行する．
            STATS_RECORD.grid_stride = grid_stride;
            STATS_RECORD.num_k = num_k;
            STATS_RECORD.num_seed_candidates = num_seed_candidates;
            STATS_RECORD.refinement_steps = refinement_steps;

            set_rng_for_mixing_data(work_test, SEED);

            clock_gettime(CLOCK_METHOD, &tp1);
            fprintf(stderr, "using learned SOM, test ... \n");
            #ifdef ENABLE_STATS
            SOMStage schedule = {.epochs = 1, .num_inputs = NUM_TEST, .eta0 = 0, .sigma0 = 0};
            reset_stats(schedule, W, H);
            reset_som_info(som);
            STATS_RECORD.enable_distance_computation_count = 1;
            #endif
        
            for(int i = 0; i < NUM_TEST; i++) {
                struct_ftr_id *synthetic_ftr_id = get_next_mixed_data(work_test);

                #ifdef INPUT_BMU_FILE
                pre_true_bmu = input_bmu[i];
                #endif

                bmu_result_t bmu;
                if(grid_stride < -1) {
                    if(num_k <= 0) {
                        bmu = select_bmu_by_shrinking_grid_stride(som, synthetic_ftr_id->ftr, i, - grid_stride, 
                            num_seed_candidates, refinement_steps, NULL, 0);
                    } else {
                        bmu = select_bmu_by_shrinking_grid_stride(som, synthetic_ftr_id->ftr, i, - grid_stride, 
                            num_seed_candidates, refinement_steps, pivot, num_k);
                    }
                } else if(pivot != NULL && num_k > 0) {
                    bmu = select_bmu_by_sketch(som, synthetic_ftr_id->ftr, pivot, grid_stride, num_k, num_seed_candidates, refinement_steps);
                } else {
                    bmu = select_bmu(som, synthetic_ftr_id->ftr, grid_stride, num_seed_candidates, refinement_steps);
                }
                // bmu の info（BMU に選ばれた回数やQE）を記録
                int bmu_idx = IDX_OF_Y_X(W, bmu.grid.y, bmu.grid.x);
                som->info[bmu_idx].selected++;
                if(som->info[bmu_idx].selected == 1) STATS_RECORD.num_live_units++;
                som->info[bmu_idx].sum2_qe += bmu.qe;
                som->info[bmu_idx].sum_qe += sqrt(bmu.qe);
                #ifdef MNIST
                if(synthetic_ftr_id->data_id.label < 10) {
                    som->info[bmu_idx].label_count[synthetic_ftr_id->data_id.label]++;
                } else {
                    som->info[bmu_idx].unknown_count++;
                }
                #endif
                if(NUM_TEST >= 100 && i % (NUM_TEST / 100) == 0) {
                    fprintf(stderr, "TEST %4d%%\r", i * 100 / NUM_TEST);
                }
            }
            print_stats();
            clock_gettime(CLOCK_METHOD, &tp2);
            double cost_test = e_time(&tp1, &tp2);
            printf("num_k = %d, ", num_k);
            printf("grid_stride = %d, refinement_steps = %d, \n", 
                    grid_stride, refinement_steps);
            printf("num_seed_candidates = %d, refinement_steps = %d, ", num_seed_candidates, refinement_steps);
            printf("cost for test = %.4lf (%.2lf (millisec/test))\n", cost_test, 1000 * cost_test / NUM_TEST);
            printf("cost for mixing data = %.4lf\n", work_test->mixing_cost);
            use_system("VmSize");
        }

        // MNIST のときはラベル識別率を調べる
        #ifdef MNIST
            int total_max_count = 0, total_count = 0;
            for(int y = 0; y < grid_y; y++) {
                for(int x = 0; x < grid_x; x++) {
                    int max_count = 0;
                    for(int label = 0; label < 10; label++) {
                        if(INFO_OF(som, y, x).label_count[label] > max_count) {
                            max_count = INFO_OF(som, y, x).label_count[label];
                        }
                        total_count += INFO_OF(som, y, x).label_count[label];
                    }
                    if(max_count > 0) {
                        total_max_count += max_count;
                    } else {
                    }
                }
            }
            printf("total_max_count = %d, total_count = %d, correct classification rate = %.2lf%%\n", total_max_count, total_count, 100.0 * total_max_count / total_count);
            print_som_info(som);
        #endif

    }

    free_dataset(ds_test);
    free_work_for_mixing_data(work_test);
    free_som(som);
    #ifdef MNIST
    free_label_reference(label_ref);
    #endif
    free_pivot(pivot);
 
    return 0;
}


