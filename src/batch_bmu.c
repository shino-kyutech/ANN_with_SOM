#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "parm.h"
#include "bit_op.h"
#include "ftr.h"
#include "sketch.h"
#include "e_time.h"
#include "som_v6.h"
#include <float.h>

typedef struct {
    som_t *som;
    pivot_type *pivot;
    int batch_size;
    int grid_stride;
    int refinement_steps;
    int num_sorts;
    int num_around;
    int num_seeds;
    int num_stride_skipped_units;
    int candidate_buffer_size;
    kNN_buffer **knn;
    answer_type **candidates;
    graycode_with_id_t *graycode_of_units;
    graycode_with_id_t *graycode_of_input;
    visited_t **vtbl_pool;
} work_for_bmu_selection_using_graycode_sort;

work_for_bmu_selection_using_graycode_sort *new_work_for_bmu_selection_using_graycode_sort(
    som_t *som, 
    pivot_type *pivot,
    int grid_stride,
    int refinement_steps,
    int batch_size, 
    int num_sorts, 
    int num_around, 
    int num_seeds,
    int num_threads
)
{
    work_for_bmu_selection_using_graycode_sort *work = MALLOC(sizeof(work_for_bmu_selection_using_graycode_sort));
    work->som = som;
    work->pivot = pivot;
    work->batch_size = batch_size;
    work->grid_stride = grid_stride;
    work->refinement_steps = refinement_steps;
    work->num_seeds = num_seeds;
    work->num_sorts = num_sorts;
    work->num_around = num_around;

    // GIRD-STRIDE法で間引いたユニットの Graycode．入力の Graycode と混ぜてソートするときに用いる．
    work->num_stride_skipped_units = ((som->grid_y + grid_stride - 1)/grid_stride) * ((som->grid_x + grid_stride - 1)/grid_stride);
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * work->num_stride_skipped_units);
    int j = 0;
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
            int id = IDX_OF_Y_X(W, y, x);
            graycode_of_units[j++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }
    work->graycode_of_units = graycode_of_units;

    // kNN バッファ（Graycodeソートを用いたフィルタリングで求めた候補からSEED候補を選択するときに使用）
    kNN_buffer **knn = MALLOC(sizeof(kNN_buffer*) * batch_size);
    for(int b = 0; b < batch_size; b++) knn[b] = new_kNN_buffer(num_seeds);
    work->knn = knn;

    // BMU 候補バッファ（Graycodeソートを用いたフィルタリングで求める候補を格納する配列）
    // Graycodeソートでマップする入力とSOMユニットの重みベクトルを並べて，入力の前後NUM_AROUND個のユニットをBMU候補として選ぶ．
    // GraycodeソートはNUM_SORTS本用いるので，各入力に対して選択する候補数 CANDIDATES_BUFFER_SIZE = 2 * NUM_AROUND * NUM_SORTS
    int candidate_buffer_size = 2 * num_around * num_sorts;
    answer_type **candidates = MALLOC(sizeof(answer_type *) * batch_size);
    for(int i = 0; i < batch_size; i++) {
        candidates[i] = MALLOC(sizeof(answer_type) * candidate_buffer_size);
    }
    work->candidates = candidates;

    // 入力の Graycode を格納する配列
    graycode_with_id_t *graycode_of_input = MALLOC(sizeof(graycode_with_id_t) * batch_size);
    for(int i = 0; i < batch_size; i++) graycode_of_input[i].is_unit = 0;
    work->graycode_of_input = graycode_of_input;

    int nt = (NUM_THREADS > 1) ? NUM_THREADS : 1;

    // 求めた BMU を格納する配列
    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    int *label = MALLOC(sizeof(int) * BATCH_SIZE);

    // ユニットの重複訪問を避けるために訪問済みユニットを記録する
    static visited_t **vtbl_pool = MALLOC(sizeof(visited_t*) * num_threads);
    for(int t = 0; t < num_threads; t++) vtbl_pool[t] = new_visited_table(som->grid_y * som->grid_x);
    work->vtbl_pool = vtbl_pool;

}

// input のBMUをバッチ処理で求める．バッチサイズは，work->batch_size で指定する．
// 入力数がバッチサイズより大きいときは，この関数内で，バッチ処理を繰り返して，BMUを求める．
// 少ないときには，入力数をバッチサイズとして，複数回に分けて処理する．
// 結果を受け取る配列 bmu は，入力数分の大きさ以上とすること．
void select_bmu_using_graycode_sort(
    const som_t *som, 
    const vet_c input[], const int num_input,
    work_for_bmu_selection_using_graycode_sort *work, bmu_result_t bmu[]
)
{
    int done = 0;
    while(done < num_input) {
        // 入力のスケッチを求める．
        int i = 0;
        for(i = 0; i < work->batch_size && done + i < num_input; i++){
            work->graycode_of_input[i].code = data_to_sketch(input[done + i], work->pivot);
            work->graycode_of_input[i].id = i;
        }
        int batch_size_effective = i;

        // フィルタリング（Graycodeソートを利用したヒルベルト森風のバッチ型BMU選択）
        batch_bmu_candidates(work->graycode_of_units, work->num_units, work->graycode_of_inputs, batch_size_effective, PJT_DIM, work->num_sorts, work->candidate);

        // Pre-Selection + Semi-Final 並列化
        #if defined(_OPENMP) && NUM_THREADS > 1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        #endif
        for(int i = 0; i < batch_size_effective; i++){
            #if defined(_OPENMP) && NUM_THREADS > 1
            int t = omp_get_thread_num();
            #else
            int t = 0;
            #endif
            visited_t *vtbl = vtbl_pool[t];
            CLEAR_VISITED(vtbl);

            // Pre-Selection: priority を計算して，小さい順に候補を選ぶ．
            struct_query_sketch qs;
            query_type query = { .query_num = done + i, .ftr = input_vec[i] };
            set_query_sketch(&qs, &query, work->pivot);
            for(int c = 0; c < work->candidate_buffer_size; c++){
                int id = work->candidates[i][c].data_num;
                if(id < 0 || IS_VISITED(vtbl, id)) { work->candidates[i][c].data_num = -1; work->candidates[i][c].dist = UINT_MAX; continue; }
                SET_VISITED(vtbl, id);
                work->candidates[i][c].dist = priority(som->sketch[id], &qs);
            }
            quick_select_k_answer(candidates[i], 0, work->candidate_buffer_size - 1, work->NUM_K_FOR_BMU);

            // Semi-Final: ベクトル距離によって num_seeds 個を選ぶ．
            clock_gettime(CLOCK_METHOD, &local_tp1);
            CLEAR_VISITED(vtbl);
            make_empty_kNN_buffer(knn[i]);
            for(int c=0; c<NUM_K_FOR_BMU; c++){
                int id = candidates[i][c].data_num;
                SET_VISITED(vtbl,id);
                distance_t d = DISTANCE_FOR_SOM(som->weight[id], input_vec[i], FTR_DIM);
                candidates[i][c].dist = d;
            }
            for(int c=0; c<NUM_K_FOR_BMU; c++)
                push_kNN_buffer(&candidates[i][c], knn[i]);
            final_flush_kNN_buffer(knn[i]);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_semi_final[t] += e_time(&local_tp1, &local_tp2);

            // BMU 決定（決勝）SEED候補とその周囲から最短の距離のユニットを選ぶ．
            clock_gettime(CLOCK_METHOD, &local_tp1);
            distance_t min_dist = knn[i]->buff[0].dist;
            int bmu_x = IDX_TO_X(W, knn[i]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[i]->buff[0].data_num);
            for(int v=0; v<knn[i]->num; v++) SET_VISITED(vtbl, knn[i]->buff[v].data_num);

            for(int c=0; c<knn[i]->num; c++){
                int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
                int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
                const int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy=-steps; dy<=steps; dy++){
                    int y = (cy+dy+H)%H;
                    for(int dx=-steps; dx<=steps; dx++){
                        if(dy==0 && dx==0) continue;
                        int x = (cx+dx+W)%W;
                        int idx = IDX_OF_Y_X(W,y,x);
                        if(IS_VISITED(vtbl,idx)) continue;
                        SET_VISITED(vtbl,idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som,y,x), input_vec[i], FTR_DIM);
                        if(d<min_dist) { min_dist=d; bmu_x=x; bmu_y=y; }
                        else if(d==min_dist && idx<IDX_OF_Y_X(W,bmu_y,bmu_x)) {bmu_x=x;bmu_y=y;}
                    }
                }
            }
            bmu[i] = (bmu_result_t){ .grid={.x=bmu_x,.y=bmu_y}, .qe=min_dist };
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_final[t] += e_time(&local_tp1, &local_tp2);
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        STATS_RECORD.cost_bmu += e_time(&tp3, &tp4);

        // BMU 結果を SOM に反映
        for(int i=0;i<batch_size_effective;i++){
            int bmu_idx = IDX_OF_Y_X(W,bmu[i].grid.y,bmu[i].grid.x);
            som->info[bmu_idx].selected++;
            som->info[bmu_idx].sum2_qe += bmu[i].qe;
            som->info[bmu_idx].sum_qe += sqrt(bmu[i].qe);
            if(label[i]<10) som->info[bmu_idx].label_count[label[i]]++;
            else som->info[bmu_idx].unknown_count++;
			// 統計処理を行う
		    #ifdef ENABLE_STATS
		        #ifdef REPORT_ANN_BMU
		            if((bmu[i].grid.x == true_bmu[i].grid.x) && (bmu[i].grid.y == true_bmu[i].grid.y)) {
		                STATS_RECORD.true_bmu_correctly_selected++;
		            }
		        #endif
		        STATS_RECORD.sum_qe += sqrt(bmu[i].qe);
		        STATS_RECORD.sum2_qe += bmu[i].qe;
		        #ifdef MEASURE_TE
		            // secondが有効なときのみ 
		            if (second_bmu[i].grid.x >= 0) {
		                int dx = abs(bmu[i].grid.x - second_bmu[i].grid.x); dx = dx < (W - dx) ? dx : (W - dx);
		                int dy = abs(bmu[i].grid.y - second_bmu[i].grid.y); dy = dy < (H - dy) ? dy : (H - dy);
		                int grid_dist = dx + dy;

		                STATS_RECORD.te_total++;
		                STATS_RECORD.te_dist_sum += grid_dist;
		                if(grid_dist > STATS_RECORD.te_dist_max) STATS_RECORD.te_dist_max = grid_dist;
		                if(grid_dist <= MAX_TE_DIST) STATS_RECORD.te_dist_hist[grid_dist]++;
		                else STATS_RECORD.te_dist_overflow++;
		                if(grid_dist != 1) STATS_RECORD.te_errors++;
		            }
		        #endif
		    #endif
        }

        done += batch_size_effective;
    }
}

void map_data_batch_using_graycode_sort(som_t *som, work_for_mixing_data *work, int num_input, pivot_type *pivot) 
{
    if(pivot == NULL) { fprintf(stderr, "map_data_batch_using_graycode_sort requires pivot."); exit(1); }
    if(som->sketch == NULL) { fprintf(stderr, "map_data_batch_using_graycode_sort requires sketches of SOM units."); exit(1); }
    const int H = som->grid_y, W = som->grid_x;

    // 入力バッチ用バッファ（マップするデータを格納する配列）
    vec_t *input_vec = MALLOC(sizeof(vec_t) * BATCH_SIZE); 

    // kNN バッファ（Graycodeソートを用いたフィルタリングで求めた候補からSEED候補を選択するときに使用）
    kNN_buffer **knn = MALLOC(sizeof(kNN_buffer*) * BATCH_SIZE);
    for(int b = 0; b < BATCH_SIZE; b++) knn[b] = new_kNN_buffer(NUM_SEED_CANDIDATES);

    // BMU 候補バッファ（Graycodeソートを用いたフィルタリングで求める候補を格納する配列）
    // Graycodeソートでマップする入力とSOMユニットの重みベクトルを並べて，入力の前後NUM_AROUND個のユニットをBMU候補として選ぶ．
    // GraycodeソートはNUM_SORTS本用いるので，各入力に対して選択する候補数 CANDIDATES_BUFFER_SIZE = 2 * NUM_AROUND * NUM_SORTS
    #define CANDIDATES_BUFFER_SIZE (2 * NUM_AROUND * NUM_SORTS)
    static answer_type *candidates[BATCH_SIZE] = {NULL};
    if(candidates[0] == NULL) {
        for(int i = 0; i < BATCH_SIZE; i++)
            candidates[i] = MALLOC(sizeof(answer_type) * CANDIDATES_BUFFER_SIZE);
    }

    // ユニットの Graycode．ただし，GIRD-STRIDE法で間引く．
    int num_units = ((H + GRID_STRIDE_EFFECTIVE - 1)/GRID_STRIDE_EFFECTIVE) * ((W + GRID_STRIDE_EFFECTIVE - 1)/GRID_STRIDE_EFFECTIVE);
    graycode_with_id_t *graycode_of_units = MALLOC(sizeof(graycode_with_id_t) * num_units);
    int chk_num_units = 0;
    for(int y = 0; y < H; y += GRID_STRIDE_EFFECTIVE) {
        for(int x = 0; x < W; x += GRID_STRIDE_EFFECTIVE) {
            int id = IDX_OF_Y_X(W, y, x);
            graycode_of_units[chk_num_units++] = (graycode_with_id_t){ .code = som->sketch[id], .id = id, .is_unit = 1 };
        }
    }

    // 入力の Graycode を格納する配列
    graycode_with_id_t *graycode_of_inputs = MALLOC(sizeof(graycode_with_id_t) * BATCH_SIZE);
    for(int i = 0; i < BATCH_SIZE; i++) graycode_of_inputs[i].is_unit = 0;

    int nt = (NUM_THREADS > 1) ? NUM_THREADS : 1;

    // 求めた BMU を格納する配列
    bmu_result_t *bmu = MALLOC(sizeof(bmu_result_t) * BATCH_SIZE);
    int *label = MALLOC(sizeof(int) * BATCH_SIZE);

    // ユニットの重複訪問を避けるために訪問済みユニットを記録する
    static visited_t **vtbl_pool = NULL;
    if(vtbl_pool == NULL) {
        vtbl_pool = MALLOC(sizeof(visited_t*) * nt);
        for(int t=0; t<nt; t++) vtbl_pool[t] = new_visited_table(H*W);
    }

    struct timespec tp1, tp2, tp3, tp4;

    double cost_pre_selection = 0;
    double cost_semi_final = 0;
    double cost_final = 0;
    double local_cost_pre_selection[nt], local_cost_semi_final[nt], local_cost_final[nt];
    for(int t = 0; t < nt; t++) local_cost_pre_selection[t] = local_cost_semi_final[t] = local_cost_final[t] = 0;
    double cost_filtering = 0;
    double cost_preparation_input = 0;

    int done = 0;
    while(done < num_input) {
        // 入力準備
        clock_gettime(CLOCK_METHOD, &tp1);
        clock_gettime(CLOCK_METHOD, &tp3);
        int i = 0;
        for(i=0; i<BATCH_SIZE && done+i<num_input; i++){
            struct_ftr_id *ftr_id = get_next_mixed_data(work);
            memcpy(input_vec[i], ftr_id->ftr, sizeof(vec_t));
            label[i] = ftr_id->data_id.label;
            graycode_of_inputs[i].code = data_to_sketch(input_vec[i], pivot);
            graycode_of_inputs[i].id = i;
        }
        int batch_size_effective = i;
        clock_gettime(CLOCK_METHOD, &tp2);
        cost_preparation_input += e_time(&tp1, &tp2);

        // フィルタリング
        clock_gettime(CLOCK_METHOD, &tp1);
        batch_bmu_candidates(graycode_of_units, num_units, graycode_of_inputs, batch_size_effective, PJT_DIM, NUM_SORTS, candidates);
        clock_gettime(CLOCK_METHOD, &tp2);
        STATS_RECORD.cost_filtering += e_time(&tp1, &tp2);
        cost_filtering += e_time(&tp1, &tp2);

        // Pre-Selection + Semi-Final 並列化
        #if defined(_OPENMP) && NUM_THREADS>1
        omp_set_num_threads(NUM_THREADS);
        #pragma omp parallel for schedule(static)
        #endif
        for(int i=0; i<batch_size_effective; i++){
            struct timespec local_tp1, local_tp2;
//            vec_t *input = input_vec[i];
            visited_t *vtbl = vtbl_pool[(NUM_THREADS>1)?omp_get_thread_num():0];
            CLEAR_VISITED(vtbl);

            #if defined(_OPENMP) && NUM_THREADS > 1
            int t = omp_get_thread_num();
            #else
            int t = 0;
            #endif
            // Pre-Selection: priority 計算
            clock_gettime(CLOCK_METHOD, &local_tp1);
            struct_query_sketch qs;
            query_type query = {.query_num=done+i, .ftr=input_vec[i]};
            set_query_sketch(&qs, &query, pivot);
            for(int c=0; c<CANDIDATES_BUFFER_SIZE; c++){
                int id = candidates[i][c].data_num;
                if(id<0 || IS_VISITED(vtbl,id)){ candidates[i][c].data_num = -1; candidates[i][c].dist=UINT_MAX; continue; }
                SET_VISITED(vtbl,id);
                candidates[i][c].dist = priority(som->sketch[id], &qs);
            }
            quick_select_k_answer(candidates[i],0,CANDIDATES_BUFFER_SIZE-1,NUM_K_FOR_BMU);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_pre_selection[t] += e_time(&local_tp1, &local_tp2);

            // Semi-Final: 実距離計算
            clock_gettime(CLOCK_METHOD, &local_tp1);
            CLEAR_VISITED(vtbl);
            make_empty_kNN_buffer(knn[i]);
            for(int c=0; c<NUM_K_FOR_BMU; c++){
                int id = candidates[i][c].data_num;
                SET_VISITED(vtbl,id);
                distance_t d = DISTANCE_FOR_SOM(som->weight[id], input_vec[i], FTR_DIM);
                candidates[i][c].dist = d;
            }
            for(int c=0; c<NUM_K_FOR_BMU; c++)
                push_kNN_buffer(&candidates[i][c], knn[i]);
            final_flush_kNN_buffer(knn[i]);
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_semi_final[t] += e_time(&local_tp1, &local_tp2);

            // BMU 決定（決勝）
            clock_gettime(CLOCK_METHOD, &local_tp1);
            distance_t min_dist = knn[i]->buff[0].dist;
            int bmu_x = IDX_TO_X(W, knn[i]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[i]->buff[0].data_num);
            for(int v=0; v<knn[i]->num; v++) SET_VISITED(vtbl, knn[i]->buff[v].data_num);

            for(int c=0; c<knn[i]->num; c++){
                int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
                int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
                const int steps = REFINEMENT_STEPS_EFFECTIVE;
                for(int dy=-steps; dy<=steps; dy++){
                    int y = (cy+dy+H)%H;
                    for(int dx=-steps; dx<=steps; dx++){
                        if(dy==0 && dx==0) continue;
                        int x = (cx+dx+W)%W;
                        int idx = IDX_OF_Y_X(W,y,x);
                        if(IS_VISITED(vtbl,idx)) continue;
                        SET_VISITED(vtbl,idx);
                        distance_t d = DISTANCE_FOR_SOM(WEIGHT_OF(som,y,x), input_vec[i], FTR_DIM);
                        if(d<min_dist) { min_dist=d; bmu_x=x; bmu_y=y; }
                        else if(d==min_dist && idx<IDX_OF_Y_X(W,bmu_y,bmu_x)) {bmu_x=x;bmu_y=y;}
                    }
                }
            }
            bmu[i] = (bmu_result_t){ .grid={.x=bmu_x,.y=bmu_y}, .qe=min_dist };
            clock_gettime(CLOCK_METHOD, &local_tp2);
            local_cost_final[t] += e_time(&local_tp1, &local_tp2);
        }
        clock_gettime(CLOCK_METHOD, &tp4);
        STATS_RECORD.cost_bmu += e_time(&tp3, &tp4);

        // BMU 結果を SOM に反映
        for(int i=0;i<batch_size_effective;i++){
            int bmu_idx = IDX_OF_Y_X(W,bmu[i].grid.y,bmu[i].grid.x);
            som->info[bmu_idx].selected++;
            som->info[bmu_idx].sum2_qe += bmu[i].qe;
            som->info[bmu_idx].sum_qe += sqrt(bmu[i].qe);
            if(label[i]<10) som->info[bmu_idx].label_count[label[i]]++;
            else som->info[bmu_idx].unknown_count++;
			// 統計処理を行う
		    #ifdef ENABLE_STATS
		        #ifdef REPORT_ANN_BMU
		            if((bmu[i].grid.x == true_bmu[i].grid.x) && (bmu[i].grid.y == true_bmu[i].grid.y)) {
		                STATS_RECORD.true_bmu_correctly_selected++;
		            }
		        #endif
		        STATS_RECORD.sum_qe += sqrt(bmu[i].qe);
		        STATS_RECORD.sum2_qe += bmu[i].qe;
		        #ifdef MEASURE_TE
		            // secondが有効なときのみ 
		            if (second_bmu[i].grid.x >= 0) {
		                int dx = abs(bmu[i].grid.x - second_bmu[i].grid.x); dx = dx < (W - dx) ? dx : (W - dx);
		                int dy = abs(bmu[i].grid.y - second_bmu[i].grid.y); dy = dy < (H - dy) ? dy : (H - dy);
		                int grid_dist = dx + dy;

		                STATS_RECORD.te_total++;
		                STATS_RECORD.te_dist_sum += grid_dist;
		                if(grid_dist > STATS_RECORD.te_dist_max) STATS_RECORD.te_dist_max = grid_dist;
		                if(grid_dist <= MAX_TE_DIST) STATS_RECORD.te_dist_hist[grid_dist]++;
		                else STATS_RECORD.te_dist_overflow++;
		                if(grid_dist != 1) STATS_RECORD.te_errors++;
		            }
		        #endif
		    #endif
        }

        done += batch_size_effective;
    }

    cost_pre_selection = local_cost_pre_selection[0];
    cost_semi_final = local_cost_semi_final[0];
    cost_final = local_cost_final[0];
    for(int t = 1; t < nt; t++) {
        if(cost_pre_selection < local_cost_pre_selection[t]) cost_pre_selection = local_cost_pre_selection[t];;
        if(cost_semi_final < local_cost_semi_final[t]) cost_semi_final = local_cost_semi_final[t];
        if(cost_final < local_cost_final[t]) cost_final = local_cost_final[t];
    }
    printf("cost_preparation_input = %.2lf, cost for filtering = %.2lf, cost for preselection = %.2lf, cost for semi-final = %.2lf, cost_final = %.2lf\n", 
        cost_preparation_input, cost_filtering, cost_pre_selection, cost_semi_final, cost_final);

    // 後始末
    FREE(input_vec,sizeof(vec_t)*BATCH_SIZE);
    for(int i=0;i<BATCH_SIZE;i++) free_kNN_buffer(knn[i]);
    FREE(knn,sizeof(kNN_buffer*)*BATCH_SIZE);
    FREE(bmu,sizeof(bmu_result_t)*BATCH_SIZE);
    FREE(graycode_of_units,sizeof(graycode_with_id_t)*num_units);
    FREE(graycode_of_inputs,sizeof(graycode_with_id_t)*BATCH_SIZE);
    FREE(label,sizeof(int)*BATCH_SIZE);
}