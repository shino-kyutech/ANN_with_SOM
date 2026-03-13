
0. 全体での入力数は非常に大きいと想定（例：100万）

// som に入力データをバッチ形式でマップする．
// som: SOM
// work: 入力を受け取るための作業域（合成データを作る）
// num_input: 入力データ総数
// pivot: スケッチフィルタリングを用いるときのピボット．使わないときは NULL
void map_data_batch(som_t *som, work_for_mixing_data *w，int num_input, pivot_type *pivot) {
	const int H = som->grid_y, W = som->grid_x;
	vec_t *input = MALLOC(sizeof(vec_t) * BATCH_SIZE); // 入力データのバッチ処理用バッファ
	// スケッチフィルタリングでtop-kを選択するために用いるバッファを準備する．
	kNN_buffer **knn = MALLOC(sizeof(kNN_buffer *) * BATCH_SIZE);
	for(int b = 0; b < BATCH_SIZE; b++) {
		knn[b] = new_kNN_buffer(NUM_K_FOR_BMU);
	}
	
	// フィルタリングで入力のBMU候補となったものをユニットごとにまとめる

	typedef struct{
		int idx[BATCH_SIZE];	// 対応するユニットをBMU候補としている入力の番号（ここでは，バッチ内での順番）
		int num;				// 候補としている（バッチ内の）入力数
	} idx_list_t;
	idx_list_t;
	
	idx_list = MALLOC(sizeof(idx_list_t) + H * W);

	// 入力をBATCH_SIZE毎にまとめてSOMにマップする（bmuを選択する）
	int done = 0; // Mapが完了した入力数
	while(done < num_input) {
		// バッチ用の入力データを準備する．
		int batch_size_effective = 0;
		for(int i = 0; i < BATCH_SIZE; i++) {
			if(i + done == num_input) { batch_size_effective = i; break; }
			struct_ftr_id *ftr_id = get_next_mixed_data(work);
			memcpy(input[i], ftr_id->ftr, FTR_DIM); // ftr_idはwork内のバッファへのポインタなので，コピーする．
		}
		int batch_size_effective = i;
		// スケッチフィルタリングで候補を選ぶ．
		for(int i = 0; i < batch_size_effective; i++) {
			struct_query_sketch qs;
			query_type query = { .query_num = done + i, .ftr = input[i] };
			set_query_sketch(&qs, &query, pivot);
			select_candidates(knn[i], &qs, som);
		}
		// 候補となったユニットごとにまとめる．
		for(int u = 0; u < H * W; u++) in_list[u].num = 0;
		for(int i = 0; i < batch_size_effective; i++) {
			for(int k = 0; k < knn[i]->num; k++) {
				int c = knn[i]->buff[k].data_num; // 候補ユニットのidx
				int n = idx_list[c].num;				// このユニット c を候補としている入力数
				idx_list[c].idx[n++] = i; 		// input[i] がユニット c を候補としている．
				idx_list[c].num = n;
			}
		}
		// 【事前審査】候補になったユニットについて，入力との距離を求めて，
		// それぞれの入力に対して，距離が短いもの NUM_SEED_CANDIDATES 個の候補を選ぶ． 
		for(int i = 0; i < batch_size_effecive; i++) {
			make_empty_kNN_buffer(knn[i]);
			knn[i]->k = NUM_SEED_CANDIDATES;	// 上のフィルタリングで用意した kNN_buffer の k を書き換えて流用する．
		}
		for(int u = 0; u < H * W; u++) {
			vec_t v = WEIGHT_OF(som, IDX_TO_Y(W, u), IDX_TO_X(W, u));
			for(int j = 0; j < idx_list[u].num; j++) {
				int idx = idx_list[u].idx[j];
				double d = distance(v, input[idx], FTR_DIM);
				push_kNN_buffer((answer_type){ .data_num = u, .dist = d }, knn);
			}
		}
		for(int i = 0; i < batch_size_effecive; i++) {
			final_flush_kNN_buffer(knn[i]); // バッファ内を距離順にソートして，余分なものを破棄する．
		}
		// 各入力に対して選んだ NUM_SEED_CANDIDATES 個の候補に対して，
		// その周辺 REFINEMENT_STEPS を調べて，最終候補を決定する．．
		for(int i = 0; i < batch_size_effective; i++) {
		    // 各候補の周囲ユニットを精査
		    double min_dist = knn[0]->buff[0].dist;       // 事前審査で見つけた最小距離
		    int bmu_x = IDX_TO_X(W, knn[0]->buff[0].data_num), bmu_y = IDX_TO_Y(W, knn[0]->buff[0].data_num);   // その格子座標
		    #ifdef MEASURE_TE
		        double second_min = knn[1]->buff[1].dist; // 事前審査で見つけた2番目に小さい距離
		        int second_x = IDX_TO_X(W, knn[1]->buff[1].data_num), second_y = IDX_TO_Y(W, knn[1]->buff[1].data_num);
		    #endif
			int visited[H * W] = {0};
			int num_visited = 0;
			for(int v = 0; v < NUM_SEED_CANDIDATES; v++) {
				visited[num_visited++] = knn[i]->buff[v].data_num;
			}
			for(int c = 0; c < NUM_SEED_CANDIDATES; c++) {
				int cx = IDX_TO_X(W, knn[i]->buff[c].data_num);
				int cy = IDX_TO_Y(W, knn[i]->buff[c].data_num);
				const int steps = REFINEMENT_STEPS_EFFECTIVE;
				for(int dy = -steps; dy <= steps; dy++) {
					int y = (cy + dy + H) % H; // トーラス対応
					for(int dx = -steps; dx <= steps; dx++) {
						if(dy == 0 && dx == 0) continue; // 中心は元の候補なので調査済み（のはず）
						int x = (cx + dx + W) % W; // トーラス対応
						int v, idx = IDX_OF_Y_X(W, y, x);
						for(v = 0; v < num_visited && idx != visited[v]; v++);
						if(v < num_visited) continue;   // すでに訪問済み
						visited[num_visited++] = idx;
						double d = distance(WEIGHT_OF(som, y, x), input, FTR_DIM);
						if(d < min_dist) {
						#ifdef MEASURE_TE
						second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
						#endif
						min_dist = d; bmu_x = x; bmu_y = y;
						} else if(d == min_dist && idx < IDX_OF_Y_X(W, bmu_y, bmu_x)) {
							// BMU tie-break は必ず行う
							#ifdef MEASURE_TE
							second_min = min_dist; second_x = bmu_x; second_y = bmu_y;
							#endif
							bmu_x = x; bmu_y = y;
						}
						#ifdef MEASURE_TE
						else if(idx != IDX_OF_Y_X(W, bmu_y, bmu_x) && (d < second_min ||(d == second_min && idx < IDX_OF_Y_X(W, second_y, second_x)))) {
					    	second_min = d; second_x = x; second_y = y;
						}
						#endif
					}
				}
			} 
			// 以上で，BMU 選択完了

			// マップする．選ばれたユニットの selected や label などを更新する．
			
			// 統計処理を行う
		    #ifdef ENABLE_STATS
		        #ifdef REPORT_ANN_BMU
		            first = 0;
		            if((bmu_x == true_bmu.grid.x) && (bmu_y == true_bmu.grid.y)) {
		                STATS_RECORD.true_bmu_correctly_selected++;
		            }
		        #endif
		        STATS_RECORD.sum_qe += sqrt(min_dist);
		        STATS_RECORD.sum2_qe += sqrt(min_dist) * sqrt(min_dist);
		        #ifdef MEASURE_TE
		            // secondが有効なときのみ 
		            if (second_x >= 0) {
		                int dx = abs(bmu_x - second_x); dx = dx < (W - dx) ? dx : (W - dx);
		                int dy = abs(bmu_y - second_y); dy = dy < (H - dy) ? dy : (H - dy);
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
		} // END OF バッチ処理
	} // END OF 全入力処理
	
	// 後始末
}

		
┌─────────────────────┐
│          入力データ群（バッチ）      │
│       x1, x2, ..., xN               │
└────────┬────────────┘

	// 入力をバッチサイズ分受け取る．
	int num_
	input[n] = get_input();

v
                │
                ▼
┌────────────────────┐
│       Step 1: Priority計算        │
│  各入力ごとにANN-BMU候補を作成     │
│  （スケッチや射影距離を利用）      │
└────────┬───────────┘


	for(n = 0; n < batch_size; n++) 
		select_bmu_candidates(input[n], candidates[n]);

	ここでは，この for を並列ループにしてみる．
	select_bmu_candidatesの内部で並列に priority を計算するようにしているが，
	あまり効果はないので，バッチ処理では，その部分では，直列処理するようにする．

                │
                ▼
┌───────────────────────┐
│ Step 2: 候補ユニット集合作成             │
│  バッチ内の全入力で出現する候補ユニットを │
│  まとめて集める                         │
└────────┬──────────────┘


	訪問すべきユニットとそのユニットを候補にしている入力をまとめる．

	int 	
	for(n = 0; n < batch_size; n++)
		for(i = 0; i < num_k; i++) 
			int = candidates[n][i].idx;
			add(n, to_be_visited[idx]);		// ユニット[idx] を候補にしている入力[n] があることを追加

                │
                ▼
┌───────────────────────┐
│ Step 3: ユニット中心距離計算            │
│  for each ユニット u_j in 候補集合      │
│      load u_j once                     │
│      for each 入力 x_i assigned to u_j │
│          compute dist(x_i, u_j)        │
│      store dist in候補リスト            │
└────────┬──────────────┘

	for(i = 0; i < batch_size; i++)
		make_null(buff[i]);
	for each idx in to_be_visited 
		for each input in the list of to_be_visited
			d = dist(idx, input);
			push({idx, dist}, buff)




                │
                ▼
┌───────────────────┐
│ Step 4: SLIDE-REFINEMENT        │
│  入力ごとに最終局所探索          │
│  （距離情報と近傍ユニットを利用） │
└────────┬──────────┘
                │
                ▼
┌─────────────────┐
│      BMU決定＆マップ完了      │
└─────────────────┘

重要ポイント

１．ユニット中心/処理
	ユニットベクトルを一度だけ読み込む
	複数入力で共有 → キャッシュ効率最大化
２．入力バッチ化
	1万〜数万入力単位で処理
	CPUコア並列化も容易
３．SLIDE-REFINEMENTの分離
	粗距離計算はユニット中心
	局所探索は入力中心
	無駄な距離計算を削減
４．ANN-BMUの活用
	Priority計算で候補ユニットを絞る
	バッチ内の距離計算量も大幅削減

💡 効果のイメージ

単純に 1入力ずつ処理する場合：
0.5 ms × 1億 ≈ 14日

バッチ + ユニット中心 + キャッシュ効率を考慮すると：

同じユニットを複数入力で使い回す → メモリアクセスほぼ1回

SLIDEも必要最小限 → 総時間は数分〜数時間に圧縮可能
