#include <stdio.h>
#include <stdlib.h>
#include <float.h> // for FLT_MAX

// ---------------------------------------------
// 構造体：ユニット or 入力 + 元インデックス
// ---------------------------------------------
typedef struct {
    float* vec;    // ベクトルへのポインタ
    int type;      // 0 = unit, 1 = input
    int orig_idx;  // 元の配列でのインデックス
} HilbertItem;

// ---------------------------------------------
// 距離計算（例: L2距離）
// ---------------------------------------------
float Distance(float* v1, float* v2, int dim) {
    float sum = 0.0f;
    for(int i=0; i<dim; i++) {
        float d = v1[i] - v2[i];
        sum += d*d;
    }
    return sum; // 距離二乗
}

// ---------------------------------------------
// BMU候補抽出（ソート後）
// ---------------------------------------------
void ExtractBMUCandidates(HilbertItem* combined, int total,
                          int num_inputs, int num_neighbor_candidates,
                          int** bmu_candidates) {
    for(int i=0; i<total; i++) {
        if(combined[i].type == 1) { // 入力
            int input_idx = combined[i].orig_idx;
            int count = 0;
            for(int offset = -num_neighbor_candidates; offset <= num_neighbor_candidates; offset++) {
                if(offset == 0) continue; // 自分自身はスキップ
                int neighbor_pos = i + offset;
                if(neighbor_pos < 0 || neighbor_pos >= total) continue;
                if(combined[neighbor_pos].type == 0) { // ユニット
                    bmu_candidates[input_idx][count++] = combined[neighbor_pos].orig_idx;
                }
            }
        }
    }
}

// ---------------------------------------------
// バッチ型SOMマッピング（ヒルベルト順多様性対応版）
// ---------------------------------------------
void BatchSOMMappingMultiHilbert(float** units, int num_units,
                                 float** inputs, int num_inputs,
                                 int dim, int num_neighbor_candidates,
                                 int* bmu_indices,
                                 int num_hilbert_orders) {

    int total = num_units + num_inputs;
    HilbertItem* combined = (HilbertItem*)malloc(sizeof(HilbertItem)*total);

    // ユニットと入力を構造体に格納
    int pos = 0;
    for(int i=0; i<num_units; i++) {
        combined[pos].vec = units[i];
        combined[pos].type = 0;
        combined[pos].orig_idx = i;
        pos++;
    }
    for(int j=0; j<num_inputs; j++) {
        combined[pos].vec = inputs[j];
        combined[pos].type = 1;
        combined[pos].orig_idx = j;
        pos++;
    }

    // BMU候補リスト確保
    int* bmu_candidates[num_inputs];
    for(int i=0; i<num_inputs; i++)
        bmu_candidates[i] = (int*)malloc(sizeof(int)*num_neighbor_candidates*2*num_hilbert_orders);

    // ---------------------------------------------
    // ヒルベルト順の多様性に対応
    // ---------------------------------------------
    for(int h=0; h<num_hilbert_orders; h++) {
        hsort(combined, total, h);  // 外部提供のヒルベルトソート関数
        ExtractBMUCandidates(combined, total, num_inputs, num_neighbor_candidates, bmu_candidates);
    }

    // ---------------------------------------------
    // 候補との距離計算で最小距離のBMUを決定
    // ---------------------------------------------
    for(int j=0; j<num_inputs; j++) {
        float min_dist = FLT_MAX;
        int best_unit = -1;
        for(int k=0; k<num_neighbor_candidates*2*num_hilbert_orders; k++) {
            int unit_idx = bmu_candidates[j][k];
            if(unit_idx < 0) break;
            float dist = Distance(inputs[j], units[unit_idx], dim);
            if(dist < min_dist) {
                min_dist = dist;
                best_unit = unit_idx;
            }
        }
        bmu_indices[j] = best_unit;
    }

    // メモリ解放
    for(int i=0; i<num_inputs; i++) free(bmu_candidates[i]);
    free(combined);
}

// =======================================
// バッチBMU処理 + GRID-STRIDE + SLIDE-REFINEMENT + ヒルベルト森風
// =======================================
for each batch_start in 0..num_inputs step BATCH_SIZE {
    batch_end = min(batch_start + BATCH_SIZE, num_inputs);
    batch_size = batch_end - batch_start;

    // ----------------------------
    // 入力ベクトルとユニットを混ぜる
    // ----------------------------
    mixed_list_size = num_units + batch_size;
    mixed_list[mixed_list_size]; // 各要素に {vector, type, index} を保持
    // type = 0:ユニット, 1:入力
    for (u = 0; u < num_units; u++) {
        if (u % GRID_STRIDE != 0) continue; // GRID-STRIDE 間引き
        mixed_list[m++] = {unit_vector[u], 0, u};
    }
    for (i = 0; i < batch_size; i++) {
        mixed_list[m++] = {input_vector[batch_start + i], 1, i};
    }

    // ----------------------------
    // ヒルベルトソートで並べる（複数順序の多様性にも対応）
    // ----------------------------
    for (each hilbert_order in NUM_HILBERT_ORDERS) {
        hsort(mixed_list, mixed_list_size, hilbert_order);
        
        // ----------------------------
        // ソート列を順にスキャンして、入力ごとの候補ユニットを登録
        // ----------------------------
        for (pos = 0; pos < mixed_list_size; pos++) {
            element = mixed_list[pos];
            if (element.type == 1) { // 入力
                input_index = element.index;
                // ソート前後の一定範囲を候補として取得
                for (offset = -WINDOW; offset <= WINDOW; offset++) {
                    neighbor_pos = pos + offset;
                    if (neighbor_pos < 0 || neighbor_pos >= mixed_list_size) continue;
                    neighbor = mixed_list[neighbor_pos];
                    if (neighbor.type == 0) {
                        add_to_candidate_list(input_index, neighbor.index);
                    }
                }
            }
        }
    }

    // ----------------------------
    // SLIDE-REFINEMENTで最終BMU決定
    // ----------------------------
    for (i = 0; i < batch_size; i++) {
        BMU[i + batch_start] = refine_candidates(
            input_vector[batch_start + i],
            candidate_list[i],
            REFINEMENT_STEPS
        );
    }
}
