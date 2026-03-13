#include <stdio.h>
#include <stdint.h>
#include "rng.h"

// シードで初期化
void rng_seed(rng_t *rng, unsigned int seed) {
    rng->state = seed;
}

// 次の乱数を生成（0..2^31-1）
int rng_next(rng_t *rng) {
    rng->state = rng->state * 1664525 + 1013904223;  // LCG
    // 上位31bitを返す（下位ビットの偏りを回避）
//    return (int)((rng->state >> 2) & 0x7fffffff);
    // 上位と下位を混ぜる
    unsigned int x = rng->state;
    x ^= (x >> 16);    // 上下ビットを XOR
    return x & 0x7fffffff;  // 正の整数}
}

// 現在の状態を取得
void rng_get_state(rng_t *out, const rng_t *rng) {
    *out = *rng; // コピー
}

// 状態を設定
void rng_set_state(rng_t *rng, const rng_t *in) {
    *rng = *in; // 復元
}

// 0～9のラベルを均等に生成
//int rng_next_label(rng_t *rng) {
//    return rng_next(rng) % 10;  // 上位ビットを使っているので均等
//}
/*
int main() {
    // 独立系列を3つ作る例
    rng_t rng_data, rng_som, rng_aux;

    rng_seed(&rng_data, 12345); // 合成データ用
    rng_seed(&rng_som,  67890); // SOM学習用
    rng_seed(&rng_aux,  13579); // 補助処理用

    printf("合成データ系列:\n");
    for(int i=0;i<5;i++) {
        printf("%d ", rng_next(&rng_data));
    }
    printf("\n");

    printf("SOM学習系列:\n");
    for(int i=0;i<5;i++) {
        printf("%d ", rng_next(&rng_som));
    }
    printf("\n");

    printf("補助処理系列:\n");
    for(int i=0;i<5;i++) {
        printf("%d ", rng_next(&rng_aux));
    }
    printf("\n");

    return 0;
}
*/
