#pragma once

typedef struct {
    unsigned int state;
} rng_t;

// シードで初期化
void rng_seed(rng_t *rng, unsigned int seed);
// 次の乱数を生成（0..2^31-1）
int rng_next(rng_t *rng);
// 現在の状態を取得
void rng_get_state(rng_t *out, const rng_t *rng);
// 状態を設定
void rng_set_state(rng_t *rng, const rng_t *in);
