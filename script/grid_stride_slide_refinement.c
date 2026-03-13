#include <stdio.h>
#include <stdbool.h>

#define H 65
#define W 65
#define STRIDE 2
#define STEPS 1

int main() {
    bool visited[H][W] = {false};

    // 粗探索候補（STRIDE間引き、偶数行・偶数列）
    int num_candidates = 0;
    int candidate_y[H*W], candidate_x[H*W];
    for(int y = 0; y < 1; y += STRIDE) {
        for(int x = 0; x < W; x += STRIDE) {
            candidate_y[num_candidates] = y;
            candidate_x[num_candidates] = x;
            visited[y][x] = true; // 候補自身は訪問済み
            num_candidates++;
        }
    }

    // SLIDE-REFINEMENT：候補周囲 ±STEPS のみ訪問
    for(int c = 0; c < num_candidates; c++) {
        int cy = candidate_y[c];
        int cx = candidate_x[c];
        for(int dy = -STEPS; dy <= STEPS; dy++) {
            int ny = (cy + dy + H) % H; // トーラス対応
            for(int dx = -STEPS; dx <= STEPS; dx++) {
                int nx = (cx + dx + W) % W; // トーラス対応
                if(ny == cy && nx == cx) continue; // 中心候補は既訪問
                if(visited[ny][nx]) continue;      // 他候補で既訪問ならスキップ
                visited[ny][nx] = true;
            }
        }
    }

    // 結果表示：# = 訪問済み, . = 未訪問（破線）
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            putchar(visited[y][x] ? '#' : '.');
        }
        putchar('\n');
    }

    return 0;
}
