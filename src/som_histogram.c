#include <stdio.h>
#include <stdlib.h>

#define SOM_Y 257
#define SOM_X 257
#define NUM_TEST 10000

// BMUを選ぶダミー関数（実際のBMU選択関数に置き換えてください）
void find_bmu(double *input, int *bmu_y, int *bmu_x) {
    // ここでは乱数でダミー BMU を生成
    *bmu_y = rand() % SOM_Y;
    *bmu_x = rand() % SOM_X;
}

int main() {
    int histogram[SOM_Y][SOM_X] = {0};

    // テストデータをループ
    for(int t = 0; t < NUM_TEST; t++) {
        double input_dummy[784]; // MNISTなら784次元
        int by, bx;
        find_bmu(input_dummy, &by, &bx);
        histogram[by][bx]++;
    }

    // ユニットごとのマッピング数を出力（CSV形式）
    FILE *fp = fopen("unit_histogram.csv", "w");
    if(!fp) { perror("fopen"); return 1; }

    for(int y = 0; y < SOM_Y; y++) {
        for(int x = 0; x < SOM_X; x++) {
            fprintf(fp, "%d", histogram[y][x]);
            if(x < SOM_X - 1) fprintf(fp, ",");
        }
        fprintf(fp, "\n");
    }

    fclose(fp);
    printf("ユニットヒストグラムを unit_histogram.csv に出力しました。\n");
    return 0;
}
=======histgram => ppm
#include <stdio.h>
#include <stdlib.h>

#define SOM_Y 257
#define SOM_X 257

int main() {
    int histogram[SOM_Y][SOM_X];

    // CSVからヒストグラムを読み込む
    FILE *fp = fopen("unit_histogram.csv", "r");
    if (!fp) { perror("fopen"); return 1; }

    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            if (x < SOM_X - 1)
                fscanf(fp, "%d,", &histogram[y][x]);
            else
                fscanf(fp, "%d", &histogram[y][x]);
        }
    }
    fclose(fp);

    // 最大値を求める
    int max_val = 0;
    for (int y = 0; y < SOM_Y; y++)
        for (int x = 0; x < SOM_X; x++)
            if (histogram[y][x] > max_val) max_val = histogram[y][x];

    // PPM (P6, RGB, グレースケール) 出力
    fp = fopen("unit_histogram.ppm", "wb");
    if (!fp) { perror("fopen"); return 1; }

    fprintf(fp, "P6\n%d %d\n255\n", SOM_X, SOM_Y);

    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            unsigned char color;
            if (max_val > 0)
                color = (unsigned char)(255.0 * histogram[y][x] / max_val);
            else
                color = 0;
            // RGB同じ値でグレースケール
            fputc(color, fp);
            fputc(color, fp);
            fputc(color, fp);
        }
    }

    fclose(fp);
    printf("PPM画像を unit_histogram.ppm に出力しました。\n");
    return 0;
}

====== log scale 版
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define SOM_Y 257
#define SOM_X 257

int main() {
    int histogram[SOM_Y][SOM_X];

    // CSVからヒストグラムを読み込む
    FILE *fp = fopen("unit_histogram.csv", "r");
    if (!fp) { perror("fopen"); return 1; }

    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            if (x < SOM_X - 1)
                fscanf(fp, "%d,", &histogram[y][x]);
            else
                fscanf(fp, "%d", &histogram[y][x]);
        }
    }
    fclose(fp);

    // 対数スケーリングで最大値を求める
    double log_hist[SOM_Y][SOM_X];
    double max_log = 0.0;
    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            log_hist[y][x] = log(1.0 + histogram[y][x]);
            if (log_hist[y][x] > max_log) max_log = log_hist[y][x];
        }
    }

    // PPM (P6, RGB, グレースケール) 出力
    fp = fopen("unit_histogram_log.ppm", "wb");
    if (!fp) { perror("fopen"); return 1; }

    fprintf(fp, "P6\n%d %d\n255\n", SOM_X, SOM_Y);

    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            unsigned char color;
            if (max_log > 0)
                color = (unsigned char)(255.0 * log_hist[y][x] / max_log);
            else
                color = 0;
            fputc(color, fp);
            fputc(color, fp);
            fputc(color, fp);
        }
    }

    fclose(fp);
    printf("対数スケーリングPPM画像を unit_histogram_log.ppm に出力しました。\n");
    return 0;
}

===== カラー版
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define SOM_Y 257
#define SOM_X 257

int main() {
    int max_label[SOM_Y][SOM_X];      // 各ユニットの最大ラベルのマッピング数
    int second_label[SOM_Y][SOM_X];   // 各ユニットの次点ラベル数

    // CSVファイルから読み込む想定
    FILE *fp = fopen("unit_label_counts.csv", "r"); // max,second の順で2列
    if (!fp) { perror("fopen"); return 1; }

    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            if (x < SOM_X - 1)
                fscanf(fp, "%d,%d,", &max_label[y][x], &second_label[y][x]);
            else
                fscanf(fp, "%d,%d", &max_label[y][x], &second_label[y][x]);
        }
    }
    fclose(fp);

    // 対数スケーリング
    double log_max[SOM_Y][SOM_X], log_second[SOM_Y][SOM_X];
    double max_val = 0.0, second_val = 0.0;

    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            log_max[y][x] = log(1.0 + max_label[y][x]);
            log_second[y][x] = log(1.0 + second_label[y][x]);
            if (log_max[y][x] > max_val) max_val = log_max[y][x];
            if (log_second[y][x] > second_val) second_val = log_second[y][x];
        }
    }

    // PPM (P6) 出力
    fp = fopen("unit_label_map.ppm", "wb");
    if (!fp) { perror("fopen"); return 1; }

    fprintf(fp, "P6\n%d %d\n255\n", SOM_X, SOM_Y);

    for (int y = 0; y < SOM_Y; y++) {
        for (int x = 0; x < SOM_X; x++) {
            unsigned char r, g, b;
            r = max_val > 0 ? (unsigned char)(255.0 * log_max[y][x] / max_val) : 0;
            g = second_val > 0 ? (unsigned char)(255.0 * log_second[y][x] / second_val) : 0;
            b = 0; // 背景を黒にしたい場合

            fputc(r, fp);
            fputc(g, fp);
            fputc(b, fp);
        }
    }

    fclose(fp);
    printf("カラーPPM画像を unit_label_map.ppm に出力しました。\n");
    return 0;
}

