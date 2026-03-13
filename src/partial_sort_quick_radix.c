#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NARROW_SKETCH
typedef unsigned sketch_type; // 32ビット以下
#else
typedef unsigned long long sketch_type; // 33ビット以上
#endif

typedef struct {
    sketch_type code;   // Graycode
    int id;             // 元のID（ユニット番号 or 入力番号）
    char is_unit;       // true = SOMユニット, false = 入力
} graycode_with_id_t;

/////////////////////////////
// Quick Partial Sort
/////////////////////////////

// 配列 arr[i..j] を quicksort 風にソート
// 区間内に SOM ユニットが 1 個以下になったら打ち切る
void quick_partial_sort(graycode_with_id_t arr[], int i, int j) {
    if (i >= j) return;

    int left = i, right = j;
    graycode_with_id_t pivot = arr[(i+j)/2];

    while (left <= right) {
        while (arr[left].code < pivot.code) left++;
        while (arr[right].code > pivot.code) right--;
        if (left <= right) {
            graycode_with_id_t tmp = arr[left];
            arr[left] = arr[right];
            arr[right] = tmp;
            left++; right--;
        }
    }

    // SOMユニットが1個以下かチェック
    int count_units = 0;
    for (int k = i; k <= j; k++) {
        if (arr[k].is_unit) count_units++;
    }
    if (count_units <= 1) return;

    if (i < right) quick_partial_sort(arr, i, right);
    if (left < j) quick_partial_sort(arr, left, j);
}

/////////////////////////////
// Radix Sort Graycode
/////////////////////////////

void radix_sort_graycode(graycode_with_id_t arr[], int n) {
    const int BITS = 8;                  // バケット幅
    const int BUCKET = 1 << BITS;        // 256
    int total_bits = sizeof(sketch_type)*8;
    graycode_with_id_t *tmp = (graycode_with_id_t*)malloc(n*sizeof(graycode_with_id_t));
    if (!tmp) { fprintf(stderr,"malloc failed\n"); return; }

    for (int shift = 0; shift < total_bits; shift += BITS) {
        int count[BUCKET] = {0};

        // カウント
        for (int i = 0; i < n; i++) {
            int idx = (arr[i].code >> shift) & (BUCKET-1);
            count[idx]++;
        }

        // 累積和
        for (int i = 1; i < BUCKET; i++) count[i] += count[i-1];

        // 配列コピー（後ろから安定ソート）
        for (int i = n-1; i >=0; i--) {
            int idx = (arr[i].code >> shift) & (BUCKET-1);
            tmp[--count[idx]] = arr[i];
        }

        // コピー戻し
        memcpy(arr, tmp, n*sizeof(graycode_with_id_t));
    }

    free(tmp);
}



#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef NARROW_SKETCH
typedef unsigned sketch_type; // 32ビット以下
#else
typedef unsigned long long sketch_type; // 33ビット以上
#endif

typedef struct {
    sketch_type code;   // Graycode に変換済み
    int id;             // ユニット番号 or 入力番号
    char is_unit;       // 1 = SOMユニット, 0 = 入力
} graycode_with_id_t;

// ------------------------
// Quick Partial Sort
// ------------------------
// ソート区間内の SOMユニットが1個以下になったら打ち切り
// arr[i..j] を Graycode順に部分ソート
// ------------------------
void quick_partial_sort(graycode_with_id_t arr[], int left, int right) {
    if (left >= right) return;

    // pivot = 中央要素
    sketch_type pivot = arr[(left + right)/2].code;
    int i = left;
    int j = right;

    int unit_count = 0;
    for (int k = left; k <= right; k++)
        if (arr[k].is_unit) unit_count++;
    if (unit_count <= 1) return; // 打ち切り条件

    while (i <= j) {
        while (arr[i].code < pivot) i++;
        while (arr[j].code > pivot) j--;
        if (i <= j) {
            graycode_with_id_t tmp = arr[i];
            arr[i] = arr[j];
            arr[j] = tmp;
            i++;
            j--;
        }
    }

    if (left < j) quick_partial_sort(arr, left, j);
    if (i < right) quick_partial_sort(arr, i, right);
}

// ------------------------
// Radix Sort (64bitまで対応)
// ------------------------
void radix_sort_graycode(graycode_with_id_t arr[], int n) {
    graycode_with_id_t *tmp = malloc(sizeof(graycode_with_id_t) * n);
    if (!tmp) {
        fprintf(stderr, "malloc failed in radix_sort_graycode\n");
        exit(1);
    }

    int shift, bucket;
    const int BITS = 8;          // 8ビットずつ処理
    const int BUCKETS = 1 << BITS; // 256
    int count[BUCKETS];
    int prefix[BUCKETS];

    for (shift = 0; shift < 64; shift += BITS) {
        memset(count, 0, sizeof(count));

        // カウント
        for (int i = 0; i < n; i++) {
            bucket = (arr[i].code >> shift) & (BUCKETS - 1);
            count[bucket]++;
        }

        // prefix sum
        prefix[0] = 0;
        for (int b = 1; b < BUCKETS; b++)
            prefix[b] = prefix[b-1] + count[b-1];

        // 配置
        for (int i = 0; i < n; i++) {
            bucket = (arr[i].code >> shift) & (BUCKETS - 1);
            tmp[prefix[bucket]++] = arr[i];
        }

        // 戻す
        memcpy(arr, tmp, sizeof(graycode_with_id_t) * n);
    }

    free(tmp);
}

// ------------------------
// 使用例
// ------------------------
int main() {
    graycode_with_id_t arr[10] = {
        {15, 0, 1}, {3, 1, 0}, {7, 2, 1}, {10, 3, 0}, {5, 4, 0},
        {12, 5, 1}, {1, 6, 0}, {8, 7, 0}, {0, 8, 1}, {6, 9, 0}
    };

    printf("Before sort:\n");
    for (int i = 0; i < 10; i++)
        printf("%llu(%d,%d) ", arr[i].code, arr[i].id, arr[i].is_unit);
    printf("\n");

    // Quick Partial Sort 例
    quick_partial_sort(arr, 0, 9);

    printf("After quick_partial_sort:\n");
    for (int i = 0; i < 10; i++)
        printf("%llu(%d,%d) ", arr[i].code, arr[i].id, arr[i].is_unit);
    printf("\n");

    // Radix Sort 例
    // radix_sort_graycode(arr, 10);

    return 0;
}