/* 疑似コード
function HilbertSort(points[], num_points, dim, bitDepth, leaf_size):
    // points: インデックス配列
    // dim: 次元数
    // bitDepth: ビット深度
    // leaf_size: リーフ停止サイズ

    initialize bits[dim] = {false}
    initialize treeNodes[]
    initialize nodeInfo[]

    function hilbertSortSub(start, end, axis, currentBit):
        if end - start + 1 <= leaf_size:
            shuffle points[start..end]
            return makeLeafNode(start, end)

        p = partition(points, start, end, axis, currentBit)

        if leftOrRightEmpty(p):
            if allPointsIdentical(points[start..end]):
                shuffle points[start..end]
                return makeLeafNode(start, end)

        nextAxis = (axis + 1) % dim
        leftChild = hilbertSortSub(start, p-1, nextAxis, currentBit)
        rightChild = hilbertSortSub(p, end, nextAxis, currentBit)

        nodeId = createInternalNode(leftChild, rightChild, axis, currentBit)
        return nodeId

    rootNode = hilbertSortSub(0, num_points-1, 0, 1 << (bitDepth-1))
    return rootNode, treeNodes, nodeInfo
*/
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <assert.h>

void shuffle(int *arr, int n) {
    for (int i = n-1; i > 0; i--) {
        int j = rand() % (i+1);
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

// 単純化したビット読み取り関数（整数をそのまま使用）
int readBit(int value, int bitPos) {
    return (value >> bitPos) & 1;
}

// 単純なパーティション
int partition(int *points, int st, int en, int axis, int bit) {
    int i = st - 1;
    int j = en + 1;
    int di = bit;

    while (1) {
        do { i++; } while (i < j && readBit(points[i], axis) == di);
        do { j--; } while (i < j && readBit(points[j], axis) != di);
        if (i >= j) return i;
        int tmp = points[i]; points[i] = points[j]; points[j] = tmp;
    }
}

// リーフノード作成（インデックス返すだけ）
int makeLeafNode(int start, int end) {
    return (start + end) * 2 + 3;
}

// 全要素同一か判定（単純比較）
bool allPointsIdentical(int *points, int start, int end) {
    for (int i = start + 1; i <= end; i++) {
        if (points[i] != points[start]) return false;
    }
    return true;
}

// 再帰的ソート
int hilbertSortSub(int *points, int start, int end, int dim, int axis, int bit, int leaf_size) {
    if (end - start + 1 <= leaf_size) {
        shuffle(points + start, end - start + 1);
        return makeLeafNode(start, end);
    }

    int p = partition(points, start, end, axis, bit);

    if (p == start || p-1 == end) {
        if (allPointsIdentical(points, start, end)) {
            shuffle(points + start, end - start + 1);
            return makeLeafNode(start, end);
        }
    }

    int nextAxis = (axis + 1) % dim;
    int leftChild = hilbertSortSub(points, start, p-1, dim, nextAxis, bit, leaf_size);
    int rightChild = hilbertSortSub(points, p, end, dim, nextAxis, bit, leaf_size);

    // 内部ノードID（単純化）
    return (leftChild + rightChild) / 2;
}

// メインソート関数
int hilbertSort(int *points, int num_points, int dim, int bit, int leaf_size) {
    return hilbertSortSub(points, 0, num_points - 1, dim, 0, bit, leaf_size);
}

int main() {
    srand((unsigned int)time(NULL));

    int points[] = {7, 3, 5, 1, 4, 6, 2, 0};
    int n = sizeof(points)/sizeof(points[0]);

    int root = hilbertSort(points, n, 8, 7, 2);

    printf("Root node id: %d\n", root);
    printf("Sorted points: ");
    for (int i = 0; i < n; i++) printf("%d ", points[i]);
    printf("\n");

    return 0;
}
