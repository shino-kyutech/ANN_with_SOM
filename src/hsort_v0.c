/*
function HilbertSort(points[], num_points, num_dims, leaf_size):
    if num_points <= leaf_size:
        shuffle(points)
        return leaf_node(points)
    
    axis = choose_current_axis()
    current_bit = highest_bit_position()
    
    # Partition points according to the bit at current axis
    left, right = partition(points, axis, current_bit)
    
    # Early stop if all points are identical
    if all_points_identical(points):
        shuffle(points)
        return leaf_node(points)
    
    # Recursively sort left and right partitions
    left_child  = HilbertSort(left,  size(left),  num_dims, leaf_size)
    right_child = HilbertSort(right, size(right), num_dims, leaf_size)
    
    # Swap children based on bit value to increase Hilbert diversity
    if bit_flip_condition():
        swap(left_child, right_child)
    
    return internal_node(left_child, right_child, axis, current_bit)

*/

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int index;       // 元のポイント番号
    uint8_t *data;   // ポイント座標のビット列
} Point;

typedef struct Node {
    int left;        // 左子ノード (-1なら葉)
    int right;       // 右子ノード (-1なら葉)
    int start;       // ソート範囲開始
    int end;         // ソート範囲終了
    int axis;        // 分割軸
    int bit;         // 分割ビット
} Node;

// ここでは簡略化のため、bitの読み取りは単純関数
int read_bit(uint8_t *data, int axis, int bit_pos) {
    return (data[axis] >> bit_pos) & 1;
}

// ポイント配列をaxisのbit_posでpartition
int partition(Point *points, int start, int end, int axis, int bit_pos) {
    int i = start - 1;
    int j = end + 1;
    while (1) {
        do { i++; } while (i < j && read_bit(points[i].data, axis, bit_pos) == 0);
        do { j--; } while (i < j && read_bit(points[j].data, axis, bit_pos) == 1);
        if (i >= j) return i;
        Point tmp = points[i]; points[i] = points[j]; points[j] = tmp;
    }
}

// ポイントが全て同一か簡易判定
int all_identical(Point *points, int start, int end, int num_dims) {
    for (int i = start + 1; i <= end; i++) {
        for (int d = 0; d < num_dims; d++) {
            if (points[i].data[d] != points[start].data[d])
                return 0;
        }
    }
    return 1;
}

// HilbertSort再帰本体
int hilbert_sort(Point *points, int start, int end, int num_dims, int leaf_size,
                 int axis, int bit_pos, Node *nodes, int *node_count) {
    if (end - start + 1 <= leaf_size || all_identical(points, start, end, num_dims)) {
        // 葉ノード
        int node_id = (*node_count)++;
        nodes[node_id].left = -1;
        nodes[node_id].right = -1;
        nodes[node_id].start = start;
        nodes[node_id].end   = end;
        nodes[node_id].axis  = axis;
        nodes[node_id].bit   = bit_pos;
        return node_id;
    }

    // Partition
    int p = partition(points, start, end, axis, bit_pos);

    // 次の軸とビット
    int next_axis = (axis + 1) % num_dims;
    int next_bit  = bit_pos > 0 ? bit_pos - 1 : bit_pos;

    int left_id  = hilbert_sort(points, start, p - 1, num_dims, leaf_size, next_axis, next_bit, nodes, node_count);
    int right_id = hilbert_sort(points, p, end, num_dims, leaf_size, next_axis, next_bit, nodes, node_count);

    // 内部ノード
    int node_id = (*node_count)++;
    nodes[node_id].left  = left_id;
    nodes[node_id].right = right_id;
    nodes[node_id].start = start;
    nodes[node_id].end   = end;
    nodes[node_id].axis  = axis;
    nodes[node_id].bit   = bit_pos;

    return node_id;
}

int main() {
    // サンプル: 4ポイント、3次元
    uint8_t data[4][3] = {{0,1,3},{1,0,2},{3,2,1},{2,3,0}};
    Point points[4];
    for (int i = 0; i < 4; i++) { points[i].index = i; points[i].data = data[i]; }

    Node nodes[10];
    int node_count = 0;
    int root_id = hilbert_sort(points, 0, 3, 3, 1, 0, 7, nodes, &node_count);

    printf("Hilbert sort tree root: %d, total nodes: %d\n", root_id, node_count);
    return 0;
}
