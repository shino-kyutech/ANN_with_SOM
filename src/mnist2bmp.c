#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma pack(push, 1) // 構造体をパックして余白なし

// BMP ヘッダ（14 バイト）
typedef struct {
    uint16_t bfType;      // 'BM' = 0x4D42
    uint32_t bfSize;      // ファイル全体サイズ
    uint16_t bfReserved1; // 0
    uint16_t bfReserved2; // 0
    uint32_t bfOffBits;   // 画像データまでのオフセット
} BMPFileHeader;

// DIB ヘッダ（BITMAPINFOHEADER 40 バイト）
typedef struct {
    uint32_t biSize;          // 40
    int32_t  biWidth;         // 幅
    int32_t  biHeight;        // 高さ
    uint16_t biPlanes;        // 1
    uint16_t biBitCount;      // 8bit = グレースケール
    uint32_t biCompression;   // 0 = BI_RGB
    uint32_t biSizeImage;     // 画像データサイズ
    int32_t  biXPelsPerMeter; // 解像度
    int32_t  biYPelsPerMeter;
    uint32_t biClrUsed;       // パレット数
    uint32_t biClrImportant;  // 重要パレット数
} BMPInfoHeader;

#pragma pack(pop)

int main() {
    const char* mnist_file = "t10k-images-idx3-ubyte"; // MNIST データ
    FILE* f = fopen(mnist_file, "rb");
    if (!f) { perror("fopen"); return 1; }

    // ヘッダ16バイトをスキップ
    fseek(f, 16, SEEK_SET);

    uint8_t image[28*28];
    for (int idx = 0; idx < 10; idx++) { // 例として最初の10枚だけ出力
        if (fread(image, 1, 28*28, f) != 28*28) break;

        char filename[64];
        sprintf(filename, "mnist_%04d.bmp", idx);
        FILE* out = fopen(filename, "wb");
        if (!out) { perror("fopen output"); return 1; }

        // BMP ヘッダ作成
        BMPFileHeader fh;
        BMPInfoHeader ih;

        int row_bytes = 28; // 28ピクセル × 1バイト
        // BMP は行を4バイト境界でパディングする必要あり
        int padded_row_bytes = (row_bytes + 3) & ~3; // 4 の倍数
        int data_size = padded_row_bytes * 28;

        fh.bfType = 0x4D42; // 'BM'
        fh.bfOffBits = sizeof(BMPFileHeader) + sizeof(BMPInfoHeader) + 256*4; // 8bitパレット
        fh.bfSize = fh.bfOffBits + data_size;
        fh.bfReserved1 = fh.bfReserved2 = 0;

        ih.biSize = sizeof(BMPInfoHeader);
        ih.biWidth = 28;
        ih.biHeight = 28; // 下から上に書く
        ih.biPlanes = 1;
        ih.biBitCount = 8;
        ih.biCompression = 0;
        ih.biSizeImage = data_size;
        ih.biXPelsPerMeter = ih.biYPelsPerMeter = 0;
        ih.biClrUsed = 256;
        ih.biClrImportant = 256;

        fwrite(&fh, sizeof(fh), 1, out);
        fwrite(&ih, sizeof(ih), 1, out);

        // グレースケールパレット（0 = 黒, 255 = 白）
        for (int i = 0; i < 256; i++) {
            uint8_t rgb[4] = {i, i, i, 0}; // B,G,R,0
            fwrite(rgb, 1, 4, out);
        }

    	// BMP は下から上に書くので行を逆順に書き込む
        uint8_t padding[3] = {0,0,0};
        for (int y = 27; y >= 0; y--) {
            fwrite(&image[y*28], 1, 28, out);
            fwrite(padding, 1, padded_row_bytes - 28, out); // パディング
        }

        fclose(out);
    }

    fclose(f);
    printf("出力完了\n");
    return 0;
}
