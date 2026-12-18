// Scalar decoder, independent of the tensor transposes and upstream packer.
#include <cstdint>
extern "C" void decode(int n, int k, const uint8_t* packed, const uint8_t* scales,
                       const uint8_t* offsets, uint8_t* codes, int8_t* weights) {
    for (int row = 0; row < n; ++row) {
        int tile = row / 32, high = row % 32 / 16, quarter = row % 16 / 8, lane = row % 8;
        int meta = tile * 32 + lane * 4 + high * 2 + quarter;
        for (int col = 0; col < k; ++col) {
            int block = (tile * (k / 32) + col / 32) * 512;
            int index = block + 64 * lane + 16 * (col % 16 / 4) + 8 * (col % 32 / 16)
                              + 4 * quarter + col % 4;
            int q = (packed[index] >> (4 * high)) & 15;
            int group = (col / 128) * n + meta;
            int raw = (q * scales[group] + offsets[group]) & 255;
            codes[row * k + col] = q;
            weights[row * k + col] = raw < 128 ? raw : raw - 256;
        }
    }
}
