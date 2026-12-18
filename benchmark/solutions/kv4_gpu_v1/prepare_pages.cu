#include <cuda_runtime.h>
#include <cstdint>

// The upstream dense kernel may look ahead past P. Populate all 128 pointer
// entries for each K and V row, as in the original benchmark binding.
__global__ void prepare_kv4_pages(const int32_t* ids, const int32_t* history,
                                 int64_t* table, int32_t* lengths, int width,
                                 int64_t base, int64_t stride, int spare) {
    const int slot = threadIdx.x;
    const int request = blockIdx.x;
    const int page = slot % 128;
    const int kv = slot / 128;
    const int ix = (request * 2 + kv) * width + page;
    const int id = (page < width) ? ids[ix] : spare;
    table[request * 256 + slot] = base + stride * static_cast<int64_t>(id);
    if (slot == 0) lengths[request] = history[request] + 1;
}

void launch_prepare_kv4(const int32_t* ids, const int32_t* history, int64_t* table,
                        int32_t* lengths, int batch, int width, int64_t base,
                        int64_t stride, int spare, cudaStream_t stream) {
    prepare_kv4_pages<<<batch, 256, 0, stream>>>(ids, history, table, lengths, width,
                                               base, stride, spare);
}
