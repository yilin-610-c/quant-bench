#include <torch/extension.h>

void silu_and_mul(torch::Tensor& out, torch::Tensor& input);
void invoke_quant(torch::Tensor& codes, torch::Tensor& input, torch::Tensor& scales);

void run(torch::Tensor x, torch::Tensor codes, torch::Tensor scales) {
    auto middle = torch::empty(codes.sizes(), x.options());
    silu_and_mul(middle, x);
    invoke_quant(codes, middle, scales);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
