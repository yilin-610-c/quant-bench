// qkbench glue inserted in the original pybind module. The CUDA kernels are unchanged.
m.def("run", [](torch::Tensor x, torch::Tensor ids, torch::Tensor hist,
                torch::Tensor pages, torch::Tensor y) {
  const int m = x.size(0);
  auto q = x.narrow(1, 0, 4096).view({m,32,128});
  auto k = x.narrow(1, 4096, 1024).view({m,8,128});
  auto v = x.narrow(1, 5120, 1024).view({m,8,128});
  auto lengths = hist + 1;
  // Use the original 8192-token capacity. Unused lookahead indices map to the spare page.
  const int64_t base = reinterpret_cast<int64_t>(pages.data_ptr());
  auto ptr = torch::full({m,2,128}, base+(pages.size(0)-1)*pages.stride(0),
                         ids.options().dtype(torch::kInt64));
  ptr.narrow(2,0,ids.size(2)).copy_(ids.to(torch::kInt64)*pages.stride(0)+base);
  y.copy_(single_query_attention(q,k,v,ptr,lengths,c10::nullopt,8192,64,512,
          lengths.max().item<int>(),128,500000.f,true,true,true));
});
