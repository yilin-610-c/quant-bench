m.def("run", [](torch::Tensor x, torch::Tensor ids, torch::Tensor hist,
                torch::Tensor pages) {
  const int m = x.size(0);
  const int p = ids.size(2);
  TORCH_CHECK(m >= 1 && m <= 8 && p >= 1 && p <= 3, "unsupported KV4 size");
  auto q = x.narrow(1, 0, 4096).view({m,32,128});
  auto k = x.narrow(1, 4096, 1024).view({m,8,128});
  auto v = x.narrow(1, 5120, 1024).view({m,8,128});
  auto ptr = torch::empty({m,2,128}, ids.options().dtype(torch::kInt64));
  auto lengths = torch::empty_like(hist);
  launch_prepare_kv4(ids.data_ptr<int32_t>(), hist.data_ptr<int32_t>(),
                     ptr.data_ptr<int64_t>(), lengths.data_ptr<int32_t>(),
                     m, p, reinterpret_cast<int64_t>(pages.data_ptr()),
                     pages.stride(0), pages.size(0)-1,
                     at::cuda::getCurrentCUDAStream().stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // For this fixed short-context path the host scalar dispatches/sizes the kernel.
  // Actual RoPE and cache positions use the per-request lengths, including +1.
  const int timestep_bound = 64 * p;
  return single_query_attention(q,k,v,ptr,lengths,c10::nullopt,8192,64,512,
          timestep_bound,128,500000.f,true,true,true);
});
