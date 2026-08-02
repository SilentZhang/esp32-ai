#include <torch/extension.h>

#include <torch/extension.h>
#include <cstdint>
#include <stdexcept>

torch::Tensor shingle_hash_cuda(
    torch::Tensor doc_buffer,     // uint8, [total_bytes]  1-D
    torch::Tensor byte_offsets,   // int64, [N+1]
    torch::Tensor strides,        // int64, [N]
    torch::Tensor sampled_counts, // int64, [N]
    torch::Tensor write_offsets,  // int64, [N]
    int64_t shingle_sz,
    int64_t seed1,
    int64_t seed2,
    int64_t mod_prime_val,
    int64_t total_sampled
);

torch::Tensor shingle_hash_cuda(
    torch::Tensor doc_buffer,
    torch::Tensor byte_offsets,
    torch::Tensor strides,
    torch::Tensor sampled_counts,
    torch::Tensor write_offsets,
    int64_t shingle_sz,
    int64_t seed1,
    int64_t seed2,
    int64_t mod_prime_val,
    int64_t total_sampled
) {
    TORCH_CHECK(doc_buffer.is_cuda(), "doc_buffer must be CUDA tensor");
    TORCH_CHECK(byte_offsets.is_cuda(), "byte_offsets must be CUDA tensor");
    TORCH_CHECK(strides.is_cuda(), "strides must be CUDA tensor");
    TORCH_CHECK(sampled_counts.is_cuda(), "sampled_counts must be CUDA tensor");
    TORCH_CHECK(write_offsets.is_cuda(), "write_offsets must be CUDA tensor");
    TORCH_CHECK(doc_buffer.scalar_type() == torch::kUInt8, "doc_buffer dtype must be uint8");

    auto opts = torch::TensorOptions().dtype(torch::kLong).device(doc_buffer.device());
    auto out = torch::empty({total_sampled, 2}, opts);  // [M, 2] int64 on CUDA

    int N = sampled_counts.numel();
    if (N <= 0 || total_sampled <= 0) {
        return out;
    }

    int block_size = 128;
    dim3 grid(N);
    dim3 block(block_size);

    // Seed values: the C++ API takes int64_t but we treat them as uint64_t in
    // the kernel; reinterpret via same bit pattern.
    uint64_t u_seed1 = static_cast<uint64_t>(seed1);
    uint64_t u_seed2 = static_cast<uint64_t>(seed2);
    uint64_t u_mod   = static_cast<uint64_t>(mod_prime_val);

    shingle_hash_kernel<<<grid, block>>>(
        reinterpret_cast<const uint8_t*>(doc_buffer.data_ptr()),
        reinterpret_cast<const int64_t*>(byte_offsets.data_ptr()),
        reinterpret_cast<const int64_t*>(strides.data_ptr()),
        reinterpret_cast<const int64_t*>(sampled_counts.data_ptr()),
        reinterpret_cast<const int64_t*>(write_offsets.data_ptr()),
        static_cast<int64_t>(shingle_sz),
        u_seed1,
        u_seed2,
        u_mod,
        reinterpret_cast<int64_t*>(out.data_ptr())
    );

    // Let torch synchronize errors on the next cudaMalloc / memcpy; we don't
    // cudaDeviceSynchronize() here because _batch_signatures_cuda does all
    // tensor creation first, and host copy will synchronize anyway.
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("shingle_hash_cuda", &shingle_hash_cuda,
          "Compute sampled 13-byte shingle splitmix64 hash pairs on CUDA.\n"
          "Returns [total_sampled, 2] int64 tensor (h1, h2 mod prime) on device.");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("shingle_hash_cuda", torch::wrap_pybind_function(shingle_hash_cuda), "shingle_hash_cuda");
}