#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>

// splitmix64: full-avalanche 64¡ú64 mixer, used twice per shingle with two
// different seeds to get a decorrelated pair of 61-bit minhash bases.
// Same statistical quality as the CPU-side two-crc64 pair, but runs in
// pure arithmetic (no crc32 hw required, works on every NVIDIA SM arch).
__device__ __forceinline__ uint64_t splitmix64(uint64_t x, uint64_t seed) {
    x += seed;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// MOD on GPU side matches the Python side: 2^61 - 1 (Mersenne prime, 61-bit).
// We only apply the mod at the very end of the hash chain so both h1 and h2
// live in [0, MOD-1]. Reduction (broadcast mod + min) is done on the torch
// side after h1h2 matrix is written out.
__device__ __forceinline__ uint64_t mod_prime(uint64_t v, uint64_t mod) {
    // Fast reduction mod a prime just below 2^61. Inclusive range so output
    // never equals mod itself.
    uint64_t r = v % mod;
    return r;
}

extern "C" __global__ void shingle_hash_kernel(
    const uint8_t* __restrict__ doc_buffer,      // flat concatenation of all docs (UTF-8 bytes)
    const int64_t* __restrict__ byte_offsets,    // [N_docs+1] byte_offsets[i] = byte start of doc i; byte_offsets[N] = total bytes
    const int64_t* __restrict__ strides,         // [N_docs] stride for sampling
    const int64_t* __restrict__ sampled_counts,  // [N_docs] sampled shingles per doc
    const int64_t* __restrict__ write_offsets,   // [N_docs] write position in out_h1h2 (prefix sum of sampled_counts)
    const int64_t   shingle_sz,                  // _SHINGLE (13)
    const uint64_t  seed1,
    const uint64_t  seed2,
    const uint64_t  mod_prime_val,               // _HASH_MOD = 2^61 - 1
    int64_t* __restrict__ out_h1h2)              // [total_sampled, 2] int64 (h1, h2 on [0, mod-1] stored as signed int64 bit-pattern)
{
    // One block per doc. 128 threads iterate that doc's sampled shingles.
    const int doc_idx = blockIdx.x;
    const int tid     = threadIdx.x;
    const int n_threads = blockDim.x;

    const int64_t start_byte  = byte_offsets[doc_idx];
    const int64_t doc_bytes   = byte_offsets[doc_idx + 1] - start_byte;
    const int64_t total_sh   = doc_bytes - shingle_sz + 1;   // real total (before sampling)
    const int64_t stride     = strides[doc_idx];
    const int64_t count      = sampled_counts[doc_idx];
    const int64_t write_base = write_offsets[doc_idx] * 2;   // *2 because row-major [M,2], every i-th shingle occupies 2 int64 slots

    if (count <= 0 || total_sh <= 0) return;

    const uint8_t* doc = doc_buffer + start_byte;

    for (int64_t k = tid; k < count; k += n_threads) {
        int64_t real_off = k * stride;
        // Load 13 bytes via two overlapping 8-byte reads, then XOR to mix
        // every input byte. Unaligned load is fine on all NV GPUs since
        // SM_35+, and doc buffer is user text (no alignment requirement).
        uint64_t a, b;
        // Use memcpy to avoid UB on misaligned uint64_t* deref.
        __builtin_memcpy(&a, doc + real_off, 8);
        __builtin_memcpy(&b, doc + real_off + 5, 8);
        uint64_t mixed = a ^ b;

        uint64_t h1 = splitmix64(mixed, seed1);
        uint64_t h2 = splitmix64(mixed, seed2);
        h1 = mod_prime(h1, mod_prime_val);
        h2 = mod_prime(h2, mod_prime_val);

        int64_t out_idx = write_base + k * 2;
        // Store unsigned as signed int64 (bit pattern preserved). torch will
        // reinterpret as int64 when loading into tensor; sign doesn't matter
        // because MinHash compares on the unsigned bit-pattern level and
        // then we wrap via the same val<2^63 rule before writing signatures.
        out_h1h2[out_idx + 0] = static_cast<int64_t>(h1);
        out_h1h2[out_idx + 1] = static_cast<int64_t>(h2);
    }
}
