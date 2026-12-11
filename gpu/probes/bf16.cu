// What a device does with the two BF16 conversions, on every operand there is.
//
//   to     `cvt.rn.bf16.f32` (CUDA's `__float2bfloat16`) on all 2^32 floats, twice: the two
//          passes give an operand to different threads of different blocks. `to-sum` is a sum
//          over all operands of the result times an odd number made from the operand; the two
//          passes must agree. Counted besides, against the rule "a NaN gives 7fff, any other
//          float is rounded to the nearest of its upper 16 bits, a tie to the even one":
//          the operands whose result is something else.
//   from   `cvt.f32.bf16` (`__bfloat162float`) on all 2^16 patterns, twice, summed likewise.
//          Counted: the patterns whose result is not the pattern followed by sixteen zero
//          bits, and the patterns that the two conversions one after the other do not give
//          back (expected: the NaN patterns other than 7fff).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

__device__ __forceinline__ unsigned f_to_bf16(float x) {
    return (unsigned)__bfloat16_as_ushort(__float2bfloat16(x));
}
__device__ __forceinline__ float bf16_to_f(unsigned h) {
    return __bfloat162float(__ushort_as_bfloat16((unsigned short)h));
}

// counters: 0 sum, 1 not the rule
__global__ void to(unsigned long long *counters, int pass) {
    unsigned long long sum = 0, off = 0;
    for (unsigned it = 0; it < 256; it++) {
        unsigned x = (blockIdx.x << 16) | (threadIdx.x << 8) | it;
        if (pass == 1) x = ~x * 0x9e3779b1u;  // another one-to-one assignment of operands to threads
        unsigned h = f_to_bf16(__uint_as_float(x));
        sum += (unsigned long long)h * (2ull * x + 1);
        unsigned rule = (x & 0x7fffffffu) > 0x7f800000u ? 0x7fffu : (unsigned)(((unsigned long long)x + 0x7fffu + ((x >> 16) & 1)) >> 16);
        if (h != rule) off++;
    }
    atomicAdd(&counters[0], sum);
    if (off) atomicAdd(&counters[1], off);
}

// counters: 0 sum, 1 not the pattern followed by zeros, 2 not given back, 3 not given back and not a NaN other than 7fff
__global__ void from(unsigned long long *counters, int pass) {
    unsigned h = blockIdx.x * 256 + threadIdx.x;
    if (pass == 1) h = (~h * 0x9e3779b1u) & 0xffffu;
    unsigned f = __float_as_uint(bf16_to_f(h));
    atomicAdd(&counters[0], (unsigned long long)f * (2ull * h + 1));
    if (f != h << 16) atomicAdd(&counters[1], 1ull);
    if (f_to_bf16(__uint_as_float(f)) != h) {
        atomicAdd(&counters[2], 1ull);
        if (!((h & 0x7fffu) > 0x7f80u && h != 0x7fffu)) atomicAdd(&counters[3], 1ull);
    }
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

int main() {
    unsigned long long *d, c[2][4];
    check(cudaMalloc(&d, sizeof c[0]), "alloc");
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, 0), "properties");
    printf("# compute capability %d.%d, CUDA runtime %d\n", p.major, p.minor, CUDART_VERSION);

    for (int pass = 0; pass < 2; pass++) {
        check(cudaMemset(d, 0, sizeof c[0]), "clear");
        to<<<65536, 256>>>(d, pass);
        check(cudaDeviceSynchronize(), "launch");
        check(cudaMemcpy(c[pass], d, sizeof c[0], cudaMemcpyDeviceToHost), "copy out");
    }
    printf("to-operands 4294967296\nto-sum %016llx\nto-sum-again %016llx\nto-not-the-rule %llu\n", c[0][0], c[1][0],
           c[0][1] + c[1][1]);
    int bad = c[0][0] != c[1][0] || c[0][1] || c[1][1];

    for (int pass = 0; pass < 2; pass++) {
        check(cudaMemset(d, 0, sizeof c[0]), "clear");
        from<<<256, 256>>>(d, pass);
        check(cudaDeviceSynchronize(), "launch");
        check(cudaMemcpy(c[pass], d, sizeof c[0], cudaMemcpyDeviceToHost), "copy out");
    }
    printf("from-patterns 65536\nfrom-sum %016llx\nfrom-sum-again %016llx\nfrom-not-the-pattern %llu\n", c[0][0],
           c[1][0], c[0][1] + c[1][1]);
    printf("round-trip-not-given-back %llu\nround-trip-not-given-back-other %llu\n", c[0][2], c[0][3] + c[1][3]);
    bad |= c[0][0] != c[1][0] || c[0][1] || c[1][1] || c[0][2] != c[1][2] || c[0][3] || c[1][3];
    return bad;
}
