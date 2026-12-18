// What a device does with `sqrt.rn.f32`, on every operand there is.
//
// The instruction is written as PTX, so that no compiler option chooses another one. All 2^32
// floats go through it twice, 2^24 at a time: the second pass gives every operand to another
// thread of another block. The results are copied to the host and compared there, operand by
// operand, with each other and with the square root of the processor (`sqrtf`, which IEEE 754
// rounds to the nearest float).
//
//   sqrt-sum                    a sum over all operands of the result times an odd number made
//                               from the operand: which function it is, in sixteen digits
//   sqrt-twice-differs          operands with two different results in the two passes
//   sqrt-not-the-processor's    operands whose result is not the processor's, bit for bit, where
//                               one of the two is a number
//   sqrt-nan-of-other-bits      operands for which both give a NaN, with different bits
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

__device__ __forceinline__ float root(float x) {
    float r;
    asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// thread i of the grid takes operand base + j, with j = i in pass 0 and another one-to-one
// assignment of the 2^24 operands to the threads in pass 1
__global__ void roots(unsigned *out, unsigned base, int pass) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    unsigned j = pass == 0 ? i : (~i * 0x9e3779b1u) & 0xffffffu;
    out[j] = __float_as_uint(root(__uint_as_float(base + j)));
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

static bool nan(unsigned u) { return (u & 0x7fffffffu) > 0x7f800000u; }

int main() {
    const unsigned chunk = 1u << 24;
    unsigned *d[2], *h[2];
    for (int pass = 0; pass < 2; pass++) {
        check(cudaMalloc(&d[pass], 4ull * chunk), "alloc");
        h[pass] = (unsigned *)malloc(4ull * chunk);
        if (!h[pass]) return 2;
    }
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, 0), "properties");
    printf("# compute capability %d.%d, CUDA runtime %d\n", p.major, p.minor, CUDART_VERSION);

    unsigned long long operands = 0, sum = 0, twice = 0, other = 0, nans = 0;
    for (unsigned c = 0; c < 256; c++) {
        unsigned base = c << 24;
        for (int pass = 0; pass < 2; pass++) {
            check(cudaMemset(d[pass], 0xff, 4ull * chunk), "clear");
            roots<<<65536, 256>>>(d[pass], base, pass);
            check(cudaDeviceSynchronize(), "launch");
            check(cudaMemcpy(h[pass], d[pass], 4ull * chunk, cudaMemcpyDeviceToHost), "copy out");
        }
        for (unsigned j = 0; j < chunk; j++) {
            unsigned x = base + j, mine, a = h[0][j], b = h[1][j];
            float xf, rf;
            memcpy(&xf, &x, 4);
            rf = sqrtf(xf);
            memcpy(&mine, &rf, 4);
            operands++;
            sum += (unsigned long long)a * (2ull * x + 1);
            if (a != b) twice++;
            if (a != mine) {
                if (nan(a) && nan(mine)) nans++; else other++;
            }
        }
    }
    printf("sqrt-operands %llu\nsqrt-sum %016llx\nsqrt-twice-differs %llu\n", operands, sum, twice);
    printf("sqrt-not-the-processor's %llu\nsqrt-nan-of-other-bits %llu\n", other, nans);
    return twice || other;
}
