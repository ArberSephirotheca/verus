// What `cp.async` leaves in shared memory when it is given a source size, after the wait.
//
//   four      64 threads; thread t fills s[t] with a mark, then, after a barrier, copies 4 bytes
//             from a cell of x to s[t] with `cp.async.ca.shared.global [..], [..], 4, n`, where
//             n is 4 (take) or 0. After commit, wait and a barrier, its NEIGHBOUR reads s[t].
//   sixteen   16 threads; thread t does the same with the four cells s[4t .. 4t+3] and
//             `cp.async.cg.shared.global [..], [..], 16, n`, where n is 16 or 0.
//   Each is launched twice, so that every thread is seen with n = 0 and with the full size.
//   Printed per copy: take, what the source cells hold, what the destination held before the
//   copy and what it holds after the wait.
//
//   Also printed: the address of the shared array (declared `alignas(16)`) modulo 16, and the
//   largest remainder modulo 16 of the addresses of 64 device allocations of different sizes.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

static const unsigned MARK = 0xdeadbeefu;

__device__ __forceinline__ void copy4(unsigned *dst, const unsigned *src, unsigned bytes) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void copy16(unsigned *dst, const unsigned *src, unsigned bytes) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__global__ void four(const unsigned *x, unsigned long long takes, unsigned *before, unsigned *after, unsigned *where) {
    __shared__ unsigned char first[4];
    __shared__ alignas(16) unsigned s[64];
    unsigned t = threadIdx.x, next = (t + 1) % 64;
    if (t < 4) first[t] = (unsigned char)t;
    s[t] = MARK;
    __syncthreads();
    before[next] = s[next];
    __syncthreads();
    copy4(&s[t], &x[(7 * t + 3) % 64], ((takes >> t) & 1) ? 4 : 0);
    commit();
    wait_all();
    __syncthreads();
    after[next] = s[next];
    if (t == 0) where[0] = (unsigned)__cvta_generic_to_shared(s) % 16 + first[0];
}

__global__ void sixteen(const unsigned *x, unsigned takes, unsigned *before, unsigned *after) {
    __shared__ alignas(16) unsigned s[64];
    unsigned t = threadIdx.x, next = (t + 1) % 16;
    for (int c = 0; c < 4; c++) s[4 * t + c] = MARK;
    __syncthreads();
    for (int c = 0; c < 4; c++) before[4 * next + c] = s[4 * next + c];
    __syncthreads();
    copy16(&s[4 * t], &x[4 * ((5 * t + 2) % 16)], ((takes >> t) & 1) ? 16 : 0);
    commit();
    wait_all();
    __syncthreads();
    for (int c = 0; c < 4; c++) after[4 * next + c] = s[4 * next + c];
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

int main() {
    unsigned x[64], before[64], after[64], where = 99;
    for (int j = 0; j < 64; j++) x[j] = 0x51000000u | j;
    unsigned *dx, *dbefore, *dafter, *dwhere;
    check(cudaMalloc(&dx, sizeof x), "alloc");
    check(cudaMalloc(&dbefore, sizeof x), "alloc");
    check(cudaMalloc(&dafter, sizeof x), "alloc");
    check(cudaMalloc(&dwhere, 4), "alloc");
    check(cudaMemcpy(dx, x, sizeof x, cudaMemcpyHostToDevice), "copy in");
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, 0), "properties");
    printf("# compute capability %d.%d, CUDA runtime %d\n", p.major, p.minor, CUDART_VERSION);

    for (int launch = 0; launch < 2; launch++) {
        unsigned long long takes = launch ? 0xaaaaaaaaaaaaaaaaull : 0x5555555555555555ull;
        four<<<1, 64>>>(dx, takes, dbefore, dafter, dwhere);
        check(cudaDeviceSynchronize(), "launch");
        check(cudaMemcpy(before, dbefore, sizeof x, cudaMemcpyDeviceToHost), "copy out");
        check(cudaMemcpy(after, dafter, sizeof x, cudaMemcpyDeviceToHost), "copy out");
        check(cudaMemcpy(&where, dwhere, 4, cudaMemcpyDeviceToHost), "copy out");
        for (int t = 0; t < 64; t++)
            printf("four take=%d source=%08x before=%08x after=%08x\n", (int)((takes >> t) & 1), x[(7 * t + 3) % 64],
                   before[t], after[t]);
    }
    for (int launch = 0; launch < 2; launch++) {
        unsigned takes = launch ? 0x5a5au : 0xa5a5u;
        sixteen<<<1, 16>>>(dx, takes, dbefore, dafter);
        check(cudaDeviceSynchronize(), "launch");
        check(cudaMemcpy(before, dbefore, sizeof x, cudaMemcpyDeviceToHost), "copy out");
        check(cudaMemcpy(after, dafter, sizeof x, cudaMemcpyDeviceToHost), "copy out");
        for (int t = 0; t < 16; t++) {
            const unsigned *src = &x[4 * ((5 * t + 2) % 16)], *b = &before[4 * t], *a = &after[4 * t];
            printf("sixteen take=%d source=%08x,%08x,%08x,%08x before=%08x,%08x,%08x,%08x after=%08x,%08x,%08x,%08x\n",
                   (int)((takes >> t) & 1), src[0], src[1], src[2], src[3], b[0], b[1], b[2], b[3], a[0], a[1], a[2], a[3]);
        }
    }
    printf("shared-array-address-mod-16 %u\n", where);

    size_t worst = 0;
    void *held[64];
    for (int i = 0; i < 64; i++) {
        check(cudaMalloc(&held[i], 4 * (i + 1) + (i % 3)), "alloc");
        if ((size_t)held[i] % 16 > worst) worst = (size_t)held[i] % 16;
    }
    for (int i = 0; i < 64; i++) cudaFree(held[i]);
    printf("allocation-address-mod-16 %zu\n", worst);
    return 0;
}
