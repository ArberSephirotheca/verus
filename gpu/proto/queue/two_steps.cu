// Two steps of a host that queues its work, in four ways (RFC 0017): when may the host refill the
// page-locked buffer that a queued copy reads? Step 1 is to read page 3 of the cache (300), and
// the host then prepares step 2, page 5 (500). Not part of the checked items: run it by hand.
//   nvcc -arch=native -O2 -o two_steps two_steps.cu && ./two_steps
#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("error %s\n", cudaGetErrorString(e)); return 1; } } while (0)
__global__ void read_page(const unsigned *pt, const unsigned *cache, unsigned *o) {
    o[threadIdx.x] = cache[pt[0] * 32 + threadIdx.x];
}
// an earlier step, still running when the host goes on
__global__ void earlier_step(unsigned *z, unsigned n) {
    unsigned v = threadIdx.x;
    for (unsigned i = 0; i < n; i++) v = v * 1664525u + 1013904223u;
    z[threadIdx.x] = v;
}
static double ms(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}
int main() {
    unsigned *pt, *cache, *o, *z, *staging, *second, *out;
    CK(cudaMalloc(&pt, 4)); CK(cudaMalloc(&cache, 1024)); CK(cudaMalloc(&o, 128)); CK(cudaMalloc(&z, 128));
    CK(cudaMallocHost(&staging, 4)); CK(cudaMallocHost(&second, 4)); CK(cudaMallocHost(&out, 128));
    unsigned c[256] = {0}; c[3 * 32] = 300; c[5 * 32] = 500;
    CK(cudaMemcpy(cache, c, 1024, cudaMemcpyHostToDevice));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t copied; CK(cudaEventCreate(&copied));
    const char *name[4] = {"wait for the whole queue before refilling", "wait for the copy only", "no wait", "no wait, step 2 uses a second buffer"};
    for (int mode = 0; mode < 4; mode++) {
        int wrong = 0; unsigned last = 0; double host = 0;
        for (int rep = 0; rep < 20; rep++) {
            CK(cudaStreamSynchronize(s));
            out[0] = 0;
            earlier_step<<<1, 32, 0, s>>>(z, 20000000u);
            auto t = std::chrono::steady_clock::now();
            staging[0] = 3;                                                    // step 1: request A
            CK(cudaMemcpyAsync(pt, staging, 4, cudaMemcpyHostToDevice, s));
            CK(cudaEventRecord(copied, s));
            read_page<<<1, 32, 0, s>>>(pt, cache, o);
            CK(cudaMemcpyAsync(out, o, 128, cudaMemcpyDeviceToHost, s));
            if (mode == 0) CK(cudaStreamSynchronize(s));
            if (mode == 1) CK(cudaEventSynchronize(copied));
            (mode == 3 ? second : staging)[0] = 5;                                     // prepare step 2: request B
            host += ms(t);
            CK(cudaStreamSynchronize(s));
            last = out[0];
            if (last != 300) wrong++;
        }
        printf("%-44s step 1 read %3u   wrong %2d of 20   host free after %.2f ms\n", name[mode], last, wrong, host / 20);
    }
}
