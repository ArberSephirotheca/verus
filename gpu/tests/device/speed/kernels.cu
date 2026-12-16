// The kernels of `kernels.rs`, as they are written in CUDA.
#include <cuda_bf16.h>

extern "C" __global__ void saxpy(float a, const float *x, float *y) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  y[i] = a * x[i] + y[i];
}

extern "C" __global__ void rotate(const unsigned *x, unsigned *out) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  out[i] = x[blockIdx.x * 256 + (threadIdx.x + 1) % blockDim.x];
}

static __device__ __forceinline__ void copy16(unsigned *s, const unsigned *g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
static __device__ __forceinline__ void mma(float *c, const unsigned *a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ float ex2(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
static __device__ __forceinline__ unsigned pair(float lo, float hi) {
  return __bfloat16_as_ushort(__float2bfloat16(lo)) | (unsigned) __bfloat16_as_ushort(__float2bfloat16(hi)) << 16;
}
static __device__ __forceinline__ float shfl(float v, int mask) { return __shfl_xor_sync(0xffffffff, v, mask); }

extern "C" __global__ void attend(const unsigned *q, const unsigned *kt, const unsigned *vt, float *o, unsigned tiles) {
  __shared__ alignas(16) unsigned sk[128], sv[128];
  unsigned g = threadIdx.x / 4, t = threadIdx.x % 4, b = blockIdx.x * 128;
  unsigned a[4] = {q[b + g * 8 + t], q[b + (g + 8) * 8 + t], q[b + g * 8 + t + 4], q[b + (g + 8) * 8 + t + 4]};
  float acc[4] = {0, 0, 0, 0};
  float m0 = -INFINITY, m1 = -INFINITY, d0 = 0, d1 = 0;
  for (unsigned r = 0; r < tiles; r++) {
    copy16(&sk[4 * threadIdx.x], &kt[128 * r + 4 * threadIdx.x]);
    copy16(&sv[4 * threadIdx.x], &vt[128 * r + 4 * threadIdx.x]);
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
    mma(s0, a, sk[g * 8 + t], sk[g * 8 + t + 4]);
    mma(s1, a, sk[(g + 8) * 8 + t], sk[(g + 8) * 8 + t + 4]);
    float n0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
    float n1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
    n0 = fmaxf(n0, shfl(n0, 1));
    n0 = fmaxf(n0, shfl(n0, 2));
    n1 = fmaxf(n1, shfl(n1, 1));
    n1 = fmaxf(n1, shfl(n1, 2));
    float p0 = m0, p1 = m1;
    m0 = fmaxf(m0, n0);
    m1 = fmaxf(m1, n1);
    float f0 = ex2(p0 - m0), f1 = ex2(p1 - m1);
    acc[0] *= f0, acc[1] *= f0, acc[2] *= f1, acc[3] *= f1;
    float e0[4] = {ex2(s0[0] - m0), ex2(s0[1] - m0), ex2(s0[2] - m1), ex2(s0[3] - m1)};
    float e1[4] = {ex2(s1[0] - m0), ex2(s1[1] - m0), ex2(s1[2] - m1), ex2(s1[3] - m1)};
    float w0 = e0[0] + e0[1] + e1[0] + e1[1], w1 = e0[2] + e0[3] + e1[2] + e1[3];
    w0 += shfl(w0, 1);
    w0 += shfl(w0, 2);
    w1 += shfl(w1, 1);
    w1 += shfl(w1, 2);
    d0 = d0 * f0 + w0;
    d1 = d1 * f1 + w1;
    unsigned p[4] = {pair(e0[0], e0[1]), pair(e0[2], e0[3]), pair(e1[0], e1[1]), pair(e1[2], e1[3])};
    mma(acc, p, sv[g * 8 + t], sv[g * 8 + t + 4]);
    __syncthreads();
  }
  o[b + g * 8 + 2 * t] = acc[0] / d0;
  o[b + g * 8 + 2 * t + 1] = acc[1] / d0;
  o[b + (g + 8) * 8 + 2 * t] = acc[2] / d1;
  o[b + (g + 8) * 8 + 2 * t + 1] = acc[3] / d1;
}
