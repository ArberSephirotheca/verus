__global__ void k(unsigned int *a, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x <= 32ul));
  // not a fact about the launch in C: 1 <= a.len()
  // not a fact about the launch in C: 1032 <= out.len()
  unsigned int t = threadIdx.x;
  unsigned int base = a[t / 32];
  if (base < 1000) {
    out[base + t] = t;
  }
}
