__global__ void assign(unsigned int *pt) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 8ul));
  // not a fact about the launch in C: pt.len() == 8
  pt[threadIdx.x] = (3 * threadIdx.x) % 4;
}

__global__ void gather(unsigned int *pt, unsigned int *kv, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x <= 2ul));
  __assume(((unsigned long)blockDim.x == 64ul));
  // not a fact about the launch in C: pt.len() == 8
  // not a fact about the launch in C: kv.len() == 4 * 8
  // not a fact about the launch in C: out.len() == 2 * 64
  // not a fact about the launch in C: forall | i: int | 0 <= i < 8 ==> pt[i] < 4
  unsigned int r = threadIdx.x / 8;
  unsigned int c = threadIdx.x % 8;
  out[(blockIdx.x * 64) + threadIdx.x] = kv[(pt[r] * 8) + c];
}
