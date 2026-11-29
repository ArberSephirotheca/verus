__device__ unsigned int warp_reduce_sum(unsigned int value);

__global__ void ids(unsigned int *counts, unsigned int *ids_dst) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 32 <= counts.len()
  // not a fact about the launch in C: 1056 <= ids_dst.len()
  unsigned int nex_prev = warp_reduce_sum(counts[threadIdx.x]);
  if (nex_prev < 1024) {
    ids_dst[nex_prev + threadIdx.x] = threadIdx.x;
  }
}
