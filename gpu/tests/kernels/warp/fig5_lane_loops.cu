__device__ unsigned int warp_reduce_sum(unsigned int value);

__global__ void lane_loops(unsigned int *result) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 512 <= result.len()
  unsigned int bound = ((threadIdx.x < 16) ? 2 : 4);
  for (unsigned int outer = 0; outer < bound; outer++) {
    for (unsigned int inner = 0; inner < bound; inner++) {
      result[(((outer * 4) + inner) * 32) + threadIdx.x] = warp_reduce_sum(1);
    }
  }
}
