__global__ void dup_site(unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 32 <= out.len()
  __shared__ unsigned int scratch[1];
  if (threadIdx.x < 16) {
    if (threadIdx.x == 0) {
      scratch[0] = threadIdx.x;
    }
    __syncwarp();
  } else {
    __syncwarp();
    out[threadIdx.x] = scratch[0];
  }
}
