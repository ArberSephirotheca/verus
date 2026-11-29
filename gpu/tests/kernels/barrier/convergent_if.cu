__global__ void k() {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  if (threadIdx.x < 17) {
    __syncthreads();
  } else {
    __syncthreads();
  }
}
