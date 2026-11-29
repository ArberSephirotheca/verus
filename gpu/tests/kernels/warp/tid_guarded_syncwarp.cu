__global__ void guarded_syncwarp() {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  if (threadIdx.x < 16) {
    __syncwarp();
  }
}
