__global__ void per_warp_broadcast(unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= out.len()
  __shared__ unsigned int row[32];
  unsigned int warp = threadIdx.x / 32;
  unsigned int lane = threadIdx.x % 32;
  if (lane == 0) {
    row[warp] = (warp * 7);
  }
  __syncwarp();
  out[threadIdx.x] = row[warp];
}
