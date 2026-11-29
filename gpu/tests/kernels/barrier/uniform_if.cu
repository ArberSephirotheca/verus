__global__ void relax(unsigned int n, unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  x[threadIdx.x] = 1;
  if (n > 4) {
    __syncthreads();
    unsigned int neighbour = (threadIdx.x + 1) % blockDim.x;
    out[threadIdx.x] = x[neighbour];
  }
}
