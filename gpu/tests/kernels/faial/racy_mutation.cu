__global__ void saxpy(unsigned int a, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() + 1 <= y.len()
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= x.len()
  __assume((((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) + 1ul) <= 4294967295ul));
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  unsigned int flag = 0;
  if ((i % 2) != 0) {
    flag = 1;
  }
  y[i] = (a * x[i]);
  if (flag != 0) {
    y[i + 1] = (a * x[i]);
  }
}
