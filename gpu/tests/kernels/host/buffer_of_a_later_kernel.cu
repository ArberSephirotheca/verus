__global__ void reverse(unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x <= 64ul));
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= y.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  __shared__ unsigned int tile[64];
  unsigned int base = blockIdx.x * blockDim.x;
  tile[threadIdx.x] = y[base + threadIdx.x];
  __syncthreads();
  y[base + threadIdx.x] = tile[(blockDim.x - 1) - threadIdx.x];
}

__global__ void add(unsigned int *x, unsigned int *y, unsigned int *z) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= x.len()
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= y.len()
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= z.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  z[i] = (x[i] + y[i]);
}
