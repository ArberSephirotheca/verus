__global__ void based(unsigned int *hdr, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: 1 <= hdr.len()
  // not a fact about the launch in C: 1000 + block_idx() * block_dim() + block_dim() <= out.len()
  __assume((((1000ul + ((unsigned long)blockIdx.x * (unsigned long)blockDim.x)) + (unsigned long)blockDim.x) <= 4294967295ul));
  unsigned int base = hdr[0];
  if (base < 1000) {
    out[(base + (blockIdx.x * blockDim.x)) + threadIdx.x] = threadIdx.x;
  }
}
