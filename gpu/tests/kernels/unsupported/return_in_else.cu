__global__ void write_except_first(unsigned int *output) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: output.len() == 32
  if (blockIdx.x > 0) {
    return;
  } else {
    if (threadIdx.x == 0) {
      return;
    }
  }
  output[threadIdx.x] = 1;
}
