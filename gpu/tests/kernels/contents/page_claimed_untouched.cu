__global__ void paged(unsigned int *table, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x <= 16ul));
  // not a fact about the launch in C: grid_dim() <= table.len()
  // not a fact about the launch in C: 4096 <= out.len()
  // not a fact about the launch in C: forall | i: int | 0 <= i < table.len() ==> table[i] < 256
  // not a fact about the launch in C: forall | i: int, j: int | 0 <= i < j < table.len() ==> table[i] != table[j]
  unsigned int page = table[blockIdx.x];
  out[(page * 16) + threadIdx.x] = threadIdx.x;
}
