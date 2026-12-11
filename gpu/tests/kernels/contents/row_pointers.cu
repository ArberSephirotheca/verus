__global__ void row_sums(unsigned int n, unsigned int nnz, unsigned int *row, unsigned int *val, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: n < row.len()
  // not a fact about the launch in C: n <= y.len()
  // not a fact about the launch in C: nnz <= val.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  // not a fact about the launch in C: forall | i: int | 0 <= i <= n ==> row[i] <= nnz
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i < n) {
    unsigned int acc = 0;
    for (unsigned int j = row[i]; j < row[i + 1]; j++) {
      acc = (acc + val[j]);
    }
    y[i] = acc;
  }
}
