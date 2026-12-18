__global__ void step(unsigned int *prompt, unsigned int *own, unsigned int *cache) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x == 16ul));
  // not a fact about the launch in C: grid_dim() <= prompt.len()
  // not a fact about the launch in C: prompt.len() == own.len()
  // not a fact about the launch in C: 4096 <= cache.len()
  // not a fact about the launch in C: forall | i: int | 0 <= i < prompt.len() ==> prompt[i] < 256
  // not a fact about the launch in C: forall | i: int | 0 <= i < own.len() ==> own[i] < 256
  // not a fact about the launch in C: forall | i: int, j: int | 0 <= i < j < own.len() ==> own[i] != own[j]
  // not a fact about the launch in C: forall | i: int, j: int | 0 <= i < prompt.len() && 0 <= j < own.len() ==> prompt[i] != own[j]
  unsigned int from = prompt[blockIdx.x];
  unsigned int to = own[blockIdx.x];
  cache[(to * 16) + threadIdx.x] = (cache[(from * 16) + threadIdx.x] + blockIdx.x);
}
