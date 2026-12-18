__global__ void step(unsigned int *prompt, unsigned int *own, unsigned int *entry, unsigned int *cache, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x == 16ul));
  __assume(((unsigned long)gridDim.x <= 64ul));
  // not a fact about the launch in C: grid_dim() <= prompt.len()
  // not a fact about the launch in C: prompt.len() == own.len()
  // not a fact about the launch in C: grid_dim() * 16 <= entry.len()
  // not a fact about the launch in C: grid_dim() * 16 <= out.len()
  // not a fact about the launch in C: 4096 <= cache.len()
  // not a fact about the launch in C: forall | i: int | 0 <= i < prompt.len() ==> prompt[i] < 256
  // not a fact about the launch in C: forall | i: int | 0 <= i < own.len() ==> own[i] < 256
  // not a fact about the launch in C: forall | i: int, j: int | 0 <= i < j < own.len() ==> own[i] != own[j]
  // not a fact about the launch in C: forall | i: int, j: int | 0 <= i < prompt.len() && 0 <= j < own.len() && i != j ==> prompt[i] != own[j]
  unsigned int shared = prompt[blockIdx.x];
  unsigned int mine = own[blockIdx.x];
  cache[(mine * 16) + threadIdx.x] = entry[(blockIdx.x * 16) + threadIdx.x];
  __syncthreads();
  unsigned int a = cache[(shared * 16) + threadIdx.x];
  unsigned int b = cache[(mine * 16) + threadIdx.x];
  out[(blockIdx.x * 16) + threadIdx.x] = (a + b);
}
