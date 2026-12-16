// Times kernels of two images on the same data. usage: speed IMAGE IMAGE (made by speed.py)
// For each kernel: the median over 21 runs of the time between two events on the stream, the two
// images in turn, and whether the results are the same bit by bit.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <fstream>
#include <sstream>
#include <vector>
static void ck(const char *what, CUresult r) {
  if (r) {
    const char *s = "";
    cuGetErrorString(r, &s);
    printf("%s: %s\n", what, s);
    exit(1);
  }
}
#define CK(x) ck(#x, x)
static CUstream stream;
static CUdeviceptr buffer(size_t cells) {
  std::vector<uint32_t> v(cells);
  for (size_t i = 0; i < cells; i++) {  // floats, and pairs of BF16, from 1 to 2
    uint32_t x = (uint32_t) i * 0x9e3779b1u;
    v[i] = 0x3f803f80u | ((x >> 7) & 0x007f007fu);
  }
  CUdeviceptr p;
  CK(cuMemAlloc(&p, 4 * cells));
  CK(cuMemcpyHtoD(p, v.data(), 4 * cells));
  return p;
}
struct Job {
  const char *name;
  unsigned grid, block, shared;
  std::vector<void *> args;
  CUdeviceptr out;
  size_t cells;
};
int main(int, char **argv) {
  CUdevice d;
  CUcontext c;
  CUmodule m[2];
  CK(cuInit(0)); CK(cuDeviceGet(&d, 0)); CK(cuDevicePrimaryCtxRetain(&c, d)); CK(cuCtxSetCurrent(c));
  CK(cuStreamCreate(&stream, 0));
  for (int i = 0; i < 2; i++) {
    std::ifstream f(argv[1 + i], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    CK(cuModuleLoadData(&m[i], s.c_str()));
  }
  const unsigned N = 1 << 24, heads = 2048, tiles = 256;
  CUdeviceptr x = buffer(N), y = buffer(N), o = buffer(N), q = buffer(heads * 128), kt = buffer(tiles * 128),
              vt = buffer(tiles * 128), r = buffer(heads * 128);
  float a = 0.5f;
  unsigned at0 = 0, at1 = 512, nt = tiles;
  std::vector<Job> jobs = {
      {"saxpy", N / 256, 256, 0, {&a, &x, &y}, y, N},
      {"rotate", N / 256, 256, 0, {&x, &o}, o, N},
      {"attend", heads, 32, 1024, {&q, &kt, &vt, &r, &nt, &at0, &at1}, r, heads * 128},
  };
  for (auto &j : jobs) {
    std::vector<float> ms[2];
    std::vector<uint32_t> got[2] = {std::vector<uint32_t>(j.cells), std::vector<uint32_t>(j.cells)}, start(j.cells);
    CK(cuMemcpyDtoH(start.data(), j.out, 4 * j.cells));
    for (int run = 0; run < 21; run++)
      for (int i = 0; i < 2; i++) {
        CUfunction f;
        CUevent e[2];
        CK(cuModuleGetFunction(&f, m[i], j.name));
        CK(cuMemcpyHtoD(j.out, start.data(), 4 * j.cells));
        CK(cuEventCreate(&e[0], 0)); CK(cuEventCreate(&e[1], 0));
        CK(cuEventRecord(e[0], stream));
        CK(cuLaunchKernel(f, j.grid, 1, 1, j.block, 1, 1, j.shared, stream, j.args.data(), 0));
        CK(cuEventRecord(e[1], stream));
        CK(cuEventSynchronize(e[1]));
        float t;
        CK(cuEventElapsedTime(&t, e[0], e[1]));
        ms[i].push_back(t);
        CK(cuMemcpyDtoH(got[i].data(), j.out, 4 * j.cells));
      }
    for (auto &v : ms) std::sort(v.begin(), v.end());
    size_t diff = 0;
    for (size_t k = 0; k < j.cells; k++) diff += got[0][k] != got[1][k];
    printf("%-8s %8.3f ms %8.3f ms   (middle half %.3f-%.3f, %.3f-%.3f)   %zu of %zu cells differ\n", j.name, ms[0][10], ms[1][10],
           ms[0][5], ms[0][15], ms[1][5], ms[1][15], diff, j.cells);
  }
}
