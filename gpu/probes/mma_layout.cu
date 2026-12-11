// What a device does with `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, observed
// without a layout in mind: this file names lanes, registers and halves of registers, never a
// row or a column.
//
//   ab   one warp per pair (a place of A, a place of B): BF16 one in that half of that
//        register of that lane of A, BF16 one in that half of that register of that lane of
//        B, zero everywhere else, C zero. Printed: the elements of D that are not zero.
//   c    one warp per place of C: 1.0f there, zero everywhere else. Printed likewise.
//   dep  from `ab` and `c`: the places that an element of D was seen to depend on. Then, on
//        random operands: every other place is given another random value, and the element
//        must not change by a bit. And the same operands in another warp of another launch
//        give the same bits.
//
// A place of A is (lane 0..31, register 0..3, half 0..1), of B (lane, register 0..1, half),
// of C and of D (lane, register 0..3). Half 0 is the lower 16 bits.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

static const unsigned ONE = 0x3f80u;  // 1.0 in BF16
enum { NA = 32 * 4 * 2, NB = 32 * 2 * 2, NC = 32 * 4, ND = 32 * 4 };

__device__ __forceinline__ void mma(float d[4], const unsigned a[4], const unsigned b[2], const float c[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// One warp per block. The operands of block w are 32 lanes x 10 registers at in + 320 * w
// (four of A, two of B, four of C as bits); D goes to out + 128 * w.
__global__ void run(const unsigned *in, unsigned *out) {
    const unsigned *mine = in + 320ull * blockIdx.x + 10 * threadIdx.x;
    unsigned a[4] = {mine[0], mine[1], mine[2], mine[3]};
    unsigned b[2] = {mine[4], mine[5]};
    float c[4], d[4];
    for (int i = 0; i < 4; i++) c[i] = __uint_as_float(mine[6 + i]);
    mma(d, a, b, c);
    for (int i = 0; i < 4; i++) out[128ull * blockIdx.x + 4 * threadIdx.x + i] = __float_as_uint(d[i]);
}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

// operands of `warps` warps -> their D
static std::vector<unsigned> device(const std::vector<unsigned> &in, size_t warps) {
    std::vector<unsigned> out(128 * warps);
    unsigned *din, *dout;
    check(cudaMalloc(&din, in.size() * 4), "alloc");
    check(cudaMalloc(&dout, out.size() * 4), "alloc");
    check(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice), "copy in");
    run<<<(unsigned)warps, 32>>>(din, dout);
    check(cudaDeviceSynchronize(), "launch");
    check(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "copy out");
    cudaFree(din);
    cudaFree(dout);
    return out;
}

static unsigned long long seed = 0x9e3779b97f4a7c15ull;
static unsigned rnd() {
    seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
    return (unsigned)(seed >> 32);
}
// a BF16 value of ordinary size, either sign (exponent field 120..129)
static unsigned rnd_bf16() { return (rnd() & 0x8000u) | ((120 + rnd() % 10) << 7) | (rnd() & 0x7fu); }
static unsigned rnd_f32() { return (rnd() & 0x80000000u) | ((120 + rnd() % 10) << 23) | (rnd() & 0x7fffffu); }

// where a place lives in the 320 words of one warp
static int a_word(int p) { return (p / 8) * 10 + (p % 8) / 2; }
static int b_word(int p) { return (p / 4) * 10 + 4 + (p % 4) / 2; }
static int c_word(int p) { return (p / 4) * 10 + 6 + p % 4; }

int main() {
    const unsigned f_one = 0x3f800000u;
    int odd = 0;
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0), "properties");
    printf("# compute capability %d.%d, CUDA runtime %d\n", prop.major, prop.minor, CUDART_VERSION);

    // ---- ab
    std::vector<unsigned> in(320ull * NA * NB, 0u);
    for (int pa = 0; pa < NA; pa++)
        for (int pb = 0; pb < NB; pb++) {
            unsigned *w = &in[320ull * (pa * NB + pb)];
            w[a_word(pa)] = ONE << (16 * (pa % 2));
            w[b_word(pb)] = ONE << (16 * (pb % 2));
        }
    std::vector<unsigned> out = device(in, NA * NB);
    // depends_a[d] = the places of A that element d of D was seen to depend on, etc.
    std::vector<std::vector<int>> dep_a(ND), dep_b(ND);
    std::vector<int> dep_c(ND, -1);
    long silent = 0, hits = 0;
    for (int pa = 0; pa < NA; pa++)
        for (int pb = 0; pb < NB; pb++) {
            const unsigned *d = &out[128ull * (pa * NB + pb)];
            int n = 0, at = -1;
            for (int e = 0; e < ND; e++) {
                if (d[e] == 0) continue;
                if (d[e] != f_one) {
                    printf("odd ab %d %d %d  %d %d %d -> %d %d bits %08x\n", pa / 8, (pa % 8) / 2, pa % 2,
                           pb / 4, (pb % 4) / 2, pb % 2, e / 4, e % 4, d[e]);
                    odd++;
                }
                n++, at = e;
            }
            if (n == 0) {
                silent++;
                continue;
            }
            if (n > 1) {
                printf("odd ab %d %d %d  %d %d %d -> %d elements\n", pa / 8, (pa % 8) / 2, pa % 2, pb / 4,
                       (pb % 4) / 2, pb % 2, n);
                odd++;
                continue;
            }
            hits++;
            printf("ab %d %d %d  %d %d %d -> %d %d\n", pa / 8, (pa % 8) / 2, pa % 2, pb / 4, (pb % 4) / 2,
                   pb % 2, at / 4, at % 4);
            bool seen = false;
            for (int x : dep_a[at]) seen |= x == pa;
            if (!seen) dep_a[at].push_back(pa);
            seen = false;
            for (int x : dep_b[at]) seen |= x == pb;
            if (!seen) dep_b[at].push_back(pb);
        }
    printf("ab-pairs %d\nab-one %ld\nab-none %ld\n", NA * NB, hits, silent);

    // ---- c
    in.assign(320ull * NC, 0u);
    for (int pc = 0; pc < NC; pc++) in[320ull * pc + c_word(pc)] = f_one;
    out = device(in, NC);
    for (int pc = 0; pc < NC; pc++) {
        const unsigned *d = &out[128ull * pc];
        int n = 0, at = -1;
        for (int e = 0; e < ND; e++)
            if (d[e] != 0) {
                if (d[e] != f_one) odd++;
                n++, at = e;
            }
        if (n != 1) {
            printf("odd c %d %d -> %d elements\n", pc / 4, pc % 4, n);
            odd++;
            continue;
        }
        printf("c %d %d -> %d %d\n", pc / 4, pc % 4, at / 4, at % 4);
        if (dep_c[at] != -1) odd++;
        dep_c[at] = pc;
    }

    // ---- dep
    for (int e = 0; e < ND; e++)
        if (dep_a[e].size() != 16 || dep_b[e].size() != 16 || dep_c[e] == -1) {
            printf("odd dep %d %d: depends on %zu places of A, %zu of B\n", e / 4, e % 4, dep_a[e].size(),
                   dep_b[e].size());
            odd++;
        }
    const int trials = 64;
    long changed = 0, repeated_differently = 0, compared = 0;
    if (odd == 0) {
        // per trial: warp 0 the operands, warp 1 + e the operands with every place that element
        // e was not seen to depend on replaced
        in.assign(320ull * trials * (1 + ND), 0u);
        for (int t = 0; t < trials; t++) {
            unsigned *base = &in[320ull * t * (1 + ND)];
            for (int p = 0; p < NA; p++) base[a_word(p)] |= rnd_bf16() << (16 * (p % 2));
            for (int p = 0; p < NB; p++) base[b_word(p)] |= rnd_bf16() << (16 * (p % 2));
            for (int p = 0; p < NC; p++) base[c_word(p)] = rnd_f32();
            for (int e = 0; e < ND; e++) {
                unsigned *w = base + 320ull * (1 + e);
                for (int p = 0; p < NA; p++) w[a_word(p)] |= rnd_bf16() << (16 * (p % 2));
                for (int p = 0; p < NB; p++) w[b_word(p)] |= rnd_bf16() << (16 * (p % 2));
                for (int p = 0; p < NC; p++) w[c_word(p)] = rnd_f32();
                for (int p : dep_a[e]) {
                    unsigned m = 0xffffu << (16 * (p % 2));
                    w[a_word(p)] = (w[a_word(p)] & ~m) | (base[a_word(p)] & m);
                }
                for (int p : dep_b[e]) {
                    unsigned m = 0xffffu << (16 * (p % 2));
                    w[b_word(p)] = (w[b_word(p)] & ~m) | (base[b_word(p)] & m);
                }
                w[c_word(dep_c[e])] = base[c_word(dep_c[e])];
            }
        }
        out = device(in, trials * (1 + ND));
        for (int t = 0; t < trials; t++) {
            const unsigned *base = &out[128ull * t * (1 + ND)];
            for (int e = 0; e < ND; e++) {
                compared++;
                if (base[128ull * (1 + e) + e] != base[e]) changed++;
            }
        }
        // the same operands, the warps in reverse order, another launch
        std::vector<unsigned> rev(in.size());
        size_t warps = trials * (1 + ND);
        for (size_t w = 0; w < warps; w++) memcpy(&rev[320 * w], &in[320 * (warps - 1 - w)], 320 * 4);
        std::vector<unsigned> again = device(rev, warps);
        for (size_t w = 0; w < warps; w++)
            if (memcmp(&again[128 * w], &out[128 * (warps - 1 - w)], 128 * 4) != 0) repeated_differently++;
        printf("dep-elements-compared %ld\ndep-changed %ld\nrepeat-warps %zu\nrepeat-differs %ld\n", compared,
               changed, warps, repeated_differently);
    }
    printf("odd %d\n", odd);
    return odd == 0 && changed == 0 && repeated_differently == 0 ? 0 : 1;
}
