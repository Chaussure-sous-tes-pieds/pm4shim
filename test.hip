// test.hip : chaîne de N noyaux dépendants (chaque noyau lit les sorties d'AUTRES workgroups du précédent,
// + un noyau à LDS dynamique), lancée en graphe HIP. Résultat comparé bit à bit à une référence CPU.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>
#define HC(x) do{hipError_t e=(x); if(e){printf("HIP %s @%d\n",hipGetErrorString(e),__LINE__);exit(1);}}while(0)
__global__ void step(const unsigned* a, unsigned* b, int n, unsigned salt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  unsigned j = (i * 7u + 131u * salt + 3u) % n;            // autre workgroup
  b[i] = a[j] * 2654435761u + a[i] + salt;
}
__global__ void lds(const unsigned* a, unsigned* b, int n, unsigned salt) {
  extern __shared__ unsigned sh[];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  sh[t] = i < n ? a[i] : 0; __syncthreads();
  if (i < n) b[i] = sh[(t + 1) % blockDim.x] ^ (sh[t] + salt);
}
static unsigned host_step(const std::vector<unsigned>& a, std::vector<unsigned>& b, int n, unsigned salt, bool isl, int bs) {
  for (int i = 0; i < n; i++) {
    if (!isl) { unsigned j = (i * 7u + 131u * salt + 3u) % n; b[i] = a[j] * 2654435761u + a[i] + salt; }
    else { int t = i % bs, base = i - t; b[i] = a[base + (t + 1) % bs] ^ (a[i] + salt); }
  }
  return 0;
}
int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 2000, n = argc > 2 ? atoi(argv[2]) : 4096, R = argc > 3 ? atoi(argv[3]) : 10;
  const int BS = 256;
  unsigned *a, *b; HC(hipMalloc(&a, n * 4)); HC(hipMalloc(&b, n * 4));
  std::vector<unsigned> h(n), h2(n);
  for (int i = 0; i < n; i++) h[i] = i * 2246822519u + 1;
  hipStream_t s; HC(hipStreamCreate(&s));
  hipGraph_t g; hipGraphExec_t ge;
  HC(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
  for (int k = 0; k < N; k++) {
    const unsigned* src = (k & 1) ? b : a; unsigned* dst = (k & 1) ? a : b;
    if (k % 5 == 4) lds<<<n / BS, BS, BS * 4, s>>>(src, dst, n, k); else step<<<n / BS, BS, 0, s>>>(src, dst, n, k);
  }
  HC(hipStreamEndCapture(s, &g)); HC(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
  // référence CPU
  std::vector<unsigned> ref = h, tmp(n);
  for (int k = 0; k < N; k++) { host_step(ref, tmp, n, k, k % 5 == 4, BS); ref.swap(tmp); }
  int bad_runs = 0; double best = 1e30;
  for (int r = 0; r < R; r++) {
    HC(hipMemcpy(a, h.data(), n * 4, hipMemcpyHostToDevice));
    HC(hipDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    HC(hipGraphLaunch(ge, s)); HC(hipStreamSynchronize(s));
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (r) best = std::min(best, us);
    HC(hipMemcpy(h2.data(), (N & 1) ? b : a, n * 4, hipMemcpyDeviceToHost));
    int bad = 0; for (int i = 0; i < n; i++) bad += h2[i] != ref[i];
    if (bad) bad_runs++;
    if (bad && bad_runs < 3) printf("run %d : %d valeurs fausses\n", r, bad);
  }
  printf("N=%d n=%d : meilleur %.1f us (%.3f us/noyau) ; runs faux %d/%d\n", N, n, best, best / N, bad_runs, R);
  return bad_runs != 0;
}
