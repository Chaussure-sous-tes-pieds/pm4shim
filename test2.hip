// test2.hip : synchronisation INTER-FLUX (barrières AQL à dépendances) sous pm4shim.
// (1) flux A : noyau lent qui remplit X ; événement ; flux B attend l'événement puis lance un graphe qui lit X.
//     Si l'attente n'est pas respectée → résultats faux. (2) graphe fork/join (2 branches sur 2 flux, jointure).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#define HC(x) do{hipError_t e=(x); if(e){printf("HIP %s @%d\n",hipGetErrorString(e),__LINE__);exit(1);}}while(0)
__global__ void slow_fill(unsigned* x, int n, unsigned v, int spins) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  unsigned acc = v; for (int k = 0; k < spins; k++) acc = acc * 1664525u + 1013904223u;
  __builtin_amdgcn_s_sleep(1);
  x[i] = (acc & 0) + v * 2654435761u + i;
}
__global__ void step(const unsigned* a, unsigned* b, int n, unsigned salt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  unsigned j = (i * 7u + 131u * salt + 3u) % n; b[i] = a[j] * 2654435761u + a[i] + salt;
}
__global__ void comb(const unsigned* a, const unsigned* c, unsigned* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i] = a[i] ^ (c[(i + 1) % n] * 3u);
}
static void hstep(const std::vector<unsigned>& a, std::vector<unsigned>& b, int n, unsigned salt) {
  for (int i = 0; i < n; i++) { unsigned j = (i * 7u + 131u * salt + 3u) % n; b[i] = a[j] * 2654435761u + a[i] + salt; }
}
int main(int argc, char** argv) {
  int R = argc > 1 ? atoi(argv[1]) : 20, n = 65536, BS = 256, L = 24, L2 = 72, SP = argc > 2 ? atoi(argv[2]) : 20000;
  unsigned *x, *a, *b, *c, *d, *o;
  for (auto pp : {&x, &a, &b, &c, &d, &o}) HC(hipMalloc(pp, n * 4));
  hipStream_t A, B, S2; HC(hipStreamCreateWithFlags(&A, hipStreamNonBlocking)); HC(hipStreamCreateWithFlags(&B, hipStreamNonBlocking));
  HC(hipStreamCreateWithFlags(&S2, hipStreamNonBlocking));
  hipEvent_t eA, ef, ej; HC(hipEventCreateWithFlags(&eA, hipEventDisableTiming)); HC(hipEventCreateWithFlags(&ef, hipEventDisableTiming));
  HC(hipEventCreateWithFlags(&ej, hipEventDisableTiming));
  // graphe : branche 1 (x->a/b, L pas) sur B, branche 2 (x->c/d, L pas, autres sels) sur S2, jointure, comb -> o
  hipGraph_t g; hipGraphExec_t ge;
  HC(hipStreamBeginCapture(B, hipStreamCaptureModeGlobal));
  HC(hipEventRecord(ef, B)); HC(hipStreamWaitEvent(S2, ef, 0));
  for (int k = 0; k < L; k++) step<<<n / BS, BS, 0, B>>>(k == 0 ? x : (k & 1) ? a : b, (k & 1) ? b : a, n, k);
  for (int k = 0; k < L2; k++) step<<<n / BS, BS, 0, S2>>>(k == 0 ? x : (k & 1) ? c : d, (k & 1) ? d : c, n, 1000 + k);
  HC(hipEventRecord(ej, S2)); HC(hipStreamWaitEvent(B, ej, 0));
  comb<<<n / BS, BS, 0, B>>>((L & 1) ? a : b, (L2 & 1) ? c : d, o, n);
  HC(hipStreamEndCapture(B, &g)); HC(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
  size_t nn; HC(hipGraphGetNodes(g, nullptr, &nn));
  std::vector<unsigned> hx(n), t1(n), t2(n), r(n), got(n);
  int bad_runs = 0;
  for (int it = 0; it < R; it++) {
    unsigned v = 77 + it * 13;
    slow_fill<<<n / BS, BS, 0, A>>>(x, n, v, SP); HC(hipEventRecord(eA, A));
    HC(hipStreamWaitEvent(B, eA, 0));
    HC(hipGraphLaunch(ge, B)); HC(hipStreamSynchronize(B));
    HC(hipMemcpy(got.data(), o, n * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) hx[i] = v * 2654435761u + i;
    std::vector<unsigned> p = hx; for (int k = 0; k < L; k++) { hstep(p, t1, n, k); p.swap(t1); }
    std::vector<unsigned> q = hx; for (int k = 0; k < L2; k++) { hstep(q, t2, n, 1000 + k); q.swap(t2); }
    int bad = 0; for (int i = 0; i < n; i++) bad += got[i] != (p[i] ^ (q[(i + 1) % n] * 3u));
    if (bad) { bad_runs++; if (bad_runs < 4) printf("it %d : %d faux\n", it, bad); }
  }
  printf("test2 : %zu noeuds, %d itérations, runs faux %d/%d\n", nn, R, bad_runs, R);
  return bad_runs != 0;
}
