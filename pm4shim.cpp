// pm4shim.cpp — bibliothèque outil HSA (HSA_TOOLS_LIB) : transcode à la volée les lots de paquets AQL
// « kernel dispatch » envoyés par HIP (graphes, lots) en UN tampon PM4 (IB) exécuté via un paquet AQL
// vendor AMD_AQL_FORMAT_PM4_IB. But : supprimer le coût firmware AQL (~2,5 µs/noyau sur RDNA2) → ~1,1 µs.
// Transparent pour l'appli (Strata, llama.cpp…) : même file matérielle, même ordre, mêmes kernargs.
// gfx10.3 seulement (registres de pm4_gfx103.h). Tout paquet non géré passe tel quel (repli natif).
//
// Env : PM4SHIM=0 désactive ; PM4SHIM_MIN=k (lots < k dispatches = natifs, défaut 2) ;
//       PM4SHIM_STATS=1 stats à la sortie ; PM4SHIM_ACQ=0 n'invalide pas les caches entre noyaux (DANGEREUX, test).
//       Autres réglages : voir plus bas (ABS, PROF, NOWAIT, NOBAR, TRACE, POLL).
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_api_trace.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <algorithm>
#include <cstddef>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <string>
#include "pm4_gfx103.h"

using namespace pm4r;
using namespace pm4r::gfx103;

static CoreApiTable C;
static AmdExtTable A;
static decltype(hsa_queue_create)* real_qc = nullptr;
static hsa_ven_amd_loader_1_01_pfn_t L;
static bool L_ok = false;
// Réglages (env) :
//   PM4SHIM_ABS=2 (défaut) absorbe dans l'IB les barrier-AND SANS dépendance (le signal de fin passe sur le paquet vendor) ;
//              1 absorbe aussi les attentes de signal (WAIT_REG_MEM) : exact sur test2 mais plus lent sur Strata -> rejeté.
//   PM4SHIM_PROF=1 horodatage GPU début/fin de chaque IB (trous entre IB) ; =2 en plus après chaque noyau (profil par noyau).
//   Tests seulement (résultats FAUX) : PM4SHIM_NOWAIT=1 (ignore les dépendances), PM4SHIM_NOBAR=1 (aucune barrière).
//   PM4SHIM_TRACE=n imprime la forme des n premiers lots ; PM4SHIM_POLL intervalle de sondage WAIT_REG_MEM.
static int PROF = 0;
static int NOWAIT = 0, TRACE = 0, POLL = 4, ABS = 2, NOBAR = 0;
static int MINK = 2, STATS = 0, ENABLED = 1, ACQ = 1, VRAM = 0;
static hsa_amd_memory_pool_t vram_pool{0};

struct KD {  // amd_kernel_code descriptor (64 o)
  uint32_t group, priv, kernarg_size, r0;
  int64_t entry_off;
  uint8_t r1[20];
  uint32_t rsrc3, rsrc1, rsrc2;
  uint16_t props, preload;
  uint8_t r2[4];
};
static_assert(sizeof(KD) == 64, "KD");
struct KInfo { bool ok; uint32_t rsrc1, rsrc2, rsrc3; uint16_t props; uint64_t code; int why; };
enum { W_OK, W_HOSTADDR, W_PTRS, W_SCRATCH, W_SGPR, W_GRID, W_PRIVPKT, W_TYPE, W_N };
static const char* WHY[W_N] = {"ok", "hostaddr", "dispatch/queue/id ptr", "scratch", "user_sgpr", "grid%wg", "priv pkt", "type≠dispatch"};

static std::mutex mu;
static std::unordered_map<uint64_t, KInfo> kcache;
struct Slot { uint32_t* mem; size_t cap; volatile uint32_t* flag; };  // flag=1 en vol, 0 écrit par le GPU (WRITE_DATA fin d'IB)
static uint32_t* flags_base = nullptr;
struct PRec { uint64_t t0, t1; };
// PROF=2 : horodatage après CHAQUE noyau (CS_PARTIAL_FLUSH + COPY_DATA) -> temps par noyau, agrégé par kernel_object
static uint64_t* kts = nullptr; static uint64_t* kobj = nullptr; static size_t k_i = 0; static const size_t KN = 1u << 22;
static PRec* prof = nullptr; static const size_t PROF_N = 1u << 20; static size_t prof_i = 0;
static std::vector<uint16_t> prof_nk; static double prof_hz = 1e8;
static std::vector<Slot> slots;
static size_t slot_next = 0;
static hsa_agent_t gpu_agent{0}, cpu_agent{0};
static hsa_amd_memory_pool_t ib_pool{0};
static const size_t SLOT_DW = 1u << 15, NSLOT = 32, NSLOT_MAX = 2048;  // 128 Kio par IB  // 1 Mio par IB

static std::atomic<uint64_t> st_bar0{0}, st_acq0{0}, st_acq2{0}, st_rel2{0};
static std::atomic<uint64_t> st_calls{0}, st_seg{0}, st_k_pm4{0}, st_k_nat{0}, st_wait{0}, st_why[W_N];

static hsa_status_t find_cpu(hsa_agent_t a, void*) {
  hsa_device_type_t t; C.hsa_agent_get_info_fn(a, HSA_AGENT_INFO_DEVICE, &t);
  if (t == HSA_DEVICE_TYPE_CPU && !cpu_agent.handle) cpu_agent = a;
  return HSA_STATUS_SUCCESS;
}
static hsa_status_t find_pool(hsa_amd_memory_pool_t p, void*) {
  hsa_amd_segment_t seg; A.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  uint32_t f; A.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f);
  if ((f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !ib_pool.handle) ib_pool = p;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_vram(hsa_amd_memory_pool_t p, void*) {
  hsa_amd_segment_t seg; A.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  uint32_t f; A.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f);
  if ((f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !vram_pool.handle) vram_pool = p;
  return HSA_STATUS_SUCCESS;
}
static void* alloc_ib() {
  void* p = nullptr;
  if (VRAM && vram_pool.handle) {
    if (A.hsa_amd_memory_pool_allocate_fn(vram_pool, SLOT_DW * 4, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, &p) == HSA_STATUS_SUCCESS) {
      if (A.hsa_amd_agents_allow_access_fn(1, &cpu_agent, nullptr, p) == HSA_STATUS_SUCCESS) return p;
      A.hsa_amd_memory_pool_free_fn(p); p = nullptr;
    }
    VRAM = 0; fprintf(stderr, "[pm4shim] VRAM indisponible : IB en mémoire système\n");
  }
  if (A.hsa_amd_memory_pool_allocate_fn(ib_pool, SLOT_DW * 4, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, &p) != HSA_STATUS_SUCCESS) return nullptr;
  A.hsa_amd_agents_allow_access_fn(1, &gpu_agent, nullptr, p);
  return p;
}
static bool init_slots() {  // sous mu
  if (!slots.empty()) return true;
  C.hsa_iterate_agents_fn(find_cpu, nullptr);
  if (!cpu_agent.handle) return false;
  A.hsa_amd_agent_iterate_memory_pools_fn(cpu_agent, find_pool, nullptr);
  if (!ib_pool.handle) return false;
  if (VRAM) A.hsa_amd_agent_iterate_memory_pools_fn(gpu_agent, find_vram, nullptr);
  slots.reserve(NSLOT_MAX);
  { void* f = nullptr;
    if (A.hsa_amd_memory_pool_allocate_fn(ib_pool, NSLOT_MAX * 64, 0, &f) != HSA_STATUS_SUCCESS) return false;
    A.hsa_amd_agents_allow_access_fn(1, &gpu_agent, nullptr, f);
    memset(f, 0, NSLOT_MAX * 64); flags_base = (uint32_t*)f; }
  if (PROF) { void* f = nullptr;
    if (A.hsa_amd_memory_pool_allocate_fn(ib_pool, PROF_N * sizeof(PRec), 0, &f) == HSA_STATUS_SUCCESS) {
      A.hsa_amd_agents_allow_access_fn(1, &gpu_agent, nullptr, f); memset(f, 0, PROF_N * sizeof(PRec)); prof = (PRec*)f;
      prof_nk.assign(PROF_N, 0);
      if (PROF >= 2) { void* g = nullptr;
        if (A.hsa_amd_memory_pool_allocate_fn(ib_pool, KN * 8, 0, &g) == HSA_STATUS_SUCCESS) {
          A.hsa_amd_agents_allow_access_fn(1, &gpu_agent, nullptr, g); memset(g, 0, KN * 8); kts = (uint64_t*)g; kobj = new uint64_t[KN](); } }
      uint64_t hz = 0; if (C.hsa_agent_get_info_fn(gpu_agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_TIMESTAMP_FREQUENCY, &hz) == HSA_STATUS_SUCCESS && hz) prof_hz = (double)hz;
    } else PROF = 0; }
  for (size_t i = 0; i < NSLOT; i++) {
    void* p = alloc_ib();
    if (!p) return false;
    slots.push_back({(uint32_t*)p, SLOT_DW, flags_base + 16 * slots.size()});
  }
  if (!L_ok) {
    L_ok = C.hsa_system_get_major_extension_table_fn(HSA_EXTENSION_AMD_LOADER, 1, sizeof(L), &L) == HSA_STATUS_SUCCESS;
  }
  return L_ok;
}

static const KInfo& kinfo(uint64_t kobj) {  // sous mu
  auto it = kcache.find(kobj);
  if (it != kcache.end()) return it->second;
  KInfo k{}; k.ok = false;
  const void* host = nullptr;
  if (L.hsa_ven_amd_loader_query_host_address((const void*)kobj, &host) != HSA_STATUS_SUCCESS || !host) { k.why = W_HOSTADDR; return kcache[kobj] = k; }
  KD kd; memcpy(&kd, host, sizeof kd);
  k.rsrc1 = kd.rsrc1; k.rsrc2 = kd.rsrc2; k.rsrc3 = kd.rsrc3; k.props = kd.props; k.code = kobj + kd.entry_off;
  if (kd.props & (KCP_DISPATCH_PTR | KCP_QUEUE_PTR | KCP_DISPATCH_ID | KCP_FLAT_SCRATCH_INIT | KCP_PRIV_SEG_SIZE | KCP_DYNAMIC_STACK)) { k.why = W_PTRS; return kcache[kobj] = k; }
  if (kd.priv || (kd.rsrc2 & RSRC2_SCRATCH_EN)) { k.why = W_SCRATCH; return kcache[kobj] = k; }
  uint32_t n = ((kd.props & KCP_PRIV_SEG_BUF) ? 4 : 0) + ((kd.props & KCP_KERNARG_PTR) ? 2 : 0);
  if (n != ((kd.rsrc2 & RSRC2_USER_SGPR_MASK) >> RSRC2_USER_SGPR_SHIFT) || kd.preload) { k.why = W_SGPR; return kcache[kobj] = k; }
  k.ok = true; k.why = W_OK;
  return kcache[kobj] = k;
}

static inline uint16_t hdr_of(const void* p) { return *(const uint16_t*)p; }
static inline int ptype(uint16_t h) { return h & 0xff; }
static inline int pbar(uint16_t h) { return (h >> HSA_PACKET_HEADER_BARRIER) & 1; }
static inline int pacq(uint16_t h) { return (h >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) & 3; }
static inline int prel(uint16_t h) { return (h >> HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) & 3; }

static int eligible(const hsa_kernel_dispatch_packet_t* d) {  // sous mu
  if (ptype(d->header) != HSA_PACKET_TYPE_KERNEL_DISPATCH) return W_TYPE;
  if (d->private_segment_size) return W_PRIVPKT;
  if (!d->workgroup_size_x || !d->workgroup_size_y || !d->workgroup_size_z) return W_GRID;
  if (d->grid_size_x % d->workgroup_size_x || d->grid_size_y % d->workgroup_size_y || d->grid_size_z % d->workgroup_size_z) return W_GRID;
  const KInfo& k = kinfo(d->kernel_object);
  return k.ok ? W_OK : k.why;
}

struct Pkt { uint8_t b[64]; };
// entrée de segment : paquet AQL (dispatch éligible OU barrier-AND), rendu en PM4 dans l'IB.
// barrier-AND -> [CS_PARTIAL_FLUSH] + WAIT_REG_MEM(valeur signal == 0) par dépendance + ACQUIRE_MEM.
// Le signal de fin (dispatch ou barrière) termine le segment et est porté par le paquet vendor lui-même.
struct Ent { const uint8_t* p; };
static std::atomic<uint64_t> st_absorb{0}, st_type[8], st_bdep{0}, st_bsig{0}, st_bfirst{0}, st_vfmt[4];
static void push_raw(std::vector<Pkt>& out, const void* p) { Pkt x; memcpy(x.b, p, 64); out.push_back(x); }
static inline uint64_t sig_of(const uint8_t* p) { uint64_t h; memcpy(&h, p + 56, 8); return h; }

static void wait_eq0(Pm4& ib, uint64_t addr) {  // WAIT_REG_MEM mémoire, fonction « égal » (3)
  ib.raw({ PKT3(OP_WAIT_REG_MEM, 5), 3u | WRM_MEM_SPACE_MEM, (uint32_t)addr & ~3u, (uint32_t)(addr >> 32), 0, 0xffffffffu, (uint32_t)POLL });
}

static void emit_segment(std::vector<Ent>& seg, std::vector<Pkt>& out) {
  if (seg.empty()) return;
  size_t nd = 0;
  for (auto& e : seg) nd += ptype(hdr_of(e.p)) == HSA_PACKET_TYPE_KERNEL_DISPATCH;
  if ((int)nd < MINK) { for (auto& e : seg) push_raw(out, e.p); st_k_nat += nd; seg.clear(); return; }
  // JAMAIS d'attente ici (le GPU peut attendre ce fil via un doorbell → interblocage) : slot libre ou repli natif.
  Slot* sp = nullptr;
  for (size_t t = 0; t < slots.size(); t++) {
    Slot& c = slots[(slot_next + t) % slots.size()];
    if (__atomic_load_n(c.flag, __ATOMIC_ACQUIRE) == 0) { sp = &c; slot_next = (slot_next + t + 1) % slots.size(); break; }
  }
  if (!sp && slots.size() < NSLOT_MAX) {
    void* p = alloc_ib();
    if (p) { slots.push_back({(uint32_t*)p, SLOT_DW, flags_base + 16 * slots.size()}); sp = &slots.back(); }
  }
  if (!sp) { st_wait++; for (auto& e : seg) push_raw(out, e.p); st_k_nat += nd; seg.clear(); return; }
  Slot& s = *sp;
  Pm4 ib; ib.w.reserve(seg.size() * 40 + 48);
  PRec* pr = nullptr;
  auto ts = [&](uint64_t va) { ib.raw({ PKT3(0x40 /*COPY_DATA*/, 4), 9u /*SRC=timestamp*/ | (5u << 8) /*DST=mem*/ | (1u << 16) /*64 bits*/ | (1u << 20),
                                        0, 0, (uint32_t)va, (uint32_t)(va >> 32) }); };
  if (prof) { pr = &prof[prof_i % PROF_N]; prof_nk[prof_i % PROF_N] = (uint16_t)std::min<size_t>(nd, 65535); prof_i++; pr->t0 = pr->t1 = 0; ts((uint64_t)&pr->t0); }
  ib.set_sh(R_RESTART_X, {0, 0, 0});
  uint64_t last_code = ~0ull; uint32_t last_r1 = 0, last_r2 = ~0u, last_r3 = ~0u;
  int maxrel = 0;
  const uint32_t gcr_agent = GCR_KERNEL_ACQUIRE, gcr_sys = GCR_KERNEL_ACQUIRE | GCR_GL2_INV | GCR_GL2_WB;
  for (size_t i = 0; i < seg.size(); i++) {
    const uint8_t* p = seg[i].p;
    uint16_t h = hdr_of(p);
    int acq = pacq(h);
    maxrel = std::max(maxrel, prel(h));
    if (ptype(h) == HSA_PACKET_TYPE_BARRIER_AND) {
      const auto* bp = (const hsa_barrier_and_packet_t*)p;
      bool deps = false;
      if (i && pbar(h)) ib.cs_partial_flush();
      for (int k = 0; k < 5; k++) if (bp->dep_signal[k].handle) {
        deps = true; uint64_t v = bp->dep_signal[k].handle + 8;  // amd_signal_t.value (int64)
        if (!NOWAIT) { wait_eq0(ib, v); wait_eq0(ib, v + 4); }
      }
      if (ACQ && (deps || i) && (acq || deps)) ib.acquire_mem(std::max(acq, deps ? 1 : 0) >= 2 ? gcr_sys : gcr_agent);
      st_absorb++;
      continue;
    }
    const auto* d = (const hsa_kernel_dispatch_packet_t*)p;
    const KInfo& k = kcache[d->kernel_object];
    if (!pbar(h)) st_bar0++;
    if (!acq) st_acq0++; else if (acq == 2) st_acq2++;
    if (prel(h) == 2) st_rel2++;
    if (i) {
      if (pbar(h) && !NOBAR) ib.cs_partial_flush();
      if (ACQ && acq && !NOBAR) ib.acquire_mem(acq >= 2 ? gcr_sys : gcr_agent);
    }
    if (k.code != last_code) { ib.set_sh(R_PGM_LO, {(uint32_t)(k.code >> 8), (uint32_t)(k.code >> 40)}); last_code = k.code; }
    uint32_t r2 = (k.rsrc2 & ~RSRC2_LDS_SIZE_MASK) | (lds_field(d->group_segment_size) << RSRC2_LDS_SIZE_SHIFT);
    if (k.rsrc1 != last_r1 || r2 != last_r2) { ib.set_sh(R_PGM_RSRC1, {k.rsrc1, r2}); last_r1 = k.rsrc1; last_r2 = r2; }
    if (k.rsrc3 != last_r3) { ib.set_sh(R_PGM_RSRC3, {k.rsrc3}); last_r3 = k.rsrc3; }
    ib.set_sh(R_START_X, {0, 0, 0, d->workgroup_size_x, d->workgroup_size_y, d->workgroup_size_z});
    uint64_t ka = (uint64_t)d->kernarg_address;
    uint32_t ud[6]; uint32_t n = 0;
    if (k.props & KCP_PRIV_SEG_BUF) { ud[n++] = 0; ud[n++] = 0; ud[n++] = 0; ud[n++] = 0; }
    if (k.props & KCP_KERNARG_PTR) { ud[n++] = (uint32_t)ka; ud[n++] = (uint32_t)(ka >> 32); }
    if (n) ib.set_sh(R_USER_DATA_0, ud, n);
    uint32_t init = DI_COMPUTE_SHADER_EN | DI_FORCE_START_AT_000 | ((k.props & KCP_WAVE32) ? DI_CS_W32_EN : 0);
    ib.dispatch_direct(d->grid_size_x / d->workgroup_size_x, d->grid_size_y / d->workgroup_size_y,
                       d->grid_size_z / d->workgroup_size_z, init);
    if (kts) { size_t j = k_i++ % KN; kts[j] = 0; kobj[j] = d->kernel_object | ((uint64_t)(i == 0 || (i == 1 && ptype(hdr_of(seg[0].p)) != HSA_PACKET_TYPE_KERNEL_DISPATCH)) << 63);
      ib.cs_partial_flush(); ts((uint64_t)&kts[j]); }
  }
  ib.cs_partial_flush();
  if (maxrel >= 2) ib.acquire_mem(gcr_sys);  // release système : réécriture GL2 avant le signal
  if (pr) ts((uint64_t)&pr->t1);
  uint64_t fa = (uint64_t)s.flag;              // slot libéré : le CP a tout lu
  ib.raw({ PKT3(OP_WRITE_DATA, 3), (5u << 8) | (1u << 20), (uint32_t)fa, (uint32_t)(fa >> 32), 0 });
  if (ib.w.size() > s.cap) {  // trop gros : coupe en deux (le signal reste sur la 2e moitié)
    std::vector<Ent> a(seg.begin(), seg.begin() + seg.size() / 2), b(seg.begin() + seg.size() / 2, seg.end());
    seg.clear(); emit_segment(a, out); emit_segment(b, out); return;
  }
  memcpy(s.mem, ib.w.data(), ib.w.size() * 4);
  if (VRAM) { __builtin_ia32_sfence(); (void)*(volatile uint32_t*)(s.mem + ib.w.size() - 1); }
  __atomic_store_n(s.flag, 1u, __ATOMIC_RELEASE);
  uint16_t h0 = hdr_of(seg.front().p);
  Pkt v; memset(v.b, 0, 64);
  uint32_t* dw = (uint32_t*)v.b;
  uint16_t vh = (HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
                (pacq(h0) << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) | (maxrel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  dw[0] = vh | (1u << 16);  // AMD_AQL_FORMAT_PM4_IB
  uint64_t a = (uint64_t)s.mem;
  dw[1] = PKT3(OP_INDIRECT_BUFFER, 2); dw[2] = (uint32_t)a & ~3u; dw[3] = (uint32_t)(a >> 32) & 0xffff;
  dw[4] = (uint32_t)ib.w.size() | IB_VALID; dw[5] = 10;
  uint64_t cs = sig_of(seg.back().p);       // signal de fin de l'appli (0 si aucun)
  memcpy(v.b + 56, &cs, 8);
  out.push_back(v);
  st_seg++; st_k_pm4 += nd; seg.clear();
}

static void print_stats() {
  if (!STATS) return;
  fprintf(stderr, "[pm4shim] appels=%llu segments=%llu noyaux_pm4=%llu noyaux_natifs=%llu repli_slot_plein=%llu\n",
          (unsigned long long)st_calls, (unsigned long long)st_seg, (unsigned long long)st_k_pm4,
          (unsigned long long)st_k_nat, (unsigned long long)st_wait);
  fprintf(stderr, "[pm4shim]   barrières absorbées=%llu ; en-têtes pm4 : barrier0=%llu acq0=%llu acq_sys=%llu rel_sys=%llu\n", (unsigned long long)st_absorb, (unsigned long long)st_bar0,
          (unsigned long long)st_acq0, (unsigned long long)st_acq2, (unsigned long long)st_rel2);
  fprintf(stderr, "[pm4shim]   types: vendor=%llu(fmt0=%llu fmt1=%llu fmt2=%llu) dispatch=%llu barrierAND=%llu(dep=%llu sig=%llu segvide=%llu) barrierOR=%llu autres=%llu\n",
    (unsigned long long)st_type[0], (unsigned long long)st_vfmt[0], (unsigned long long)st_vfmt[1], (unsigned long long)st_vfmt[2],
    (unsigned long long)st_type[2], (unsigned long long)st_type[3], (unsigned long long)st_bdep, (unsigned long long)st_bsig,
    (unsigned long long)st_bfirst, (unsigned long long)st_type[5], (unsigned long long)(st_type[1] + st_type[4] + st_type[6] + st_type[7]));
  if (prof && prof_i > 2) {
    size_t n = std::min(prof_i, PROF_N), first = prof_i - n;
    double busy = 0, gap = 0, span = 0; uint64_t nk = 0, ns = 0; double h[6] = {0}; uint64_t hc[6] = {0};
    const double lim[5] = {5, 20, 100, 1000, 10000};
    uint64_t prev1 = 0;
    for (size_t j = first; j < prof_i; j++) {
      PRec r = prof[j % PROF_N];
      if (!r.t0 || !r.t1 || r.t1 < r.t0) { prev1 = 0; continue; }
      busy += (r.t1 - r.t0) / prof_hz * 1e6; nk += prof_nk[j % PROF_N]; ns++;
      if (prev1 && r.t0 >= prev1) { double g = (r.t0 - prev1) / prof_hz * 1e6; int b = 0; while (b < 5 && g >= lim[b]) b++;
        if (b < 5 || g < 1e5) { gap += g; h[b] += g; hc[b]++; } }  // >100 ms = inactivité (pas un trou de décodage)
      prev1 = r.t1;
    }
    span = busy + gap;
    fprintf(stderr, "[pm4shim] PROF %llu IB (%.1f noyaux/IB) : occupé %.1f ms, trous %.1f ms (%.1f %% du temps), horloge %.0f Hz\n",
            (unsigned long long)ns, ns ? (double)nk / ns : 0., busy / 1e3, gap / 1e3, span > 0 ? 100 * gap / span : 0., prof_hz);
    fprintf(stderr, "[pm4shim]   trous <5us %llu=%.1fms | 5-20 %llu=%.1fms | 20-100 %llu=%.1fms | 0.1-1ms %llu=%.1fms | 1-10ms %llu=%.1fms | 10-100ms %llu=%.1fms\n",
      (unsigned long long)hc[0], h[0]/1e3, (unsigned long long)hc[1], h[1]/1e3, (unsigned long long)hc[2], h[2]/1e3,
      (unsigned long long)hc[3], h[3]/1e3, (unsigned long long)hc[4], h[4]/1e3, (unsigned long long)hc[5], h[5]/1e3);
  }
  if (kts && k_i > 2) {
    struct Agg { double us = 0; uint64_t n = 0; double mx = 0; };
    std::unordered_map<uint64_t, Agg> ag; double tot = 0;
    size_t n = std::min(k_i, KN), first = k_i - n;
    for (size_t j = first + 1; j < k_i; j++) {
      uint64_t o = kobj[j % KN]; if (o >> 63) continue;   // 1er noyau d'un IB : pas de référence fiable
      uint64_t a = kts[(j - 1) % KN], b = kts[j % KN]; if (!a || !b || b < a) continue;
      double us = (b - a) / prof_hz * 1e6; if (us > 1e5) continue;
      Agg& g = ag[o]; g.us += us; g.n++; g.mx = std::max(g.mx, us); tot += us;
    }
    std::unordered_map<uint64_t, std::string> nm;
    if (L_ok && L.hsa_ven_amd_loader_query_executable) for (auto& kv : ag) {
      hsa_executable_t ex{0};
      if (L.hsa_ven_amd_loader_query_executable((const void*)kv.first, &ex) != HSA_STATUS_SUCCESS || !ex.handle) continue;
      C.hsa_executable_iterate_symbols_fn(ex, [](hsa_executable_t, hsa_executable_symbol_t sy, void* d2) -> hsa_status_t {
        hsa_symbol_kind_t k; C.hsa_executable_symbol_get_info_fn(sy, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &k);
        if (k != HSA_SYMBOL_KIND_KERNEL) return HSA_STATUS_SUCCESS;
        uint64_t ko = 0; C.hsa_executable_symbol_get_info_fn(sy, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ko);
        uint32_t len = 0; C.hsa_executable_symbol_get_info_fn(sy, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len);
        std::string s(len, 0); C.hsa_executable_symbol_get_info_fn(sy, HSA_EXECUTABLE_SYMBOL_INFO_NAME, &s[0]);
        (*(std::unordered_map<uint64_t, std::string>*)d2)[ko] = s; return HSA_STATUS_SUCCESS; }, &nm);
    }
    std::vector<std::pair<double, uint64_t>> v; for (auto& kv : ag) v.push_back({kv.second.us, kv.first});
    std::sort(v.rbegin(), v.rend());
    fprintf(stderr, "[pm4shim] PROF2 noyaux mesurés %.1f ms au total (hors 1er de chaque IB)\n", tot / 1e3);
    for (size_t i = 0; i < v.size() && i < 30; i++) { const Agg& g = ag[v[i].second]; auto it = nm.find(v[i].second);
      fprintf(stderr, "[pm4shim]   %5.1f%% %9.1f ms n=%8llu moy %7.2f us max %8.1f us  %s\n", 100 * g.us / tot, g.us / 1e3,
              (unsigned long long)g.n, g.us / g.n, g.mx, it != nm.end() ? it->second.substr(0, 110).c_str() : "?"); }
  }
  for (int i = 0; i < W_N; i++) if (st_why[i]) fprintf(stderr, "[pm4shim]   %s: %llu\n", WHY[i], (unsigned long long)st_why[i]);
}

static void handler(const void* pkts, uint64_t n, uint64_t, void*, hsa_amd_queue_intercept_packet_writer writer) {
  if ((++st_calls % 50000) == 0) print_stats();
  const Pkt* P = (const Pkt*)pkts;
  if (TRACE > 0) { TRACE--; char b[200]; size_t m = 0;
    for (uint64_t i = 0; i < n && m < 190; i++) { const uint8_t* p = P[i].b; int t = ptype(hdr_of(p));
      bool dep = false; if (t == 3) for (int k = 0; k < 5; k++) dep |= ((const hsa_barrier_and_packet_t*)p)->dep_signal[k].handle != 0;
      b[m++] = t == 2 ? (sig_of(p) ? 'D' : 'd') : t == 3 ? (dep ? (sig_of(p) ? 'W' : 'w') : (sig_of(p) ? 'S' : 'b')) : '0' + t; }
    b[m] = 0; fprintf(stderr, "[pm4shim] lot n=%llu %s\n", (unsigned long long)n, b); }
  // chemin rapide : peu de dispatches → natif
  uint64_t nd = 0;
  for (uint64_t i = 0; i < n; i++) nd += ptype(hdr_of(&P[i])) == HSA_PACKET_TYPE_KERNEL_DISPATCH;
  if (!ENABLED || nd < (uint64_t)MINK) { st_k_nat += nd; writer(pkts, n); return; }
  std::lock_guard<std::mutex> g(mu);
  if (!init_slots()) { ENABLED = 0; fprintf(stderr, "[pm4shim] init impossible : désactivé\n"); writer(pkts, n); return; }
  std::vector<Pkt> out; out.reserve(n + 8);
  std::vector<Ent> seg; seg.reserve(n);
  for (uint64_t i = 0; i < n; i++) {
    const uint8_t* p = P[i].b;
    int t = ptype(hdr_of(p));
    if (t < 8) st_type[t]++;
    if (t == HSA_PACKET_TYPE_VENDOR_SPECIFIC) st_vfmt[p[2] & 3]++;
    int w;
    if (t == HSA_PACKET_TYPE_BARRIER_AND) {
      const auto* q = (const hsa_barrier_and_packet_t*)p;
      if (q->completion_signal.handle) st_bsig++;
      for (int k = 0; k < 5; k++) if (q->dep_signal[k].handle) { st_bdep++; break; }
      if (seg.empty()) st_bfirst++;
      bool dep = false; for (int k = 0; k < 5; k++) dep |= q->dep_signal[k].handle != 0;
      w = (ABS == 2 && dep) ? W_TYPE : W_OK;
    } else w = eligible((const hsa_kernel_dispatch_packet_t*)p), st_why[w]++;
    if (w == W_OK) {
      seg.push_back({p});
      if (sig_of(p)) emit_segment(seg, out);
    } else {
      emit_segment(seg, out);
      push_raw(out, p);
      if (t == HSA_PACKET_TYPE_KERNEL_DISPATCH) st_k_nat++;
    }
  }
  emit_segment(seg, out);
  writer(out.data(), out.size());
}

static hsa_status_t my_queue_create(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                                    void (*cb)(hsa_status_t, hsa_queue_t*, void*), void* data,
                                    uint32_t priv, uint32_t group, hsa_queue_t** q) {
  hsa_device_type_t t; C.hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_DEVICE, &t);
  if (!ENABLED || t != HSA_DEVICE_TYPE_GPU) return real_qc(agent, size, type, cb, data, priv, group, q);
  char name[64] = {0}; C.hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_NAME, name);
  if (strncmp(name, "gfx103", 6) != 0) return real_qc(agent, size, type, cb, data, priv, group, q);
  hsa_status_t s = A.hsa_amd_queue_intercept_create_fn(agent, size, type, cb, data, priv, group, q);
  if (s != HSA_STATUS_SUCCESS) return real_qc(agent, size, type, cb, data, priv, group, q);
  { std::lock_guard<std::mutex> g(mu); gpu_agent = agent; }
  A.hsa_amd_queue_intercept_register_fn(*q, handler, nullptr);
  return s;
}

extern "C" bool OnLoad(HsaApiTable* t, uint64_t, uint64_t, const char* const*) {
  const char* e = getenv("PM4SHIM"); if (e && atoi(e) == 0) ENABLED = 0;
  if ((e = getenv("PM4SHIM_MIN"))) MINK = atoi(e) < 1 ? 1 : atoi(e);
  if ((e = getenv("PM4SHIM_STATS"))) STATS = atoi(e);
  if ((e = getenv("PM4SHIM_ACQ"))) ACQ = atoi(e);
  if ((e = getenv("PM4SHIM_VRAM"))) VRAM = atoi(e);
  if ((e = getenv("PM4SHIM_NOWAIT"))) NOWAIT = atoi(e);
  if ((e = getenv("PM4SHIM_TRACE"))) TRACE = atoi(e);
  if ((e = getenv("PM4SHIM_POLL"))) POLL = atoi(e);
  if ((e = getenv("PM4SHIM_ABS"))) ABS = atoi(e);
  if ((e = getenv("PM4SHIM_NOBAR"))) NOBAR = atoi(e);
  if ((e = getenv("PM4SHIM_PROF"))) PROF = atoi(e);
  // copie bornée par la taille réelle des tables du runtime (version.minor_id = taille)
  memcpy(&C, t->core_, std::min<size_t>(sizeof C, t->core_->version.minor_id));
  memcpy(&A, t->amd_ext_, std::min<size_t>(sizeof A, t->amd_ext_->version.minor_id));
  if (t->amd_ext_->version.minor_id < offsetof(AmdExtTable, hsa_amd_queue_intercept_register_fn) + sizeof(void*)) {
    fprintf(stderr, "[pm4shim] table AMD trop ancienne : inactif\n"); return true; }
  real_qc = t->core_->hsa_queue_create_fn;
  t->core_->hsa_queue_create_fn = my_queue_create;
  atexit(print_stats);
  if (STATS) fprintf(stderr, "[pm4shim] chargé (actif=%d min=%d acq=%d)\n", ENABLED, MINK, ACQ);
  return true;
}
extern "C" void OnUnload() {}
