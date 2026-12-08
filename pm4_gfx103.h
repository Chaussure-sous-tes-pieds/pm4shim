// pm4_gfx103.h — constantes PM4 / registres pour gfx10.3 (Navi2x, RX 6750 XT = gfx1031).
// Aucune dépendance (ni HIP ni HSA). Toutes les valeurs ont été relues le 07/12/2026 dans :
//   [L1] linux master drivers/gpu/drm/amd/include/asic_reg/gc/gc_10_3_0_offset.h   (mm* , BASE_IDX 0)
//   [L2] linux master drivers/gpu/drm/amd/include/sienna_cichlid_ip_offset.h        (GC_BASE__INST0_SEG0 = 0x1260)
//   [L3] linux master drivers/gpu/drm/amd/amdgpu/nvd.h                              (opcodes PACKET3_*, GCR_CNTL, EVENT_*)
//   [L4] linux master drivers/gpu/drm/amd/include/navi10_enum.h                     (CS_PARTIAL_FLUSH = 7)
//   [L5] linux master .../gc/gc_10_3_0_sh_mask.h                                    (champs DISPATCH_INITIATOR, RSRC2, NUM_THREAD)
//   [M1] mesa main src/amd/common/ac_shader_util.h  ac_shader_encode_lds_size : gfx10.3 alloue par 1024 o, encode par 512 o
//   [R1] ROCm rocr-runtime amd_aql_queue.cpp AqlQueue::ExecutePM4 (paquet AQL vendor AMD_AQL_FORMAT_PM4_IB, dw_cnt_remain=0xA)
//   [R2] ROCm rocr-runtime amd_gpu_agent.cpp InvalidateCodeCaches (ACQUIRE_MEM gfx10 : 8 dw, COHER_SIZE=0xffffffff, SIZE_HI=0xff)
//   [T1] tinygrad master runtime/ops_amd.py : exec() / exec_barrier() / acquire_mem(gli=0, gl2=0) ; EVENT_INDEX_PARTIAL_FLUSH = 4
// Registre SH relatif = (mm + 0x1260) - PACKET3_SET_SH_REG_START(0x2c00). Ex. mmCOMPUTE_PGM_LO 0x1bac -> 0x2e0c -> 0x20c.
// NB gfx11 a les mêmes offsets COMPUTE_* mais PAS les mêmes champs RSRC/LDS : ne pas réutiliser tel quel ailleurs que gfx10.3.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <initializer_list>

namespace pm4r {
namespace gfx103 {

constexpr uint32_t GC_BASE = 0x1260;            // [L2]
constexpr uint32_t SH_REG_START = 0x2c00;       // [L3] PACKET3_SET_SH_REG_START
constexpr uint32_t sh(uint32_t mm) { return mm + GC_BASE - SH_REG_START; }

// mm* de [L1]
enum : uint32_t {
  mmCOMPUTE_DISPATCH_INITIATOR = 0x1ba0, // pas écrit par SET_SH_REG : c'est le dernier dword de DISPATCH_DIRECT
  mmCOMPUTE_START_X = 0x1ba4,            // START_X,Y,Z puis NUM_THREAD_X,Y,Z (0x1ba7..0x1ba9)
  mmCOMPUTE_NUM_THREAD_X = 0x1ba7,
  mmCOMPUTE_PGM_LO = 0x1bac, mmCOMPUTE_PGM_HI = 0x1bad,
  mmCOMPUTE_DISPATCH_SCRATCH_BASE_LO = 0x1bb0,
  mmCOMPUTE_PGM_RSRC1 = 0x1bb2, mmCOMPUTE_PGM_RSRC2 = 0x1bb3,
  mmCOMPUTE_RESOURCE_LIMITS = 0x1bb5,
  mmCOMPUTE_STATIC_THREAD_MGMT_SE0 = 0x1bb6,
  mmCOMPUTE_TMPRING_SIZE = 0x1bb8,
  mmCOMPUTE_RESTART_X = 0x1bbb,
  mmCOMPUTE_PGM_RSRC3 = 0x1bc8,
  mmCOMPUTE_USER_DATA_0 = 0x1be0,
};
enum : uint32_t {
  R_START_X = sh(mmCOMPUTE_START_X),             // 0x204
  R_NUM_THREAD_X = sh(mmCOMPUTE_NUM_THREAD_X),   // 0x207
  R_PGM_LO = sh(mmCOMPUTE_PGM_LO),               // 0x20c
  R_PGM_RSRC1 = sh(mmCOMPUTE_PGM_RSRC1),         // 0x212 (RSRC2 = 0x213)
  R_RESOURCE_LIMITS = sh(mmCOMPUTE_RESOURCE_LIMITS), // 0x215
  R_TMPRING_SIZE = sh(mmCOMPUTE_TMPRING_SIZE),   // 0x218
  R_RESTART_X = sh(mmCOMPUTE_RESTART_X),         // 0x21b
  R_PGM_RSRC3 = sh(mmCOMPUTE_PGM_RSRC3),         // 0x228
  R_USER_DATA_0 = sh(mmCOMPUTE_USER_DATA_0),     // 0x240 (16 registres USER_DATA_0..15)
};
static_assert(R_PGM_LO == 0x20c && R_PGM_RSRC1 == 0x212 && R_USER_DATA_0 == 0x240 && R_PGM_RSRC3 == 0x228, "offsets gfx10.3");

// Opcodes [L3]
enum : uint32_t {
  OP_NOP = 0x10, OP_DISPATCH_DIRECT = 0x15, OP_WRITE_DATA = 0x37, OP_WAIT_REG_MEM = 0x3c, OP_INDIRECT_BUFFER = 0x3f,
  OP_EVENT_WRITE = 0x46, OP_RELEASE_MEM = 0x49, OP_DMA_DATA = 0x50, OP_ACQUIRE_MEM = 0x58, OP_SET_SH_REG = 0x76,
};
// EVENT_WRITE [L3][L4][T1]
constexpr uint32_t EV_CS_PARTIAL_FLUSH = 7;   // navi10_enum.h
constexpr uint32_t EV_INDEX_PARTIAL_FLUSH = 4; // nvd.h commentaire / tinygrad EVENT_INDEX_PARTIAL_FLUSH
constexpr uint32_t event_dw(uint32_t type, uint32_t index) { return (type << 0) | (index << 8); }
// ACQUIRE_MEM GCR_CNTL (dw 8) [L3]
enum : uint32_t {
  GCR_GLI_INV_ALL = 1u << 0, // GLI_INV(1) = invalidate all I$
  GCR_GLM_WB = 1u << 4, GCR_GLM_INV = 1u << 5, GCR_GLK_WB = 1u << 6, GCR_GLK_INV = 1u << 7,
  GCR_GLV_INV = 1u << 8, GCR_GL1_INV = 1u << 9, GCR_GL2_INV = 1u << 14, GCR_GL2_WB = 1u << 15,
};
// = tinygrad acquire_mem(gli=0, gl2=0) avant chaque kernel : K$, L0 vecteur, GL1, métadonnées. PAS la L2 (cohérente sur le GPU).
constexpr uint32_t GCR_KERNEL_ACQUIRE = GCR_GLM_WB | GCR_GLM_INV | GCR_GLK_WB | GCR_GLK_INV | GCR_GLV_INV | GCR_GL1_INV; // 0x3f0
// COMPUTE_DISPATCH_INITIATOR [L5]
enum : uint32_t {
  DI_COMPUTE_SHADER_EN = 1u << 0, DI_PARTIAL_TG_EN = 1u << 1, DI_FORCE_START_AT_000 = 1u << 2,
  DI_USE_THREAD_DIMENSIONS = 1u << 5, DI_ORDER_MODE = 1u << 6, DI_TUNNEL_ENABLE = 1u << 13, DI_CS_W32_EN = 1u << 15,
};
// COMPUTE_PGM_RSRC2 [L5]
enum : uint32_t { RSRC2_SCRATCH_EN = 1u << 0, RSRC2_USER_SGPR_SHIFT = 1, RSRC2_USER_SGPR_MASK = 0x3e,
                  RSRC2_LDS_SIZE_SHIFT = 15, RSRC2_LDS_SIZE_MASK = 0x00ff8000u };
// LDS [M1] : gfx10.3 -> arrondi à 1024 octets, champ en unités de 512 octets. 64 Kio max par workgroup.
inline uint32_t lds_field(uint32_t bytes) { uint32_t a = (bytes + 1023u) & ~1023u; return a / 512u; }
// INDIRECT_BUFFER [L3][R1]
constexpr uint32_t IB_VALID = 1u << 23;
// DMA_DATA [L3]
enum : uint32_t {
  DMA_DST_SEL_L2 = 3u << 20, DMA_SRC_SEL_DATA = 2u << 29, DMA_SRC_SEL_L2 = 3u << 29, DMA_CP_SYNC = 1u << 31,
  DMA_CMD_RAW_WAIT = 1u << 30,
};
// WAIT_REG_MEM [L3]
enum : uint32_t { WRM_FUNC_GE = 5, WRM_MEM_SPACE_MEM = 1u << 4 };

// kernel_code_properties (LLVM AMDHSAKernelDescriptor.h)
enum : uint16_t {
  KCP_PRIV_SEG_BUF = 1 << 0, KCP_DISPATCH_PTR = 1 << 1, KCP_QUEUE_PTR = 1 << 2, KCP_KERNARG_PTR = 1 << 3,
  KCP_DISPATCH_ID = 1 << 4, KCP_FLAT_SCRATCH_INIT = 1 << 5, KCP_PRIV_SEG_SIZE = 1 << 6, KCP_WAVE32 = 1 << 10,
  KCP_DYNAMIC_STACK = 1 << 11,
};

constexpr uint32_t PKT3(uint32_t op, uint32_t count_minus_1) {   // = PACKET3(op, n) de nvd.h (bit SHADER_TYPE à 0 comme ROCr/tinygrad)
  return (3u << 30) | ((count_minus_1 & 0x3fff) << 16) | ((op & 0xff) << 8);
}

}  // namespace gfx103

// Flux PM4 en construction.
struct Pm4 {
  std::vector<uint32_t> w;
  void raw(std::initializer_list<uint32_t> l) { w.insert(w.end(), l); }
  void set_sh(uint32_t reg, std::initializer_list<uint32_t> v) { set_sh(reg, v.begin(), v.size()); }
  void set_sh(uint32_t reg, const uint32_t* v, size_t n) {
    w.push_back(gfx103::PKT3(gfx103::OP_SET_SH_REG, (uint32_t)n)); w.push_back(reg); w.insert(w.end(), v, v + n);
  }
  void cs_partial_flush() {
    using namespace gfx103;
    raw({ PKT3(OP_EVENT_WRITE, 0), event_dw(EV_CS_PARTIAL_FLUSH, EV_INDEX_PARTIAL_FLUSH) });
  }
  // ACQUIRE_MEM gfx10 : 8 dwords [R2] (COHER_CNTL=0, taille totale, base 0, poll 0, GCR_CNTL)
  void acquire_mem(uint32_t gcr) {
    using namespace gfx103;
    raw({ PKT3(OP_ACQUIRE_MEM, 6), 0, 0xffffffffu, 0xffu, 0, 0, 0, gcr });
  }
  void dispatch_direct(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t initiator) {
    raw({ gfx103::PKT3(gfx103::OP_DISPATCH_DIRECT, 3), gx, gy, gz, initiator });
  }
  // WAIT_REG_MEM mémoire : attend *(u32*)addr >= ref. (pour se synchroniser sur un flux HIP via hipStreamWriteValue32)
  void wait_mem_ge(uint64_t addr, uint32_t ref) {
    using namespace gfx103;
    raw({ PKT3(OP_WAIT_REG_MEM, 5), WRM_FUNC_GE | WRM_MEM_SPACE_MEM, (uint32_t)addr & ~3u, (uint32_t)(addr >> 32), ref, 0xffffffffu, 4 });
  }
  // DMA_DATA CP (copie / remplissage via L2). byte_count < 2^26 ; on découpe à 1 Mio.
  void dma_copy(uint64_t dst, uint64_t src, uint64_t bytes, bool last_sync);
  void dma_fill32(uint64_t dst, uint32_t value, uint64_t bytes, bool last_sync);
};

inline void Pm4::dma_copy(uint64_t dst, uint64_t src, uint64_t bytes, bool last_sync) {
  using namespace gfx103;
  const uint64_t CH = 1u << 20;
  for (uint64_t o = 0; o < bytes; o += CH) {
    uint32_t n = (uint32_t)((bytes - o) < CH ? (bytes - o) : CH);
    bool last = o + n >= bytes;
    uint32_t ctl = DMA_SRC_SEL_L2 | DMA_DST_SEL_L2 | ((last && last_sync) ? DMA_CP_SYNC : 0);
    raw({ PKT3(OP_DMA_DATA, 5), ctl, (uint32_t)(src + o), (uint32_t)((src + o) >> 32), (uint32_t)(dst + o), (uint32_t)((dst + o) >> 32),
          n | (o == 0 ? DMA_CMD_RAW_WAIT : 0) });
  }
}
inline void Pm4::dma_fill32(uint64_t dst, uint32_t value, uint64_t bytes, bool last_sync) {
  using namespace gfx103;
  const uint64_t CH = 1u << 20;
  for (uint64_t o = 0; o < bytes; o += CH) {
    uint32_t n = (uint32_t)((bytes - o) < CH ? (bytes - o) : CH);
    bool last = o + n >= bytes;
    uint32_t ctl = DMA_SRC_SEL_DATA | DMA_DST_SEL_L2 | ((last && last_sync) ? DMA_CP_SYNC : 0);
    raw({ PKT3(OP_DMA_DATA, 5), ctl, value, 0, (uint32_t)(dst + o), (uint32_t)((dst + o) >> 32), n });
  }
}

}  // namespace pm4r
