## Goal

Land review items 13-14 (idea-ports, not merges):

- Item 13: spiritbuun/buun-llama-cpp per-cc MMQ config table. Implement as an mmq-config-ampere seam over upstream mmq.cuh template config selection after the rebranch. Do NOT copy their GGML_CUDA_MMQ_SRAM_LAYOUT_* infrastructure; the seam only.
- Item 14: llamAmpere bug-pattern audit of our kernels (not code ports):
  - f12b8c71 pattern: stream decode reading each q head's mask row instead of the KV group's first - audit our posmask + kvq kernels for this class
  - ce60fd71 pattern: FA stream-k fixup zero-write for invisible keys - audit same

Reference only: JakeATX/llamAmpere is structurally unmergeable (273 KB fattn.cu, own KV/weight formats); ik_llama.cpp is a parallel FA universe; use as design references only.

## Exit criteria

- mmq-config-ampere seam builds on sm_86 and selects per-cc configs without touching the SRAM-layout path
- audit notes filed for both llamAmpere bug classes against kvq-attn*.cuh and fattn-posmask-* kernels, with fixes where applicable

Parent epic: #<epic>
