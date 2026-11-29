# Learnings: greater-than

- **Early MLPs belong to the embedding pathway.** Patching MLPs 0–7 with "01" activations erased the start year itself
  and gave PD −53%: a method bug, not a finding. Circuit-only now patches the 137 non-circuit heads only (global
  learnings file).
- **Memory spill.** The first full run stalled because all 1,164 prompts × every patch combination were processed at
  once and the Windows driver spilled VRAM to shared memory. Chunking into 128-prompt accumulators fixed it (98 s total).
- **PD higher than the paper.** The main reason, found by the independent audit (2026-11-29): we renormalise p(y) over
  the 100 two-digit tokens, while Hanna et al.'s code uses the full-vocabulary softmax (now reported as an audit row).
  Our 12 nouns and single century also differ from the paper's 120 nouns and 7 centuries. The criterion only requires
  PD > 50%.
