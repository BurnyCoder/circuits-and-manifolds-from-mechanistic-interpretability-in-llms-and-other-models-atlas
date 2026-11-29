# Learnings: greater-than

- **Early MLPs belong to the embedding pathway.** Patching MLPs 0–7 with "01" activations erased the start year itself
  and gave PD −53%: a method bug, not a finding. Circuit-only now patches the 137 non-circuit heads only (global
  learnings file).
- **Memory spill.** The first full run stalled because all 1,164 prompts × every patch combination were processed at
  once and the Windows driver spilled VRAM to shared memory. Chunking into 128-prompt accumulators fixed it (98 s total).
- **PD higher than the paper.** The independent audit (2026-11-29) suspected our renormalisation of p(y) over the 100
  two-digit tokens (Hanna et al.'s code uses the full softmax) and tested it with an audit row: PD is unchanged, because
  GPT-2 puts essentially all its probability on the year tokens here. The hypothesis was wrong. Our 12 nouns and single
  century (vs 120 nouns and 7 centuries) remain the plausible, untested cause. The criterion only requires PD > 50%.
