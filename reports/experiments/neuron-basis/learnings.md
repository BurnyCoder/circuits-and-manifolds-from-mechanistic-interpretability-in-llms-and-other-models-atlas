# Learnings: Neurons as an interpretable basis (Goodfire)

- Read the method from the primary source. Goodfire zeroes; their band experiments mean-ablate; ericzhou12 mean-fills. The three rules give very different numbers.
- Caching reference log-probs over a 152k vocabulary needs ~7 GB in full mode and crashed the run. The reference is now recomputed per sequence.
- Check set sizes before comparing shares. An earlier text said the top 1% was about 8,800 cells per sequence and that its gate-open share matched Goodfire's for comparably large sets; the top 1% of 28 × 512 × 6,144 cells is about 880,800 cells, about 110× Goodfire's largest set (Top 8,000), and their gate-open share falls with set size. The second independent audit (2026-11-29) added our shares at their Top-100 / 800 / 8,000 sizes.
- Say where a number comes from: "we leave the shared expert neurons unchanged" is from Goodfire's text, and so is "experts composed of 512 neurons each" (an earlier version of this file called 512 our derivation, 20,480 ÷ 40 layers; the post states it). The loss CI resamples 48 contiguous 512-token chunks, which can span or share articles, not documents.
