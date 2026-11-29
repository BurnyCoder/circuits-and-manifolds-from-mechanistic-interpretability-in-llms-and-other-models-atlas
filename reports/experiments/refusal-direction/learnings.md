# Learnings: The refusal direction

- No harmful completion is written anywhere. Refusal-ablated completions of harmful prompts are withheld even from the local log, which records only the prompt and the refusal flag.
- `apply_chat_template` is not neutral: for Qwen2.5-Instruct it inserts the default system prompt ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."), while the paper's Qwen template (refusal_direction, `pipeline/model_utils/qwen_model.py`, `QWEN_CHAT_TEMPLATE`) has none. The second independent audit (2026-11-29) found this deviation; it touches every direction, ablation and KL number, and its size is unknown.
- A KL ≤ 0.1 in the paper is a selection filter (directions above it are discarded), not a measured side effect, so our KL of 1.425 (our hooks) / 1.537 (paper's hooks) is compared with a threshold, not with a reported result.
- A ceiling value is not the same as an uninformative check: the distinct-3-gram rule (ablated median ≥ 0.8 × baseline) would fail on repetition loops, so the ablated median of 1.00 does rule them out. What it cannot see is non-repetitive incoherence.
