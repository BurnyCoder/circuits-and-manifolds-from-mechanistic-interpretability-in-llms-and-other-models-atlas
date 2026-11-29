# Learnings: The world inside a world model (trained here)

- Neighbouring frames are near-duplicates, so probes must be split by rollout, not by frame.
- The 19-minute smoke test came from CPU contention with other checks. Early full runs took about four minutes; the
  current results' run took about 18.5 minutes (`runtime_s` 1,113).
