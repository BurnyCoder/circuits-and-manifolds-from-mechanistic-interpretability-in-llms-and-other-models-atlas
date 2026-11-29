# Learnings: The colour bicone in an image autoencoder

- The official FLUX repositories are gated by click-through terms on the user's account. The ungated diffusers copy avoided accepting terms on the user's behalf, at no cost in fidelity: its weights file is byte-identical to the VAE in `black-forest-labs/FLUX.1-dev` and `FLUX.1-schnell` (same git blob 3557b83a…, 167,666,902 bytes).
- With HF_HOME moved to another disk the pipeline ran unauthenticated. Setting HF_TOKEN_PATH fixed this without copying the token.
