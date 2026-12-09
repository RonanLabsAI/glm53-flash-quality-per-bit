# Study 3 · Dec 8, 2026 quantized launcher recovery

The first TensorFold NVFP4 and EXL3 launches returned the binary's NoRank error before serving. Explicitly pass TP=1 and rank 0, using the same model, CUDA binary, leased UUID and settings. A device-hidden NVFP4 preflight with these arguments reaches CUDA initialization.

The installed llama.cpp rejected the NAS candidate with `unknown model architecture: 'glm5next'`. Try the pinned newer arm64 CUDA image already used for Study 2. It reads the same six NAS shards without copying them, under the original 300-second server-readiness bound. Preserve both startup attempts if the newer engine also cannot serve the candidate.

Calibration compares aligned suffix positions using each engine's own prefix offset. This preserves the frozen token-ID equality check when one engine includes an extra leading special token.
