# GLM-5.3-Flash Quality-per-Bit Bakeoff on DGX Station GB300

Preregistered comparison of **NVFP4** vs. **EXL3 (4bpw routed experts)** vs. the original **Z.ai FP8/BF16** checkpoint of **GLM-5.3-Flash** (321.3B stored parameters) on a single NVIDIA DGX Station GB300.

## Key Results

| Arm | Disk Size | Disk bpw | Serving HBM Delta | C1 / C16 Decode | Strict Accuracy (Run 1 / 2) | Flips vs. Ref | Teacher-Forced Top-1 | Coarse KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Z.ai FP8/BF16 (CPU offload)** | 328.3 GB | 8.17 | 231.4 GB | 3.45 / 53.87 tok/s | 39/120 / 39/120 | 0/120 | 352/352 (100%) | 0.000 |
| **NVFP4 (TensorFold)** | 204.4 GB | 5.09 | 194.2 GB | **96.08 / 93.95 tok/s** | 37/120 / 37/120 | **4/120** (1+, 3−) | 279/352 (79.3%) | **0.129** |
| **EXL3 4bpw (TensorFold)** | **175.6 GB** | **4.37** | **176.6 GB** | 82.40 / 80.27 tok/s | 36/120 / 36/120 | **5/120** (1+, 4−) | **288/352 (81.8%)** | **0.133** |

- **Within-arm rerun noise:** 120/120 exact output agreement (`0` verdict flips) on all three arms under fixed server state and request order.
- **Size vs. speed trade-off:** EXL3 4bpw uses **28.8 GB (14.1%) fewer disk bytes** than NVFP4 (and **17.5 GB** less ready HBM) with nearly identical coarse KL (`0.133` vs. `0.129` nats) and higher teacher-forced top-1 match (`288/352` vs. `279/352`), while NVFP4 runs **16.6% faster** at single-stream decode (`96.1` vs. `82.4` tok/s).
- **METAR exact decoding (30 items):** 30/30 on all three arms.
- **Scope caveats (read before citing):**
  - EXL3 is 14.1% smaller than NVFP4 on disk (outside the preregistered ±5% byte-match band), so this is a quality-size comparison rather than an exact iso-byte tie.
  - The 199.7 GB Unsloth GGUF (`UD-Q4_K_XL`, 4.97 bpw) matched the ±5% disk criterion, but current `llama.cpp` builds rejected its `glm5next` architecture before serving.
  - The 120-item quality suite used a 96-token greedy answer-only cap (29/120 ref, 44/120 NVFP4, 40/120 EXL3 hit the cap), so absolute accuracy (`36–39/120`) reflects the closed-thinking cap rather than GLM-5.3-Flash's full reasoning ceiling; the clean comparison is **paired verdict flips vs. reference** plus **352-token calibration KL / top-1 match**.

## Files
- [results.md](results.md) & [results.json](results.json) — verified summary tables and machine-readable metrics
- [prereg-v1.md](prereg-v1.md) & [amendment-1.md](amendment-1.md), [amendment-2.md](amendment-2.md), [amendment-3.md](amendment-3.md) — protocol and logged amendments
- [receipts/](receipts/) — scrubbed per-arm quality, calibration, speed, memory, weight, and telemetry receipts
- [SHA256SUMS](SHA256SUMS) — checksums for every committed file

## Disclosure & License
AI-assistance disclosure: agents designed, executed, and drafted under PI supervision (Stephen J. Ronan, MD, RonanLabs); the PI verified every reported number and takes responsibility for every claim. Hostnames, internal IPs, local paths, and hardware UUIDs are scrubbed for public release.

Code and scripts are released under the Apache-2.0 License; benchmark outputs and receipts under CC BY 4.0.
