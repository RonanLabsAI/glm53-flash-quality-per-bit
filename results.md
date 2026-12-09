# Study 3 · GLM-5.3-Flash quality per bit

The bakeoff measured three checkpoints on the dgx-station-gb300 GB300. The original Z.ai reference used SGLang with 94 GiB of configured CPU offload and an FP8 KV cache. The two quantized arms used the same TensorFold binary, BF16 KV and TP1 settings. All arms used the amended greedy answer-only format and the frozen 120-item battery.

| Arm | Checkpoint file bytes | Disk bits/parameter | Ready HBM delta, bytes | Serving HBM bits/parameter | Strict accuracy, runs 1 / 2 | C1 / C16, tok/s | Peak GPU temp / power |
|---|---:|---:|---:|---:|---:|---:|---:|
| Z.ai FP8/BF16 | 328,337,455,672 | 8.1746 | 231,389,265,920 | 5.7609 | 39/120 / 39/120 | 3.45 / 53.87 | 57 °C / 1076.28 W |
| NVFP4 | 204,439,103,396 | 5.0899 | 194,156,429,312 | 4.8339 | 37/120 / 37/120 | 96.08 / 93.95 | 52 °C / 605.81 W |
| EXL3 4bpw | 175,642,267,944 | 4.3730 | 176,632,627,200 | 4.3976 | 36/120 / 36/120 | 82.40 / 80.27 | 52 °C / 574.89 W |

The hardware delta is server-ready HBM minus idle HBM, sampled at MiB resolution. Both bits-per-parameter columns use 321,323,031,390 stored reference parameters. EXL3 was 14.09% smaller than NVFP4 on disk, outside the preregistered ±5% match. The 199,707,321,347-byte NAS GGUF was 2.31% smaller than NVFP4 and satisfied the disk criterion. Both cached and newer llama.cpp launchers rejected its glm5next architecture before serving, so its quality, calibration and speed are open.

| Arm | Rerun exact answers | Rerun verdict flips | Exact answers vs reference | Verdict flips vs reference |
|---|---:|---:|---:|---:|
| Z.ai FP8/BF16 | 120/120 | 0 | 120/120 | 0/120 |
| NVFP4 | 120/120 | 0 | 44/120 | 4/120 |
| EXL3 4bpw | 120/120 | 0 | 45/120 | 5/120 |

NVFP4 improved one verdict and worsened three against the reference. EXL3 improved one and worsened four. Paired item IDs and per-task counts are in the machine-readable output. The identical within-arm reruns describe this fixed request order and server process. [Greedy evaluation noise study](https://arxiv.org/abs/2612.01085)

| Arm | First greedy token text equal | Teacher-forced top-1 ID equal | Mean NLL (nats) | Coarse KL from reference (nats) |
|---|---:|---:|---:|---:|
| Z.ai FP8/BF16 | 32/32 | 352/352 | 1.50258 | 0.00000 |
| NVFP4 | 17/32 | 279/352 | 1.47615 | 0.12918 |
| EXL3 4bpw | 19/32 | 288/352 | 1.57787 | 0.13255 |

Calibration covered 32 prefixes and 352 aligned suffix-token positions in each comparison. KL pools the probability mass outside the shared top-20 token IDs into one tail bucket. C16 used 16 synchronized requests. The TensorFold quantized arms sustained nearly the same aggregate throughput at C16 as at C1 with drafts disabled.

[Raw receipts](receipts/), [machine-readable results](results.json), [tokenizer digests](receipts/glm-tokenizer-digests.txt).
