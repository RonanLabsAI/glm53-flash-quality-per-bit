# Study 3 · GLM-5.3-Flash quality per bit on GB300

Protocol v1. Freeze launchers, the battery, calibration fixture and scorer before inference. Reserve dgx-station-gb300 GB300 only. Each arm uses a new server process, TP1 and sequential greedy evaluation at temperature zero, with thinking and drafts disabled for the primary task analysis.

## Arms and byte matching

- Reference is the original Z.ai mixed BF16/FP8 checkpoint and SGLang with 94 GiB of CPU offload. At 328 GB on disk it exceeds the card's physical HBM. CPU offload and SGLang are part of the observed deployment, including speed.
- NVIDIA NVFP4 and Mia-AiLab EXL3-4bpw (routed experts) use the same TensorFold binary and settings.
- Optional GGUF is the NAS-cached Unsloth UD-Q4_K_XL. It is a mixed Q4_K alternative to Q4_K_M and IQ4_XS. Include it if the installed llama.cpp can start the exact shards within 300 seconds, with no local copy required. The 199.7 GB directory sits near NVIDIA's 204.5 GB on disk.
- Compare each observed checkpoint to the same reference denominator. Calculate exact bytes from file stat and safetensors offsets, separately for full directory and checkpoint payload or files. Count logical parameters from the reference tensor shapes excluding quantizer scales. Report effective bits per stored reference parameter, which includes the effect of mixed formats and metadata at the respective byte tier. HBM is the server-ready minus idle nvidia-smi delta at MiB resolution, with peak HBM reported separately. Serving HBM includes runtime allocations and may exclude CPU-resident weights.
- Define matched disk bytes as within 5% of the NVFP4 safetensors files, or GGUF shard bytes. Report unmodified arm sizes and treat larger differences as a quality-size comparison. Do not add inert padding or call physical HBM matched without measurements within the same threshold.

## Outcomes

- 120 shared prompts in frozen order and two serial repeats in each process, capped at 96 output tokens. Report first-repeat accuracy by task, full paired agreement and accuracy verdict flip directions against the reference, and within-arm agreement/flip counts. Treat the reruns as a local noise measurement under fixed server state and ordering. The arXiv result studies a different model/runtime and supplies motivation rather than a numerical correction.
- 32 fixed calibration prefixes with known suffixes. Request first greedy token and teacher-forced prompt logprobs with top 20 alternatives where supported. Align suffix tokens by position and token ID. Report teacher-forced NLL in nats, top-1 agreement and coarse-grained reference-to-arm KL over the intersection of top-20 IDs plus one pooled tail bucket. True full-vocabulary KL is a different estimand. First generated token text agreement and task flips remain available if an engine omits prompt probabilities. Preserve API errors, denominators and granularity.
- Three C1 and three synchronous C16 decode repeats, 256 tokens per stream, same timing and length criteria as Study 2. Sample temperature, power, throttle and HBM each second. Interrupt at 88 °C. Preserve every observed error. Any compatible transport recovery is recorded in a dated addendum with original attempt receipts retained.
- Benchmark order is reference, NVFP4, EXL3, optional GGUF. Keep Study 2 and Study 3 arms sequential on the station. Run timing, quality and calibration as independent phases on the same server so a failed endpoint need not erase the other measurements.

Reference [Where Greedy Evaluation Noise Comes From](https://arxiv.org/abs/2612.01085).
