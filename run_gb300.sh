#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c quality-per-bit/SHA256SUMS-current
[[ $(hostname) == sn4622130925 ]]
gpu=DGX-GB300-GPU1
tf=/tmp/tensorfold-gb300-v2
printf '%s  %s\n' 37efecacd06cfca5c4168150ede936927abdc47a4a1266b83727ba3c3929d1a5 "$tf" | sha256sum -c -
export LD_LIBRARY_PATH="<station-home>/ronanlabs-w14b:${LD_LIBRARY_PATH:-}"
model_dir=<models>/hf
ref=$model_dir/zai-org__GLM-5.3-Flash
output=$PWD/quality-per-bit/receipts
port=19431
arm=${1:?reference, nvfp4, exl3, or gguf required}
common=(--uuid "$gpu" --arm "$arm" --study qpb --port "$port" --output "$output")
case "$arm" in
    reference)
        model=$ref
        name=station-studies-qpb-reference
        launch=(--engine sglang --container "$name" -- docker run --rm --name "$name"
            --device "nvidia.com/gpu=$gpu" -e "CUDA_VISIBLE_DEVICES=$gpu"
            --ipc=private --shm-size=4g -p "127.0.0.1:$port:8000"
            --mount "type=bind,src=$model,dst=/model,readonly"
            --entrypoint python3 sha256:64fa8ec394f2ccbd42e38e765e9af23213f67df21e1bc5c5f6ff5ac8e3bbc28b
            -m sglang.launch_server --model-path /model --served-model-name glm-reference
            --host 0.0.0.0 --port 8000 --trust-remote-code --context-length 8192
            --cpu-offload-gb 94 --mem-fraction-static 0.90 --max-total-tokens 16384
            --max-running-requests 16 --chunked-prefill-size 2048 --disable-radix-cache
            --disable-decode-cuda-graph --disable-prefill-cuda-graph --reasoning-parser glm45)
        ;;
    nvfp4|exl3)
        if [[ $arm == nvfp4 ]]; then
            model=$model_dir/nvidia__GLM-5.3-Flash-NVFP4
        else
            model=$model_dir/Mia-AiLab__GLM-5.3-Flash-EXL3-4bpw-TensorFold
        fi
        launch=(--engine tensorfold -- "$tf" serve "$model" --backend cuda --device 0 --tp 1 --rank 0
            --host 127.0.0.1 --port "$port" --no-thinking --no-drafts --no-update-check
            --context 8192 --parallel 16 --prompt-cache-gib 0)
        ;;
    gguf)
        model=<nas-models>/unsloth__GLM-5.3-Flash-GGUF/UD-Q4_K_XL
        name=station-studies-qpb-gguf
        image=ghcr.io/ggml-org/llama.cpp@sha256:cfc95441e830c4b1120e6fee6f45746bfbd556374ad1c76420b9d3d9d8f82251
        launch=(--engine llama --container "$name" --startup-seconds 300 -- docker run
            --rm --init --name "$name" --device "nvidia.com/gpu=$gpu" -e "CUDA_VISIBLE_DEVICES=$gpu"
            --ipc=private --shm-size=4g -p "127.0.0.1:$port:8080"
            --mount "type=bind,src=$model,dst=/model,readonly" "$image"
            --model /model/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf --n-gpu-layers 999
            --host 0.0.0.0 --port 8080 --ctx-size 32768 --parallel 16 --jinja --reasoning off)
        ;;
    *) exit 2 ;;
esac
status=0
python3 common/guarded.py "${common[@]}" "${launch[@]}" || status=$?
python3 quality-per-bit/weights.py "$ref" "$model" > "$output/$arm/weights.json"
exit "$status"
