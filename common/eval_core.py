"""Frozen request and scoring code shared by both studies."""
import argparse
import concurrent.futures
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

COMMON = Path(__file__).parent


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def grade(text, expected):
    clean = text.strip()
    clean = re.sub(r"^\x60{3}(?:json|text)?\s*(.*?)\s*\x60{3}$", r"\1", clean, flags=re.S)
    if type(expected) is int:
        clean = clean.replace(",", "")
        return bool(re.fullmatch(r"[+-]?\d+(?:\.0+)?", clean)) and int(clean.split(".")[0]) == expected
    try:
        actual = json.loads(clean)
    except (ValueError, TypeError):
        return False
    return (isinstance(actual, dict) and actual.keys() == expected.keys()
            and all(type(actual[k]) is type(v) and actual[k] == v for k, v in expected.items()))


class API:
    def __init__(self, base, engine):
        self.base = base.rstrip("/")
        self.engine = engine
        self.model = self.call("/v1/models")["data"][0]["id"]

    def request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=900)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{path} HTTP {exc.code}: {exc.read().decode()}") from exc

    def call(self, path, payload=None):
        with self.request(path, payload) as response:
            return json.load(response)

    def chat(self, prompt, **settings):
        return {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "top_p": 1, "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False}, **settings}

    def raw(self, prompt, **settings):
        return {"model": self.model, "prompt": prompt, "temperature": 0,
                "top_p": 1, "max_tokens": 1, **settings}

    def tokenize(self, prompt):
        if self.engine == "llama":
            return self.call("/tokenize", {"content": prompt, "add_special": False})["tokens"]
        return self.call("/tokenize", {"model": self.model, "prompt": prompt,
                                       "add_special_tokens": False})["tokens"]

    def stream(self, path, payload, barrier=None):
        payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        if barrier:
            barrier.wait(timeout=30)
        start = time.monotonic()
        first = None
        last = None
        finish = None
        usage = {}
        with self.request(path, payload) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                body = raw[5:].strip()
                if body == b"[DONE]":
                    break
                event = json.loads(body)
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    chunk = choice.get("text") or delta.get("content") or delta.get("reasoning_content")
                    if chunk:
                        last = time.monotonic()
                        if first is None:
                            first = last
                    finish = choice.get("finish_reason") or finish
        if first is None or not usage.get("completion_tokens"):
            raise RuntimeError(f"missing output timing or token usage: {usage}, {finish}")
        return dict(start=start, first=first, last=last, end=time.monotonic(),
                    usage=usage, finish=finish)


def quality(api, repeats, slice_only, emit):
    items = read_rows(COMMON / "battery.jsonl")
    for repeat in range(repeats):
        for item in items[:20] if repeat and slice_only else items:
            try:
                if slice_only:
                    response = api.call("/v1/chat/completions", api.chat(item["prompt"]))
                    choice = response["choices"][0]
                    answer = choice["message"].get("content") or ""
                    reasoning = choice["message"].get("reasoning_content")
                else:
                    prompt = ("<|system|>Reasoning Effort: Max<|user|>" + item["prompt"]
                              + "<|assistant|><think></think>")
                    response = api.call("/v1/completions", api.raw(prompt, max_tokens=96))
                    choice = response["choices"][0]
                    answer = choice["text"]
                    reasoning = None
                emit(dict(kind="quality", repeat=repeat, id=item["id"], task=item["task"],
                          answer=answer, correct=grade(answer, item["answer"]),
                          finish=choice["finish_reason"], usage=response.get("usage"),
                          reasoning=reasoning))
            except (OSError, RuntimeError, KeyError, ValueError) as exc:
                emit(dict(kind="quality_error", repeat=repeat, id=item["id"], error=str(exc)))
                raise


def decode(api, emit):
    endpoint = "/v1/completions"
    # Distinct prefix per request/replicate prevents prompt-cache hits between samples.
    def decode_prompt(concurrency, repeat, stream):
        label = f"{stream * 113 + concurrency * 1039 + repeat * 3191:06d}"
        return (f"{label} Continue this technical essay explaining tree traversal, hash tables, "
                "and database indexing. Include many concrete examples and implementation details.\n"
                "Database engineers can use several complementary data structures to")

    api.stream(endpoint, api.raw(decode_prompt(1, -1, 0), max_tokens=24, ignore_eos=True))
    for concurrency in (1, 16):
        with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
            for repeat in range(3):
                barrier = threading.Barrier(concurrency)
                futures = [pool.submit(api.stream, endpoint, api.raw(
                    decode_prompt(concurrency, repeat, i), max_tokens=256, ignore_eos=True), barrier)
                    for i in range(concurrency)]
                streams = [future.result() for future in futures]
                n = sum(row["usage"]["completion_tokens"] for row in streams)
                wall = max(row["last"] for row in streams) - min(row["first"] for row in streams)
                good = all(row["usage"]["completion_tokens"] == 256 for row in streams)
                emit(dict(kind="decode", concurrency=concurrency, repeat=repeat, streams=streams,
                          exact_length=good, tokens_per_s=(n-concurrency)/wall if wall and good else None))


def prefill(api, emit):
    for target in (8192, 131072):
        for repeat in range(3):
            prefix = f"{target + 1711 * repeat} Station benchmark sequence:"
            # Strings preserve compatibility with inference engines that reject token arrays.
            # Token counts are verified by the serving endpoint's own usage field.
            filler = " log datum pulse flux input signal stage sample"
            text = prefix + filler * (target // 8)
            if api.engine in ("tensorfold", "vllm", "llama"):
                ids = api.tokenize(text)
                if api.engine == "llama":
                    if len(ids) < target:
                        text += filler * ((target - len(ids)) // 8 + 2)
                        ids = api.tokenize(text)
                    text = ids[:target]
                elif len(ids) != target:
                    text = api.call("/detokenize", {"model": api.model, "tokens": ids[:target]})["prompt"]
            row = api.stream("/v1/completions", api.raw(text, ignore_eos=True))
            actual = row["usage"]["prompt_tokens"]
            ttft = row["first"] - row["start"]
            emit(dict(kind="prefill", target=target, actual=actual, repeat=repeat, ttft=ttft,
                      exact_length=actual == target, effective_tokens_per_s=actual/ttft))


def calibrate(api, emit):
    for item in read_rows(COMMON / "calibration.jsonl"):
        prefix, text = item["prefix"].rstrip(), item["prefix"] + item["suffix"]
        target = api.call("/v1/completions", api.raw(prefix))["choices"][0]["text"]
        scores = None
        offset = None
        error = None
        try:
            if api.engine == "sglang":
                out = api.call("/generate", {"text": text, "sampling_params": {
                    "temperature": 0, "max_new_tokens": 0}, "return_logprob": True,
                    "logprob_start_len": 0, "top_logprobs_num": 20})["meta_info"]
                base = api.call("/generate", {"text": prefix, "sampling_params": {
                    "temperature": 0, "max_new_tokens": 0}})["meta_info"]
                offset = base["prompt_tokens"]
                scores = []
                for chosen, alternatives in zip(out["input_token_logprobs"], out["input_top_logprobs"],
                                                strict=True):
                    scores.append({"target": chosen[1], "logprob": chosen[0], "top": {
                        str(entry[1]): entry[0] for entry in alternatives or []}})
            else:
                ids = api.tokenize(text)
                offset = len(api.tokenize(prefix))
                choice = api.call("/v1/completions", api.raw(text, prompt_logprobs=20))["choices"][0]
                raw = choice["prompt_logprobs"]
                scores = [None if lp is None else {
                    "target": token, "logprob": lp.get(str(token), {}).get("logprob"),
                    "top": {k: v["logprob"] for k, v in lp.items()
                            if v.get("rank") is not None and v["rank"] <= 20}}
                    for token, lp in zip(ids, raw, strict=True)]
        except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
            error = str(exc)
        emit(dict(kind="calibration", id=item["id"], first_token_text=target,
                  offset=offset, scores=scores, logprobs_error=error))


def run(study):
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", required=True)
    cli.add_argument("--engine", choices=("tensorfold", "vllm", "sglang", "llama"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--phase", choices=("all", "speed", "decode", "prefill", "quality", "calibration"), default="all")
    args = cli.parse_args()
    api = API(args.base, args.engine)
    with args.output.open("x") as output:
        def emit(value):
            output.write(json.dumps(value, allow_nan=False) + "\n")
            output.flush()

        emit(dict(kind="metadata", study=study, model=api.model, engine=api.engine, phase=args.phase))
        if args.phase in ("all", "speed", "decode"):
            decode(api, emit)
        if study == "qwen" and args.phase in ("all", "speed", "prefill"):
            prefill(api, emit)
        if args.phase in ("all", "quality"):
            quality(api, 2, study == "qwen", emit)
        if study == "qpb" and args.phase in ("all", "calibration"):
            calibrate(api, emit)
        emit(dict(kind="finished"))
