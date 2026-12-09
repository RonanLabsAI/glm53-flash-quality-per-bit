# Study 3 · Dec 8, 2026 GLM greedy prompt transport

The reference chat template at lines 255–257 appends an open `<think>` tag unconditionally. It ignores enable_thinking=false. The first registered quality calls therefore returned 96 reasoning tokens and empty answers. Stop that client, preserve the excluded attempt, and use the same pinned server for the replacement quality phase. Speed used raw completions and is unaffected.

For all Study 3 arms, use one fixed raw completion template with the checkpoint's role delimiters, its default Max effort header and an empty, closed reasoning block. Keep each question, its position, temperature, answer-token limit, repeats and scorer unchanged. The amendment changes no calibration prompts or speed workload.
