# KoiCompute & DeepSeek V4.1 Flash Subagent Workflow Guide

## 1. Verified Empirical Limits (Anthropic Messages Proxy vs OpenAI Chat)

On this workstation, all Antigravity subagents (`forceAllSubagents: true`, `tierMap` for `flash`/`flash_lite`/`pro`) route through the local proxy chain:

```text
Antigravity -> agy-request-shrinker (:24190)
            -> antigravity-custom-models (:24191, maxConcurrent=64, maxRpm=600)
            -> agy-koi-anthropic-proxy (:24193/koi/v1, Anthropic /v1/messages)
            -> api.koicompute.co (deepseek/deepseek-v4.1-flash-1214)
```

### Real Measured Limits vs Documentation
| Dimension | OpenAI `/v1/chat/completions` | Anthropic `/v1/messages` (Active Route) | Operational Design Rule |
|---|---|---|---|
| **HTTP Body Cap** | `2 MiB` (`413 The body is over 2 MiB`) | **~`4.0 MiB`** (`4.7-5.0 MiB` -> `413`/`503`; proxy clamps at **`3.8 MB`**) | Pure-text contexts easily reach **500k+ tokens** (~2-3 MB UTF-8) over `/v1/messages`. |
| **Context / Output** | `1,048,576` in / `131,072` out | `1,048,576` in / `131,072` out | Keep `max_tokens` generous when reasoning effort is `high`/`max`. |
| **Single Image** | Tightly bound by 2 MiB body | **`<= 950 KB` decoded** (`<= 1.28 MB` b64, `<= 1.5M px`, max dim `1568px`) | Larger images return `400 "The model can't take an attachment in this request"`. |
| **Multi-Image Budget** | Tightly bound by 2 MiB body | **Pixel-budgeted: `<= 460k px` total** across `>1` images (`<= 1 MB` total b64) | `2x600x400` (480k px) passes; `2x512x512` (524k px) fails `400 "more images"`. Adaptive steps: `4 -> 3 -> 2 -> 1 -> 0`. |
| **Tool-Result Images** | Inline | Must be hoisted to top-level `user` content blocks | Handled automatically by `agy-koi-anthropic-proxy`. |
| **Concurrent Streams** | 429 `"Too many Stream requests"` | Proxy semaphore: **`15` concurrent upstream streams** (`6` heavy JSON parse slots, `5` retries) | Keep `run_workflow` `parallel()` fan-out `<= 12` concurrent subagents to avoid 429 queue saturation. |
| **Prompt Caching** | `$0.02` in / `$0.001` cache / `$0.12` out per 1M | Same (`20x` discount on cached input; ~`$5` / 1B tokens at ~90% cache hit) | Reuse identical static prefixes and multi-turn stateful agents (`a = agent(...)`) to maximize cache hits. |

---

## 2. Subagent Delegation Architecture for Body Simulator

Because DeepSeek V4.1 Flash is ultra-cheap (~$5/1B cached tokens) and supports 500k+ pure-text contexts via `/v1/messages`, yet has lower reasoning rigor than the lead architect model:

1. **Deterministic Python First (Zero LLM Tokens)**:
   - API harvesting (Europe PMC, OpenAlex, PubMed, arXiv, bioRxiv), deduplication, rate limiting, JATS XML parsing, SHA-256 content addressing, and paywall wishlist tracking run strictly in Python (`tools/harvest/`).
2. **Cache-Optimal Batched Micro-Tasks**:
   - Keep system instructions + `research/taxonomy.json` excerpt + JSON output schema **byte-identical** at the start of every worker prompt so Koi prompt caching hits ~90%+.
   - Feed pure JATS XML / plain text chunks (no raw PDF images!) to subagents. A single multi-turn worker can safely process 10-20 papers sequentially within a 150k-350k token window (well under the 3.8 MB body cap) while paying cached rates on the entire static prefix.
3. **Strict Anti-Hallucination & Provenance Gate**:
   - Every quantitative biomechanical or morphometric extraction MUST return a strict JSON object with `doi`/`pmcid`, `value`, `unit`, `sample_n`, `age_range`, `sex`, `ancestry`, and an **exact verbatim quote** verified programmatically against the source text.
4. **English-Only Post-Filter**:
   - Every subagent prompt explicitly mandates English/Latin script only, and every generated artifact/code file is checked by `tools/check_english_only.py` before staging or commit.
5. **Visual Figures Escalation**:
   - Default literature pipelines send **0 images** to KoiCompute. When a critical figure (anatomical cross-section or stress-strain curve) requires inspection, either crop to a single `< 800 KB` / `<= 1568px` image or inspect directly with the lead model.
6. **Planned Plugin Improvements (`antigravity-custom-models`)**:
   - Add an optional per-project response/output English-only telemetry counter and adaptive 429 concurrency controller (AIMD) in `agy-koi-anthropic-proxy` / `antigravity-custom-models` if sustained 12-15x workflow fan-outs encounter upstream throttling.
