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
| **HTTP Body Cap** | `2 MiB` (`413 The body is over 2 MiB`) | **~`4.0 MiB`** (`4.7-5.0 MiB` -> `413`/`503`; proxy clamps at **`3.8 MB`**) | Pure-text multi-turn contexts easily reach **500k+ tokens** (~2-3 MB UTF-8) over `/v1/messages`. |
| **Antigravity Single-Prompt Cap (EMPIRICAL)** | N/A (client-side) | **`~191.5 KB` (`191,576` bytes)** per single `USER_REQUEST` | **CRITICAL**: Never inline >150 KB directly into `agent(prompt=...)`! Antigravity silently truncates `USER_REQUEST` above ~191.5 KB before it reaches KoiCompute. Pass **file paths** instead and let the subagent read slices via `read_file` (46 KB/call) so multi-turn context grows cleanly to 500k+ tokens with ~95%+ cache hits. |
| **Context / Output** | `1,048,576` in / `131,072` out | `1,048,576` in / `131,072` out | Keep `max_tokens` generous when reasoning effort is `high`/`max`. |
| **Single Image** | Tightly bound by 2 MiB body | **`<= 950 KB` decoded** (`<= 1.28 MB` b64, `<= 1.5M px`, max dim `1568px`) | Larger images return `400 "The model can't take an attachment in this request"`. |
| **Multi-Image Budget** | Tightly bound by 2 MiB body | **Pixel-budgeted: `<= 460k px` total** across `>1` images (`<= 1 MB` total b64) | `2x600x400` (480k px) passes; `2x512x512` (524k px) fails `400 "more images"`. Adaptive steps: `4 -> 3 -> 2 -> 1 -> 0`. |
| **Tool-Result Images** | Inline | Must be hoisted to top-level `user` content blocks | Handled automatically by `agy-koi-anthropic-proxy`. |
| **Concurrent Streams (EMPIRICAL)** | 429 `"Too many Stream requests"` | Proxy semaphore: `15` upstream streams (`6` heavy JSON slots). Measured: **7x parallel = `20.8s`** (~3s/agent), **12x parallel = `101.2s`** (queuing overhead). | **Sweet spot: `6-8` concurrent workflow agents per wave** for peak throughput without queue contention or 429 storms. |
| **Prompt Caching (EMPIRICAL)** | `$0.02` in / `$0.001` cache / `$0.12` out per 1M | Measured in multi-turn transcripts: `87,294` -> `98,050` cached (`97%+` hit rate on turn 2+!). | Reuse identical static prefixes and multi-turn stateful agents (`a = agent(...)`) reading local files to lock in ~90-97% cache read rates (~`$5` / 1B tokens). |

### Empirical Benchmark Summary (2026-12-21)
- **7x Parallel Tier-1 Strategists**: `20.76s` wall-clock, `7/7` valid JSON, `0` English-only violations.
- **12x Parallel Metric Workers**: `101.20s` wall-clock, `12/12` valid JSON (proves `12x` succeeds reliably, but `6-8x` is ~3x faster per agent due to `HEAVY_CONCURRENCY=6` and upstream load).
- **175.6 KB (~44k token) Inline Needle Recall**: `8.69s`, `3/3` exact numeric matches across start/mid/end.
- **864 KB & 1.75 MB Inline Prompts**: Exposed Antigravity's client-side `191,576`-byte `USER_REQUEST` truncation; also confirmed DeepSeek V4.1 Flash honestly refuses to fabricate missing fields when input is truncated rather than hallucinating.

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
6. **Planned Plugin Improvements (`antigravity-custom-models` / `agy-koi-anthropic-proxy`)**:
   - **Split Large-Body Semaphore (`> 1.8 MB`)**: KoiCompute may enforce a stricter concurrency ceiling specifically for requests with bodies `>= 2 MiB` (separate from normal small-body streams). Adding a dedicated `LARGE_BODY_CONCURRENCY = 2` semaphore (for bodies `> 1.8 MB`) alongside `UPSTREAM_CONCURRENCY = 15` prevents 2+ MB requests from triggering burst 429/503s while keeping normal file-chunked workers (`150-400 KB`) running at full 6-8x speed.
   - Add an optional per-project response/output English-only telemetry counter and adaptive 429 concurrency controller (AIMD) for sustained multi-wave literature fan-outs.
