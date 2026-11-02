# Four engines, one GGUF: Ornith 1.5 35B-A3B on a 6 GB laptop GPU

Does an SSD-streaming engine (Strata and its forks) beat llama.cpp on a model that does not fit in VRAM or RAM? Same GGUF everywhere (`Ornith-1.5-35B-A3B-APEX-Compact.gguf`, 16.5 GB, SHA-256 `846eb412...`), RTX 4050 Laptop 6 GB, 15 GB RAM, i5-13420H, 131,072-token window, f16 KV cache, sampling 0.6 / 0.95 / 20 / 0 on every engine.

| Engine | Build | Config |
|---|---|---|
| llama.cpp (TurboQuant fork) | `ca28b4bc0`, pinned | `--n-cpu-moe 38 --moe-cache on`, tuned on this box (see `config/local`) |
| UnbiasedStrata | `22abfdb`, PolyStrata poly.1 engines | `--tail-skip 0 --vram-reserve-mib 256`; no thinking cap (the front end drops it) |
| PolyStrata | v0.1.45-poly.7 `fabae0d`, built with cmake | fast: reserve 256; safe: `--kv-whole` |
| Strata (Niko1221) | v0.1.45 | cannot load this file: needs the MTP GGUF (`missing qwen35moe.nextn_predict_layers`) |

## Speed (prefill / decode, tok/s)

Prompts are real Python standard-library source, a different slice per run, ending in a "review this code" task; decode is 2,048 generated tokens (512 at ~120k). Median of 3 runs at 4k and 16k, one run at 32k and ~120k.

| Engine | 4k | 16k | 32k | ~120k (time to first token) |
|---|---|---|---|---|
| llama.cpp | 228 / 33.1 | 256 / 30.6 | 184 / 27.7 | 60 / 20.8 (33 min) |
| UnbiasedStrata | 709 / 46.7 | 921 / 39.3 | 849 / 39.0 | 542 / 18.0 (3.7 min) |
| PolyStrata, fast | 844 / 46.8 | 1,060 / 45.5 | 1,100 / 46.0 | failed near 65k: no VRAM for the attention cache |
| PolyStrata, safe (`--kv-whole`) | 559 / 36.9 | 470 / 35.7 | 473 / 33.9 | 425 / 22.2 (4.8 min) |

## Agent results (pi, no output cap, one fresh session per task)

| Engine | Pi short-python | Pi long session (~94k-token repo) | ML coding eval (two samples) | Agent-traffic prefill / decode |
|---|---|---|---|---|
| llama.cpp | 6/6 | 3/3 facts, 23.4 min | 7/10, 8/10 | 132 / 31 |
| UnbiasedStrata | 6/6 | 3/3 facts, 4.1 min | 9/10, 6/10 | 339 / 44 |
| PolyStrata | 6/6 | 3/3 facts, 4.9 min (safe config) | 8/10, 9/10 | 414 / 51 |

The long session reads 44 generated modules with the `read` tool (peak context ~98k tokens), then must return three constants planted at 5%, 50% and 95% of the repo. The ML eval is `benchmark-data/ml-coding`: ten numpy/pandas/sklearn tasks scored by hidden tests.

## What it shows

- **Up to 32k the Strata-family engines read prompts 1.8-6x faster and decode 1.1-1.7x faster than llama.cpp**, depending on engine and config (UnbiasedStrata and PolyStrata fast: 3-6x and 1.3-1.7x; PolyStrata safe: 1.8-2.6x and 1.1-1.2x). The 40-50 tok/s decode target is reached only by the fast configs, and only up to about 32k tokens of prompt.
- **At the full window every engine decodes at 18-22 tok/s.** The gap that remains is prefill: a 120k prompt takes 33 minutes on llama.cpp and under 5 on the Strata-family engines, so loading a large codebase is where the difference is felt (the long pi session: 23 minutes against 4-5).
- **Long, varied prompts are disk-bound on this machine.** The model is 16.5 GB and about 12 GB of RAM is usable as page cache, so experts stream from the SSD (600+ MB/s reads, GPU at ~20 W, `llama-server` in disk wait). A repeated-sentence prompt hid this: it used few experts and gave llama.cpp 254 tok/s prefill at 120k, against 60 on real text (`results/_filler-corpus/` keeps the first numbers). The effect is small at 4k-16k (10-16%) and large at depth. UnbiasedStrata read 15.6 GB from disk during its 120k run.
- **PolyStrata's speed has a price.** The fast config borrows VRAM from the attention cache as the context grows, which runs out near 65k tokens. `--kv-whole` reserves the cache for the whole window and always completes, but costs 34-57% of prefill and 21-26% of decode at 4k-32k.
- **No quality difference between engines shows up.** Pooled ML passes are 15/20, 15/20 and 17/20, and individual tasks flip between samples on the same engine (UnbiasedStrata went from 9 to 6). The model samples at temperature 0.6, so these are draws, not a ranking. The misses are real model errors (a loss that is wrong at logits of 1e4, a softmax that is never normalised, rows returned in sorted order), not scorer bugs.

## Caveats

- One laptop, one model file. The GPU reached 88 C and its clock dipped to about 1.9-2.1 GHz at times, so later runs were a little hotter than earlier ones.
- llama.cpp's real-text 4k, 16k and 32k runs were made with a Hermes gateway and three Docker containers running (about 300 MB of RAM); they were stopped before the later runs.
- The Strata-family engines speculate ahead; llama.cpp does not. UnbiasedStrata is frozen at the poly.1 engines and cannot cap thinking.
- PolyStrata's server cannot count tokens ahead of time, so its prompts land within about 10% of the nominal size; the result files record the real count.
- Timing from the first ML samples of llama.cpp and UnbiasedStrata is invalid (the proxy ignored tool-call tokens, since fixed); only the second samples' timing is used.

## Reproduce

```bash
scripts/benchmark-engines.sh --engine NAME --model-id ID --engine-version V --url http://127.0.0.1:8000/v1   # speed
scripts/benchmark-pi.sh --suite ml-coding --python .venv/bin/python --engine NAME --model-id ID --url http://127.0.0.1:8000/v1
scripts/benchmark-pi-long.sh --engine NAME --model-id ID --url http://127.0.0.1:8000/v1
.venv/bin/python scripts/plot-engines.py   # results/plots/ornith_engines_{speed,table}.png
```

`scripts/timing-proxy.py` sits between pi and the engine and records time to first token and token counts for every request, so prefill and decode are measured the same way for every engine. Start each engine yourself; the scripts never launch one.

![Prefill and decode by prompt length](../../results/plots/ornith_engines_speed.png)

![Agent results](../../results/plots/ornith_engines_table.png)
