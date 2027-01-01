# Inkling 2 Mini

Profile: `inkling2-mini-gsqrco-iq3s`. Machine-readable records are referenced throughout; all measurements are from the Linux/NVIDIA host (i5-13420H, RTX 4050 Laptop 6 GiB, 15 GiB RAM, swap active system-wide).

## Adding the model

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is Thinking Machines' looped multimodal MoE: 24 layers whose middle 12 run three times per token (48 cache slots), 128 routed experts with 8 active, 5.4B active / 26.4B total parameters, native 1M context. The engine pin moved deliberately to the fork's `codex/upstream-2026-12-31-turboquant` tip: Inkling-2 needs llama.cpp b12611+ and its DSpark draft b12720+, both absent from the Oct-14 pin; the sync branch keeps TurboQuant KV-cache tuning.

Quant: [ISTA-DASLab GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) (3.50 bpw, 11.43 GB, 99.2% of base task average per the card; the token embedding stays BF16 in system RAM). APEX has no Inkling build; GSQ-RCO is the card-recommended operating point. The DSpark draft `dspark-Q8_0` (0.40 GB) was fetched but **disabled**: it measured 3.9-5.5 tok/s against 7-11 tok/s without it (acceptance 32.6%, mean drafted-run length 1.98 of n_max 3).

```bash
scripts/download-model.sh inkling2-mini-gsqrco-iq3s
scripts/run.sh inkling2-mini-gsqrco-iq3s
scripts/benchmark.sh inkling2-mini-gsqrco-iq3s
```

## Tuned winner at 262,144 context

`turbo4/turbo4` KV, flash attention on, auto GPU fit (`-ngl auto`), 8 threads / 12 batch threads, `--n-cpu-moe 24`, draft off, greedy:

| Context | KV cache | Prefill | Generation | Process RSS |
|---:|---|---:|---:|---:|
| 262,144 | `turbo4/turbo4` | 11.24 tok/s | **11.16 tok/s** | 13.7 GiB |

The 11,425,259,648-byte GGUF has SHA-256 recorded in `results/model-inkling2-mini-gsqrco-iq3s.json`. Sweeps: expert split plateaus 9.9-10.0 tok/s for `--n-cpu-moe` 20-28; threads 12 hurt (5.9); ngram-mod speculation 8.9-10.9 tok/s under load but below plain decode when clean; DSpark draft off is the single biggest lever (2x).

**Quality caveat (measured, not guessed):** with any quantized KV cache this build degenerates into repetition loops beyond ~68k context (turbo2/turbo4 clean at 65,536 and below, looping at 69,632+ on CPU and GPU alike; q8_0 loops even at 2k). `f16/f16` KV generates cleanly at 131,072 (verified) but f16 KV at 262,144 does not fit this machine's RAM (load fails) and f16 KV decode collapses to 1.35 tok/s at 131k. So the 262k record above is the throughput configuration; generation quality at depth is only trustworthy up to ~65k with `turbo2/turbo2` (13.1 tok/s, clean) or at 131k with `f16/f16` (clean, slow). Runs used `SKIP_PREFLIGHT=1` because swap is active system-wide on this box (no sudo to swapoff); treat numbers as diagnostic-grade.

## Strata side-by-side (same weights)

Strata Engine (v0.2.48 terminal, Inkling engine 0.1.99) with the **same GSQ-RCO IQ3_S GGUF** via `--model-path`: at 128k context it serves **17.46 tok/s** decode / 40.57 tok/s prefill against TurboQuant's 13.35 / 16.07 at the same context — ~1.3x faster. Strata **cannot load 262k on this machine at all** ("conversation memory has nowhere to go"; SQ-10 pack plan warned SSD streaming), while the TurboQuant engine runs 262k. UnbiasedStrata has Inkling engine submodules and a parity suite but no Inkling packs in its pack repo; not benched. Records: `results/engine-bench-inkling2-mini-gsqrco-iq3s-strata-128k-*.json`.
