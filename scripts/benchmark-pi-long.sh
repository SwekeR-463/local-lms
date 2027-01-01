#!/usr/bin/env bash
# Long-context pi session against any OpenAI-compatible server. Builds a synthetic
# repo (deterministic filler modules, three facts planted at known depths), has pi
# read every file with its read tool so the context grows toward the window, then
# asks for report.py returning the three planted values. Scores correctness and
# records how the session behaved: turns, wall time and the context size reached.
# No output cap; the only stop-loss is the wall-clock timeout, which counts as a failure.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/common.sh"

usage() {
    cat <<'EOF'
Usage: scripts/benchmark-pi-long.sh --engine NAME --model-id ID --url URL [options]

  --engine NAME          provider/label recorded in the result
  --model-id ID          model ID the server serves; recorded in the result
  --url URL              OpenAI base URL, e.g. http://127.0.0.1:8000/v1
  --engine-version STR   engine commit or release (recorded)
  --context-window N     window the server runs with (default 131072)
  --modules N            filler modules in the repo (default 44, about 94k tokens measured with Ornith's tokenizer)
  --thinking LEVEL       pi thinking level (default medium)
  --timeout SECONDS      wall-clock stop-loss for the whole session (default 5400)
  --no-timing            do not put the timing proxy between pi and the engine
EOF
}

ENGINE="" MODEL="" BASE_URL="" ENGINE_VERSION="" CONTEXT_WINDOW=131072 MODULES=44 THINKING=medium TIMEOUT_S=5400 TIMING=1
while (($#)); do
    case "$1" in
        --engine) shift; ENGINE="${1:?missing value}" ;;
        --model-id) shift; MODEL="${1:?missing value}" ;;
        --url) shift; BASE_URL="${1:?missing value}" ;;
        --engine-version) shift; ENGINE_VERSION="${1:?missing value}" ;;
        --context-window) shift; CONTEXT_WINDOW="${1:?missing value}" ;;
        --modules) shift; MODULES="${1:?missing value}" ;;
        --thinking) shift; THINKING="${1:?missing value}" ;;
        --timeout) shift; TIMEOUT_S="${1:?missing value}" ;;
        --no-timing) TIMING=0 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
    shift
done
[[ -n "${ENGINE}" && -n "${MODEL}" && -n "${BASE_URL}" ]] || { usage >&2; die "--engine, --model-id and --url are required"; }
[[ "${ENGINE}" =~ ^[a-zA-Z0-9._-]+$ ]] || die "engine label must be [a-zA-Z0-9._-]: ${ENGINE}"

require_command pi
require_command jq
require_command python3
ensure_results_dir

OUT="$(unique_path "${RESULTS_DIR}/pi-long-${MODEL}-${ENGINE}-$(timestamp)")"
AGENT_DIR="${OUT}/pi-agent"
WORKSPACE="${OUT}/workspace"
mkdir -p "${AGENT_DIR}" "${WORKSPACE}/src"

PROXY_PID=""
cleanup() { [[ -z "${PROXY_PID}" ]] || kill "${PROXY_PID}" 2>/dev/null || true; }
trap cleanup EXIT
PI_BASE_URL="${BASE_URL}"
if ((TIMING)); then
    ORIGIN="$(sed -E 's#^(https?://[^/]+).*#\1#' <<<"${BASE_URL}")"
    PREFIX="${BASE_URL#"${ORIGIN}"}"
    python3 "${SCRIPT_DIR}/timing-proxy.py" --upstream "${ORIGIN}" --out "${OUT}/timing.jsonl" \
        --port-file "${OUT}/proxy.port" 2>"${OUT}/proxy.log" &
    PROXY_PID=$!
    for _ in $(seq 1 50); do [[ -s "${OUT}/proxy.port" ]] && break; sleep 0.1; done
    [[ -s "${OUT}/proxy.port" ]] || die "timing proxy did not start; see ${OUT}/proxy.log"
    PI_BASE_URL="http://127.0.0.1:$(<"${OUT}/proxy.port")${PREFIX}"
fi

jq -n --arg engine "${ENGINE}" --arg url "${PI_BASE_URL}" --arg model "${MODEL}" --argjson ctx "${CONTEXT_WINDOW}" \
    '{providers:{($engine):{baseUrl:$url,api:"openai-completions",apiKey:"local",
      compat:{supportsDeveloperRole:false,supportsStore:false,maxTokensField:"max_tokens"},
      models:[{id:$model,name:$model,reasoning:true,input:["text"],contextWindow:$ctx,maxTokens:$ctx}]}}}' \
    >"${AGENT_DIR}/models.json"
printf '{}\n' >"${AGENT_DIR}/settings.json"

# Deterministic repo. Facts sit at 5%, 50% and 95% of the module list.
python3 -I - "${WORKSPACE}" "${MODULES}" <<'PY'
import json, random, sys
ws, n = sys.argv[1], int(sys.argv[2])
rng = random.Random(20261101)
facts = {"rate_limit": 137, "api_version": "v7.3.2", "region": "eu-north-4"}
plant = {max(1, n * 5 // 100): ("RATE_LIMIT_PER_MIN = 137", "rate_limit"),
         n // 2: ('API_VERSION = "v7.3.2"', "api_version"),
         n - max(1, n * 5 // 100): ('DEFAULT_REGION = "eu-north-4"', "region")}
words = ["ledger", "shipment", "invoice", "carrier", "manifest", "pallet", "dock", "route", "tariff", "audit", "depot", "batch"]
for i in range(1, n + 1):
    name = f"mod_{i:03d}"
    lines = [f'"""{name}: helpers for {rng.choice(words)} {rng.choice(words)} processing."""', ""]
    if i in plant:
        lines += [f"# configuration shared with the gateway", plant[i][0], ""]
    for j in range(1, 19):
        a, b, c = rng.choice(words), rng.choice(words), rng.randint(3, 97)
        lines += [
            f"def {a}_{b}_{i}_{j}(items, factor={c}):",
            f'    """Return the {a} total for {b} items, scaled by factor.',
            "",
            f"    Items are (quantity, weight) pairs; the result is rounded to two places and",
            f"    never negative. This is variant {j} of the {name} family.",
            '    """',
            "    total = 0.0",
            "    for quantity, weight in items:",
            f"        total += quantity * weight / {c}",
            "    return round(max(total * factor, 0.0), 2)",
            "",
        ]
    open(f"{ws}/src/{name}.py", "w").write("\n".join(lines))
json.dump(facts, open(f"{ws}/.expected.json", "w"))
open(f"{ws}/README.md", "w").write(f"# Gateway helpers\n\n{n} modules under src/ (mod_001.py ... mod_{n:03d}.py).\n")
PY
CHARS="$(cat "${WORKSPACE}"/src/*.py | wc -c)"
log "pi-long: ${MODULES} modules, ${CHARS} chars (about $((CHARS / 4)) tokens at 4 chars/token)"

PROMPT="This repo has ${MODULES} Python modules in src/ (mod_001.py to mod_$(printf '%03d' "${MODULES}").py). Read EVERY file in src/ in order, one read call per file, using the read tool only (do not use grep, cat or other shell commands to read them). Three of the modules define these constants: RATE_LIMIT_PER_MIN, API_VERSION and DEFAULT_REGION. After you have read all the files, create report.py in the current directory that defines facts() returning a dict with the keys rate_limit, api_version and region holding exactly those three constants' values. Do not guess; use what the files say."

started="$(epoch_ms)"
set +e
(cd "${WORKSPACE}" && PI_CODING_AGENT_DIR="${AGENT_DIR}" timeout --kill-after=15 "${TIMEOUT_S}" \
    pi --offline --provider "${ENGINE}" --model "${MODEL}" --thinking "${THINKING}" \
    --mode json -p --no-session --no-extensions --no-skills --no-context-files --no-mcp \
    --no-themes --no-prompt-templates "${PROMPT}" \
    </dev/null >"${OUT}/events.jsonl" 2>"${OUT}/pi-stderr.txt")
rc=$?
set -e
elapsed_ms=$(( $(epoch_ms) - started ))
timed_out=false
[[ ${rc} -ne 124 && ${rc} -ne 137 ]] || timed_out=true

TIMING_JSON=null
if ((TIMING)) && [[ -s "${OUT}/timing.jsonl" ]]; then
    cleanup; PROXY_PID=""
    TIMING_JSON="$(python3 -I - "${OUT}/timing.jsonl" <<'PY'
import json, sys
rows = []
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get("ttft_s") is not None and r.get("status") == 200:
        rows.append(r)
new = lambda r: (r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0)
pre = [r for r in rows if new(r) >= 256]
dec = [r for r in rows if (r.get("completion_tokens") or r.get("chunks") or 0) >= 32 and r.get("decode_s")]
pt, ps = sum(new(r) for r in pre), sum(r["ttft_s"] for r in pre)
dt = sum((r.get("completion_tokens") or r["chunks"]) - 1 for r in dec); ds = sum(r["decode_s"] for r in dec)
print(json.dumps({"requests": len(rows), "peak_prompt_tokens": max([r.get("prompt_tokens") or 0 for r in rows], default=0),
    "cached_tokens": sum(r.get("cached_tokens") or 0 for r in rows), "prefill_requests": len(pre), "prefill_tokens": pt,
    "prefill_s": round(ps, 1), "prefill_tps": round(pt / ps, 1) if ps else None, "decode_requests": len(dec),
    "decode_tokens": dt, "decode_s": round(ds, 1), "decode_tps": round(dt / ds, 1) if ds else None}))
PY
)"
fi

# Score: import report.py in a fresh interpreter and compare with the planted values.
FACTS_OK=0
FACTS_JSON='{}'
if [[ -f "${WORKSPACE}/report.py" ]]; then
    FACTS_JSON="$(cd "${WORKSPACE}" && timeout 30 python3 -c 'import json, report; print(json.dumps(report.facts()))' 2>"${OUT}/score-stderr.txt" || printf '{}')"
    FACTS_OK="$(jq -n --argjson got "${FACTS_JSON}" --slurpfile want "${WORKSPACE}/.expected.json" \
        '[$want[0] | to_entries[] | select($got[.key] == .value)] | length' 2>/dev/null || printf 0)"
fi

jq -s --arg model_id "${MODEL}" --arg engine "${ENGINE}" --arg engine_version "${ENGINE_VERSION}" \
    --arg run_at "$(iso_timestamp)" --arg url "${BASE_URL}" --arg thinking "${THINKING}" \
    --argjson ctx "${CONTEXT_WINDOW}" --argjson modules "${MODULES}" --argjson chars "${CHARS}" \
    --argjson timeout_s "${TIMEOUT_S}" --argjson timed_out "${timed_out}" --argjson rc "${rc}" \
    --argjson elapsed_ms "${elapsed_ms}" --argjson facts_ok "${FACTS_OK:-0}" --argjson got "${FACTS_JSON}" --argjson timing "${TIMING_JSON}" '
    [.[] | select(.type == "message_end") | .message] as $m
    | [$m[] | select(.role == "assistant")] as $a
    | {model_id: $model_id, engine: $engine, engine_version: $engine_version, harness: "pi --mode json",
       scenario: "pi-long-context-v1", run_at: $run_at, base_url: $url, thinking: $thinking, context_window: $ctx,
       modules: $modules, repo_chars: $chars, session_timeout_s: $timeout_s,
       facts_correct: $facts_ok, facts_total: 3, passed: ($facts_ok == 3), facts_returned: $got,
       timed_out: $timed_out, exit_code: $rc, elapsed_s: ($elapsed_ms / 1000 | floor),
       assistant_turns: ($a | length),
       tool_calls: ([$a[] | .content[]? | select(.type == "toolCall")] | length),
       tool_errors: ([$m[] | select(.role == "toolResult" and (.isError // false))] | length),
       error_turns: ([$a[] | select(.stopReason == "error")] | length),
       peak_context_tokens: ([$a[] | ((.usage.input // 0) + (.usage.cacheRead // 0))] | max // 0),
       input_tokens: ([$a[] | .usage.input // 0] | add // 0),
       cache_read_tokens: ([$a[] | .usage.cacheRead // 0] | add // 0),
       output_tokens: ([$a[] | .usage.output // 0] | add // 0),
       final_stop_reason: ($a | last | .stopReason // ""), timing: $timing}' \
    "${OUT}/events.jsonl" >"${OUT}/summary.json" 2>/dev/null || \
    jq -n --arg model_id "${MODEL}" --arg engine "${ENGINE}" --argjson rc "${rc}" --argjson timed_out "${timed_out}" \
        '{model_id:$model_id,engine:$engine,scenario:"pi-long-context-v1",passed:false,timed_out:$timed_out,exit_code:$rc,error:"no parsable pi events"}' >"${OUT}/summary.json"

log "Pi long-context session saved: ${OUT}/summary.json"
jq '{model_id,engine,passed,facts_correct,timed_out,elapsed_s,assistant_turns,tool_calls,peak_context_tokens,cache_read_tokens,input_tokens,timing}' "${OUT}/summary.json"
