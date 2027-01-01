#!/usr/bin/env bash
# Run a coding suite through the pi coding-agent harness against any OpenAI-compatible
# server. Every task is an independent pi session (a fresh "subagent": new process, empty
# context, its own workspace); the agent writes or fixes a file there and the task's own
# evaluate.py scores it. There is no output-token cap (maxTokens = the whole context
# window); the only stop-loss is a wall-clock timeout per task, and a timeout counts as a
# failure. Pi runs against an isolated config dir so personal packages never leak in.
# By default a timing proxy sits between pi and the engine and records, per request, the
# time to first token, token counts and cached tokens, so prefill and decode speed are
# measured identically for every engine while the real agent traffic runs.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/common.sh"

usage() {
    cat <<'EOF'
Usage: scripts/benchmark-pi.sh --engine NAME --model-id ID --url URL [options]

  --engine NAME          provider/label recorded in the result (llama.cpp, strata, ...)
  --model-id ID          model ID the server serves; recorded in the result
  --url URL              OpenAI base URL, e.g. http://127.0.0.1:8000/v1
  --engine-version STR   engine commit or release (recorded)
  --suite NAME           suite under benchmark-data/ (default short-python; also ml-coding)
  --python PATH          interpreter for scoring and for the agent's shell (default python3)
  --context-window N     window the server runs with (default 131072)
  --max-tokens N         output cap sent as max_tokens (default: the whole window = no cap)
  --thinking LEVEL       pi thinking level (default medium); the same for every engine
  --timeout SECONDS      wall-clock stop-loss per task (default 1800)
  --tasks LIST           comma-separated task IDs (default: the whole suite)
  --no-timing            do not put the timing proxy between pi and the engine
EOF
}

ENGINE="" MODEL="" BASE_URL="" ENGINE_VERSION="" SUITE=short-python PYBIN=python3
CONTEXT_WINDOW=131072 MAX_TOKENS="" THINKING=medium TIMEOUT_S=1800 TASKS="" TIMING=1
while (($#)); do
    case "$1" in
        --engine) shift; ENGINE="${1:?missing value}" ;;
        --model-id) shift; MODEL="${1:?missing value}" ;;
        --url) shift; BASE_URL="${1:?missing value}" ;;
        --engine-version) shift; ENGINE_VERSION="${1:?missing value}" ;;
        --suite) shift; SUITE="${1:?missing value}" ;;
        --python) shift; PYBIN="${1:?missing value}" ;;
        --context-window) shift; CONTEXT_WINDOW="${1:?missing value}" ;;
        --max-tokens) shift; MAX_TOKENS="${1:?missing value}" ;;
        --thinking) shift; THINKING="${1:?missing value}" ;;
        --timeout) shift; TIMEOUT_S="${1:?missing value}" ;;
        --tasks) shift; TASKS="${1:?missing value}" ;;
        --no-timing) TIMING=0 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
    shift
done
[[ -n "${ENGINE}" && -n "${MODEL}" && -n "${BASE_URL}" ]] || { usage >&2; die "--engine, --model-id and --url are required"; }
MAX_TOKENS="${MAX_TOKENS:-${CONTEXT_WINDOW}}"
[[ "${ENGINE}" =~ ^[a-zA-Z0-9._-]+$ ]] || die "engine label must be [a-zA-Z0-9._-]: ${ENGINE}"
[[ "${SUITE}" =~ ^[a-zA-Z0-9._-]+$ ]] || die "suite name must be [a-zA-Z0-9._-]: ${SUITE}"

require_command pi
require_command jq
require_command python3
PYBIN="$(command -v "${PYBIN}")" || die "python interpreter not found: ${PYBIN}"
ensure_results_dir

SUITE_DIR="${PROJECT_DIR}/benchmark-data/${SUITE}"
[[ -f "${SUITE_DIR}/manifest.json" ]] || die "no such suite: ${SUITE_DIR}"
SUITE_ID="$(jq -r .suite_id "${SUITE_DIR}/manifest.json")"
ENV_NOTE="$(jq -r '.environment // empty' "${SUITE_DIR}/manifest.json")"
OUT="$(unique_path "${RESULTS_DIR}/pi-${SUITE}-${MODEL}-${ENGINE}-$(timestamp)")"
AGENT_DIR="${OUT}/pi-agent"
mkdir -p "${AGENT_DIR}"

PROXY_PID=""
cleanup() { [[ -z "${PROXY_PID}" ]] || kill "${PROXY_PID}" 2>/dev/null || true; }
trap cleanup EXIT

PI_BASE_URL="${BASE_URL}"
if ((TIMING)); then
    # origin = scheme://host:port ; the path prefix (e.g. /v1) is kept so the proxy forwards paths unchanged
    ORIGIN="$(sed -E 's#^(https?://[^/]+).*#\1#' <<<"${BASE_URL}")"
    PREFIX="${BASE_URL#"${ORIGIN}"}"
    python3 "${SCRIPT_DIR}/timing-proxy.py" --upstream "${ORIGIN}" --out "${OUT}/timing.jsonl" \
        --port-file "${OUT}/proxy.port" 2>"${OUT}/proxy.log" &
    PROXY_PID=$!
    for _ in $(seq 1 50); do [[ -s "${OUT}/proxy.port" ]] && break; sleep 0.1; done
    [[ -s "${OUT}/proxy.port" ]] || die "timing proxy did not start; see ${OUT}/proxy.log"
    PI_BASE_URL="http://127.0.0.1:$(<"${OUT}/proxy.port")${PREFIX}"
fi

jq -n --arg engine "${ENGINE}" --arg url "${PI_BASE_URL}" --arg model "${MODEL}" \
    --argjson ctx "${CONTEXT_WINDOW}" --argjson max "${MAX_TOKENS}" \
    '{providers:{($engine):{baseUrl:$url,api:"openai-completions",apiKey:"local",
      compat:{supportsDeveloperRole:false,supportsStore:false,maxTokensField:"max_tokens"},
      models:[{id:$model,name:$model,reasoning:true,input:["text"],contextWindow:$ctx,maxTokens:$max}]}}}' \
    >"${AGENT_DIR}/models.json"
printf '{}\n' >"${AGENT_DIR}/settings.json"

# Make the agent's `python`/`python3` the scoring interpreter, so its own test runs see the same libraries. Wrapper
# scripts in a private directory (not the interpreter's own directory, which could shadow node or other tools on PATH).
SHIM="${OUT}/shim"
mkdir -p "${SHIM}"
for name in python python3; do
    printf '#!/bin/sh\nexec "%s" "$@"\n' "${PYBIN}" >"${SHIM}/${name}"
    chmod +x "${SHIM}/${name}"
done

# Per-task timing from the proxy log: tasks run one at a time, so a task owns the requests between its start and end.
timing_json() {  # timing_json START_EPOCH END_EPOCH
    [[ -s "${OUT}/timing.jsonl" ]] || { printf 'null'; return; }
    python3 -I - "${OUT}/timing.jsonl" "$1" "$2" <<'PY'
import json, sys
path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
rows = []
for line in open(path):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if t0 <= r.get("t_start", 0) <= t1 and r.get("ttft_s") is not None and r.get("status") == 200:
        rows.append(r)
def new_tokens(r):
    return (r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0)
pre = [r for r in rows if new_tokens(r) >= 256]
dec = [r for r in rows if (r.get("completion_tokens") or r.get("chunks") or 0) >= 32 and r.get("decode_s")]
pt, ps = sum(new_tokens(r) for r in pre), sum(r["ttft_s"] for r in pre)
dt = sum((r.get("completion_tokens") or r["chunks"]) - 1 for r in dec)
ds = sum(r["decode_s"] for r in dec)
print(json.dumps({
    "requests": len(rows),
    "peak_prompt_tokens": max([r.get("prompt_tokens") or 0 for r in rows], default=0),
    "cached_tokens": sum(r.get("cached_tokens") or 0 for r in rows),
    "prefill_requests": len(pre), "prefill_tokens": pt, "prefill_s": round(ps, 3),
    "prefill_tps": round(pt / ps, 1) if ps else None,
    "decode_requests": len(dec), "decode_tokens": dt, "decode_s": round(ds, 3),
    "decode_tps": round(dt / ds, 1) if ds else None}))
PY
}

if [[ -n "${TASKS}" ]]; then
    TASK_LINES="$(jq -r --arg ids "${TASKS}" '($ids | split(",")) as $w | .tasks[] | select(.id as $i | $w | index($i)) | [.id, (.file // "solution.py"), (.kind // "write")] | @tsv' "${SUITE_DIR}/manifest.json")"
else
    TASK_LINES="$(jq -r '.tasks[] | [.id, (.file // "solution.py"), (.kind // "write")] | @tsv' "${SUITE_DIR}/manifest.json")"
fi
[[ -n "${TASK_LINES}" ]] || die "no tasks selected"

OUTCOMES="${OUT}/tasks.jsonl"
: >"${OUTCOMES}"
while IFS=$'\t' read -r task file kind; do
    [[ -d "${SUITE_DIR}/tasks/${task}" ]] || die "unknown task: ${task}"
    task_dir="${OUT}/${task}"
    workspace="${task_dir}/workspace"
    mkdir -p "${workspace}"
    [[ ! -d "${SUITE_DIR}/tasks/${task}/files" ]] || cp -r "${SUITE_DIR}/tasks/${task}/files/." "${workspace}/"
    prompt="$(cat "${SUITE_DIR}/tasks/${task}/prompt.txt")"
    [[ -z "${ENV_NOTE}" ]] || prompt+="

Environment: ${ENV_NOTE}."
    if [[ "${kind}" == fix ]]; then
        prompt+="

Make your fix in \`${file}\` in the current directory (edit it in place). You may run code to test it."
    else
        prompt+="

Write the complete final solution to \`${file}\` in the current directory. You may run it to test it."
    fi

    log "pi: ${task} on ${ENGINE} (timeout ${TIMEOUT_S}s, no output cap)"
    started="$(epoch_ms)"
    t_start="$(date +%s.%N)"
    set +e
    (cd "${workspace}" && PATH="${SHIM}:${PATH}" PI_CODING_AGENT_DIR="${AGENT_DIR}" timeout --kill-after=15 "${TIMEOUT_S}" \
        pi --offline --provider "${ENGINE}" --model "${MODEL}" --thinking "${THINKING}" \
        --mode json -p --no-session --no-extensions --no-skills --no-context-files --no-mcp \
        --no-themes --no-prompt-templates "${prompt}" \
        </dev/null >"${task_dir}/events.jsonl" 2>"${task_dir}/pi-stderr.txt")  # pi reads stdin; do not let it eat the task list
    rc=$?
    set -e
    t_end="$(date +%s.%N)"
    elapsed_ms=$(( $(epoch_ms) - started ))
    timed_out=false
    [[ ${rc} -ne 124 && ${rc} -ne 137 ]] || timed_out=true

    wrote_file=false passed=false modified=false
    if [[ -f "${workspace}/${file}" ]]; then
        wrote_file=true
        if [[ -f "${SUITE_DIR}/tasks/${task}/files/${file}" ]]; then
            cmp -s "${workspace}/${file}" "${SUITE_DIR}/tasks/${task}/files/${file}" || modified=true
        else
            modified=true
        fi
        if (cd "${workspace}" && timeout 300 "${PYBIN}" "${SUITE_DIR}/tasks/${task}/evaluate.py" "${workspace}/${file}") >"${task_dir}/evaluation.log" 2>&1; then
            passed=true
        fi
    else
        printf '%s was not written\n' "${file}" >"${task_dir}/evaluation.log"
    fi
    timing="$(timing_json "${t_start}" "${t_end}")"

    # Event stream -> metrics. message_end events are written as they happen, so a timed-out run still has them.
    jq -s --arg task "${task}" --argjson passed "${passed}" --argjson wrote "${wrote_file}" --argjson modified "${modified}" \
        --argjson timed_out "${timed_out}" --argjson rc "${rc}" --argjson elapsed_ms "${elapsed_ms}" --argjson timing "${timing}" '
        [.[] | select(.type == "message_end") | .message] as $m
        | [$m[] | select(.role == "assistant")] as $a
        | {task: $task, passed: $passed, wrote_solution: $wrote, modified: $modified, timed_out: $timed_out, exit_code: $rc,
           elapsed_s: ($elapsed_ms / 1000 | floor),
           assistant_turns: ($a | length),
           tool_calls: ([$a[] | .content[]? | select(.type == "toolCall")] | length),
           tool_errors: ([$m[] | select(.role == "toolResult" and (.isError // false))] | length),
           input_tokens: ([$a[] | .usage.input // 0] | add // 0),
           output_tokens: ([$a[] | .usage.output // 0] | add // 0),
           final_stop_reason: ($a | last | .stopReason // ""),
           timing: $timing}' \
        "${task_dir}/events.jsonl" >>"${OUTCOMES}" 2>/dev/null || \
        jq -n --arg task "${task}" --argjson elapsed_ms "${elapsed_ms}" --argjson rc "${rc}" --argjson timed_out "${timed_out}" \
            '{task:$task,passed:false,wrote_solution:false,timed_out:$timed_out,exit_code:$rc,elapsed_s:($elapsed_ms/1000|floor),error:"no parsable pi events"}' >>"${OUTCOMES}"
    log "${task}: passed=${passed} timed_out=${timed_out} elapsed=$((elapsed_ms / 1000))s"
done <<<"${TASK_LINES}"

cleanup
PROXY_PID=""
ALL_TIMING="null"
if ((TIMING)) && [[ -s "${OUT}/timing.jsonl" ]]; then ALL_TIMING="$(timing_json 0 99999999999)"; fi

SUMMARY="${OUT}/summary.json"
jq -s --arg model_id "${MODEL}" --arg engine "${ENGINE}" --arg engine_version "${ENGINE_VERSION}" \
    --arg suite_id "${SUITE_ID}" --arg run_at "$(iso_timestamp)" --arg python "${PYBIN}" \
    --arg thinking "${THINKING}" --arg url "${BASE_URL}" --argjson ctx "${CONTEXT_WINDOW}" \
    --argjson max_tokens "${MAX_TOKENS}" --argjson timeout_s "${TIMEOUT_S}" --argjson timing "${ALL_TIMING}" \
    '{model_id:$model_id,engine:$engine,engine_version:$engine_version,harness:"pi --mode json",suite_id:$suite_id,
      run_at:$run_at,base_url:$url,python:$python,thinking:$thinking,context_window:$ctx,max_tokens:$max_tokens,
      task_timeout_s:$timeout_s,total:length,passed:(map(select(.passed))|length),
      timed_out:(map(select(.timed_out))|length),timing:$timing,tasks:.}' "${OUTCOMES}" >"${SUMMARY}"
log "Pi ${SUITE} benchmark saved: ${SUMMARY}"
jq '{model_id,engine,suite_id,passed,total,timed_out,timing}' "${SUMMARY}"
