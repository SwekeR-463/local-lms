#!/usr/bin/env bash
# Engine-agnostic prefill/decode benchmark. Talks to any OpenAI-compatible
# server (llama-server, Strata, PolyStrata, UnbiasedStrata, ...) and measures
# every engine the same way from the client side: time to first streamed token
# gives prefill tok/s, the stream after it gives decode tok/s. It never starts
# or stops an engine; launch the engine yourself and point --url at it.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lib/common.sh"

usage() {
    cat <<'EOF'
Usage: scripts/benchmark-engines.sh --engine NAME --model-id ID [options]

  --engine NAME          label recorded in the result (llama.cpp, strata, polystrata, ...)
  --model-id ID          model ID, sent as "model" and recorded in the result
  --engine-version STR   commit or release of the engine under test (recorded)
  --url URL              OpenAI base URL (default http://HOST:PORT/v1)
  --prompt-tokens LIST   comma list of prompt sizes (default 4096,16384)
  --decode-tokens N      tokens to generate per run (default 2048, a realistic agent turn)
  --runs N               runs per size; median reported (default 3)
  --long-runs N          runs for sizes >= 65536 (default 1)
  --corpus MODE          prompt text: diverse (real Python stdlib source, default) or filler (one repeated
                         sentence; unrealistically cache-friendly for MoE engines, kept to quantify the bias)
  --timeout SECONDS      per-request read timeout (default 7200)
  --api-key KEY          bearer token if the server wants one
EOF
}

ENGINE="" MODEL="" ENGINE_VERSION="" BASE_URL=""
CORPUS=diverse SIZES="4096,16384" DECODE_TOKENS=2048 RUNS=3 LONG_RUNS=1 TIMEOUT_S=7200 API_KEY=""
while (($#)); do
    case "$1" in
        --engine) shift; ENGINE="${1:?missing value}" ;;
        --model-id) shift; MODEL="${1:?missing value}" ;;
        --engine-version) shift; ENGINE_VERSION="${1:?missing value}" ;;
        --url) shift; BASE_URL="${1:?missing value}" ;;
        --prompt-tokens) shift; SIZES="${1:?missing value}" ;;
        --decode-tokens) shift; DECODE_TOKENS="${1:?missing value}" ;;
        --runs) shift; RUNS="${1:?missing value}" ;;
        --long-runs) shift; LONG_RUNS="${1:?missing value}" ;;
        --corpus) shift; CORPUS="${1:?missing value}" ;;
        --timeout) shift; TIMEOUT_S="${1:?missing value}" ;;
        --api-key) shift; API_KEY="${1:?missing value}" ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
    shift
done
[[ -n "${ENGINE}" && -n "${MODEL}" ]] || { usage >&2; die "--engine and --model-id are required"; }
BASE_URL="${BASE_URL:-http://${HOST}:${PORT}/v1}"

require_command python3
require_command jq
ensure_results_dir

if is_macos; then
    HARDWARE="$(sysctl -n machdep.cpu.brand_string); $(human_bytes "$(sysctl -n hw.memsize)") unified memory"
else
    HARDWARE="$(lscpu 2>/dev/null | awk -F: '/Model name/ {gsub(/^ +/,"",$2); print $2; exit}')"
    if command -v nvidia-smi >/dev/null; then HARDWARE+="; $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"; fi
fi

OUTPUT="$(unique_path "${RESULTS_DIR}/engine-bench-${MODEL}-${ENGINE}-$(timestamp).json")"

python3 -I - "${BASE_URL}" "${MODEL}" "${ENGINE}" "${ENGINE_VERSION}" "${SIZES}" "${DECODE_TOKENS}" \
    "${RUNS}" "${LONG_RUNS}" "${TIMEOUT_S}" "${API_KEY}" "${HARDWARE}" "${OUTPUT}" "$(iso_timestamp)" "${CORPUS}" <<'PY'
import http.client, json, statistics, subprocess, sys, time, urllib.parse, uuid

(base, model, engine, engine_version, sizes, decode_tokens, runs, long_runs, timeout_s,
 api_key, hardware, output, run_at, corpus_mode) = sys.argv[1:15]
assert corpus_mode in ("diverse", "filler"), corpus_mode
sizes = [int(s) for s in sizes.split(",") if s]
decode_tokens, runs, long_runs, timeout_s = int(decode_tokens), int(runs), int(long_runs), float(timeout_s)
u = urllib.parse.urlparse(base)
conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = "Bearer " + api_key


def post_json(path, body, timeout=60):
    c = conn_cls(u.hostname, u.port, timeout=timeout)
    try:
        c.request("POST", path, json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def count_tokens(text):
    """Server-side token count via /tokenize when the engine has it, else None."""
    root = f"{u.scheme}://{u.netloc}"
    for path in ("/tokenize", u.path.rstrip("/") + "/tokenize"):
        try:
            status, raw = post_json(path, {"content": text})
            if status == 200:
                return len(json.loads(raw)["tokens"])
        except Exception:
            pass
    return None


FILLER = ("The quick brown fox reviews ledger entry {n}: shipment {m} left warehouse {k} bound for dock {j}, "
          "inspected by clerk {c} under protocol {p}.\n")


import glob, hashlib, itertools, os, sysconfig

_CORPUS = []
_OFF = [0]
_SLICES = itertools.count()


def corpus():
    """Real Python standard-library source, one file after another, in a fixed order (needs no download)."""
    if not _CORPUS:
        d = sysconfig.get_paths()["stdlib"]
        parts = []
        for f in sorted(glob.glob(d + "/*.py")):
            try:
                t = open(f, encoding="utf-8").read()
            except (OSError, UnicodeDecodeError):
                continue
            if len(t) <= 400_000:
                parts.append(f"# ==== {os.path.basename(f)} ====\n{t}\n")
        _CORPUS.append("".join(parts))
    return _CORPUS[0]


def corpus_info():
    if corpus_mode == "filler":
        return {"mode": "filler"}
    text = corpus()
    return {"mode": "diverse", "source": "python stdlib *.py", "python": sys.version.split()[0],
            "chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()}


def make_text(chars):
    if corpus_mode == "filler":
        out, n, size = [], 0, 0
        while size < chars:
            line = FILLER.format(n=n, m=n * 7 % 997, k=n * 13 % 101, j=n * 17 % 89, c=n * 19 % 61, p=n * 23 % 53)
            out.append(line)
            size += len(line)
            n += 1
        return "".join(out)
    text = corpus()
    part = text[_OFF[0]:_OFF[0] + chars]
    return part + text[:chars - len(part)] if len(part) < chars else part


_RATIO = []


def usage_chars_per_token():
    """chars per token from the server's reported usage on a big sample, minus the chat template's fixed overhead."""
    if _RATIO:
        return _RATIO[0]

    def prompt_tokens(text):
        status, raw = post_json(u.path.rstrip("/") + "/chat/completions",
                                {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 1,
                                 "temperature": 0, "stream": False, "cache_prompt": False}, timeout=timeout_s)
        return json.loads(raw)["usage"]["prompt_tokens"] if status == 200 else None

    try:
        big = make_text(40000)
        n_big, n_tiny = prompt_tokens(big), prompt_tokens("x")
        ratio = len(big) / max(1, n_big - (n_tiny or 0))
    except Exception:
        ratio = 4.0
    _RATIO.append(ratio)
    return ratio


def build_prompt(target_tokens):
    """Prompt of about target_tokens, with a fresh nonce so no prefix cache can hit."""
    nonce = uuid.uuid4().hex
    if corpus_mode == "diverse":  # a different slice for every prompt, so no run repeats another's expert usage
        _OFF[0] = (next(_SLICES) * 1_000_003) % len(corpus())

    def assemble(chars):
        if corpus_mode == "filler":
            return (f"Run id {nonce}. Read the ledger below, then write a long, detailed continuation of it.\n\n"
                    + make_text(chars) + "\nNow continue the ledger for as long as you can.")
        return (f"Run id {nonce}. Below is a concatenation of Python standard-library source files.\n\n"
                + make_text(chars)
                + "\n\n---\nReview the code above. Pick the three functions you consider most error-prone, explain why, "
                  "and write improved versions with unit tests.")

    sample = make_text(4000)
    sample_tokens = count_tokens(sample)
    if not sample_tokens:  # engine has no /tokenize: calibrate from the server's own usage.prompt_tokens
        ratio = usage_chars_per_token()
        return assemble(int(target_tokens * ratio)), None
    chars = int(target_tokens * len(sample) / sample_tokens)
    prompt, counted = assemble(chars), None
    for _ in range(3):  # rescale on the full prompt until within 1% of the target
        counted = count_tokens(prompt)
        if counted is None or abs(counted - target_tokens) <= target_tokens * 0.01:
            break
        chars = int(chars * target_tokens / counted)
        prompt = assemble(chars)
    return prompt, counted


def stream_once(prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": decode_tokens,
            "temperature": 0, "seed": 42, "stream": True, "stream_options": {"include_usage": True},
            "cache_prompt": False}
    rec = {"ok": False}
    c = conn_cls(u.hostname, u.port, timeout=timeout_s)
    t0 = time.perf_counter()
    first = last = None
    chunks = 0
    stamps = []
    usage = {}
    try:
        c.request("POST", u.path.rstrip("/") + "/chat/completions", json.dumps(body), headers)
        r = c.getresponse()
        if r.status != 200:
            rec["error"] = f"HTTP {r.status}: {r.read()[:300].decode('utf-8', 'replace')}"
            return rec
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue  # blank lines and ':' keepalive comments
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
                    stamps.append(now)
                if ch.get("finish_reason"):
                    rec["finish_reason"] = ch["finish_reason"]
    except Exception as e:  # timeouts, resets, malformed stream
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    finally:
        c.close()
    if first is None:
        rec["error"] = "no tokens streamed"
        return rec
    completion = usage.get("completion_tokens") or chunks
    rec.update(ok=True, ttft_s=first - t0, decode_s=last - first, completion_tokens=completion,
               completion_source="usage" if usage.get("completion_tokens") else "stream_chunks",
               server_prompt_tokens=usage.get("prompt_tokens"))
    if completion > 1 and last > first:
        rec["decode_tps"] = (completion - 1) / (last - first)
    # Windowed rates. Chunks are scaled to tokens, so engines that emit several tokens per chunk still work.
    if chunks > 1 and completion > 1:
        per = completion / chunks
        def window(lo, hi):  # token positions lo..hi -> tok/s between the stamps that cover them
            i, j = max(0, int(lo / per)), min(chunks - 1, int(hi / per) - 1)
            return (stamps[j] - stamps[i]) and ((j - i) * per) / (stamps[j] - stamps[i]) if j > i else None
        if completion >= 600:
            rec["decode_tps_first512"] = window(0, 512)
        if completion >= 1100:
            rec["decode_tps_last512"] = window(completion - 512, completion)
    return rec


def gpu_state():
    """(vram MiB used, temperature C, SM clock MHz) right after a run; None for what nvidia-smi cannot give."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,clocks.sm",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        vals = [int(x) for x in out.split("\n")[0].replace(" ", "").split(",")]
        return vals[0], vals[1], vals[2]
    except Exception:
        return None, None, None


def vram_mib():
    return gpu_state()[0]


def disk_read_mib():
    """Cumulative system-wide MiB read from block devices (pgpgin); None where /proc/vmstat does not exist."""
    try:
        for line in open("/proc/vmstat"):
            if line.startswith("pgpgin "):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def mem_available_mib():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        return None


def median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


results = []
for size in sizes:
    n_runs = min(runs, long_runs) if size >= 65536 else runs
    entry = {"target_prompt_tokens": size, "runs": []}
    for i in range(n_runs):
        prompt, counted = build_prompt(size)
        slice_offset = _OFF[0] if corpus_mode == "diverse" else None
        print(f"[{engine}] prompt~{size} run {i + 1}/{n_runs} ...", file=sys.stderr, flush=True)
        disk0 = disk_read_mib()
        rec = stream_once(prompt)
        disk1 = disk_read_mib()
        rec["disk_read_mib"] = round(disk1 - disk0) if disk0 is not None and disk1 is not None else None
        ptoks = rec.get("server_prompt_tokens") or counted
        rec["prompt_tokens"] = ptoks
        rec["slice_offset"] = slice_offset
        rec["prompt_tokens_source"] = "usage" if rec.get("server_prompt_tokens") else ("tokenize" if counted else "unknown")
        if rec["ok"] and ptoks:
            rec["prefill_tps"] = ptoks / rec["ttft_s"]
        rec["vram_used_mib"], rec["gpu_temp_c"], rec["gpu_clock_mhz"] = gpu_state()
        rec["mem_available_mib"] = mem_available_mib()
        for k in ("ttft_s", "decode_s", "decode_tps", "decode_tps_first512", "decode_tps_last512", "prefill_tps"):
            if rec.get(k) is not None:
                rec[k] = round(rec[k], 3)
        entry["runs"].append(rec)
        print(f"    -> {json.dumps({k: rec.get(k) for k in ('ok', 'prompt_tokens', 'ttft_s', 'prefill_tps', 'decode_tps', 'decode_tps_first512', 'decode_tps_last512', 'completion_tokens', 'error')})}",
              file=sys.stderr, flush=True)
        if not rec["ok"]:
            break  # a failed size is reported as failed; do not burn hours retrying it
    ok = [r for r in entry["runs"] if r["ok"]]
    entry.update(runs_ok=len(ok), runs_attempted=len(entry["runs"]),
                 prompt_tokens=median([r.get("prompt_tokens") for r in ok]),
                 ttft_s_median=median([r["ttft_s"] for r in ok]),
                 prefill_tps_median=median([r.get("prefill_tps") for r in ok]),
                 decode_tps_median=median([r.get("decode_tps") for r in ok]),
                 decode_tps_first512_median=median([r.get("decode_tps_first512") for r in ok]),
                 decode_tps_last512_median=median([r.get("decode_tps_last512") for r in ok]),
                 errors=[r["error"] for r in entry["runs"] if not r["ok"]])
    results.append(entry)

doc = {"corpus": corpus_info(), "model_id": model, "engine": engine, "engine_version": engine_version, "base_url": base,
       "hardware": hardware, "run_at": run_at, "decode_tokens": decode_tokens, "sampling": {"temperature": 0, "seed": 42},
       "method": "client-side streaming; prefill_tps = prompt_tokens / time-to-first-token (cold, nonce-prefixed prompt, "
                 "cache_prompt=false); decode_tps = (completion_tokens - 1) / (last token - first token); "
                 "first512/last512 are the rates over the first and last 512 generated tokens",
       "sizes": results}
json.dump(doc, open(output, "w"), indent=2)
print(output)
PY

log "Engine benchmark saved: ${OUTPUT}"
jq -r '.sizes[] | "\(.target_prompt_tokens)\tprefill \(.prefill_tps_median) tok/s\tdecode \(.decode_tps_median) tok/s\tok \(.runs_ok)/\(.runs_attempted)"' "${OUTPUT}"
