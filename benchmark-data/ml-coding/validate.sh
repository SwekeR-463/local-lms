#!/usr/bin/env bash
# Checks the suite itself: every reference solution must pass its scorer, and every starter file (fix tasks)
# or empty stub (write tasks) must fail it. Usage: benchmark-data/ml-coding/validate.sh [python]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${1:-python3}"
bad=0
for dir in "${HERE}"/tasks/*/; do
    id="$(basename "${dir}")"
    file="$(jq -r --arg id "${id}" '.tasks[] | select(.id == $id) | .file' "${HERE}/manifest.json")"
    tmp="$(mktemp -d)"
    cp "${HERE}/reference/${id}.py" "${tmp}/ref.py"
    [[ ! -d "${dir}files" ]] || cp -r "${dir}files/." "${tmp}/"
    cp "${HERE}/reference/${id}.py" "${tmp}/${file}"
    pass_ref=no; fail_start=no
    if (cd "${tmp}" && "${PY}" "${dir}evaluate.py" "${tmp}/${file}") >"${tmp}/ref.out" 2>&1 && grep -q '^ok$' "${tmp}/ref.out"; then pass_ref=yes; fi
    start="${tmp}/start"; mkdir -p "${start}"
    if [[ -d "${dir}files" ]]; then cp -r "${dir}files/." "${start}/"; else : >"${start}/${file}"; fi
    if ! (cd "${start}" && "${PY}" "${dir}evaluate.py" "${start}/${file}") >"${tmp}/start.out" 2>&1; then fail_start=yes; fi
    printf '%-22s reference-passes=%-3s starter-fails=%-3s\n' "${id}" "${pass_ref}" "${fail_start}"
    [[ "${pass_ref}" == yes && "${fail_start}" == yes ]] || { bad=1; echo "  --- reference output:"; tail -3 "${tmp}/ref.out"; echo "  --- starter output:"; tail -2 "${tmp}/start.out"; }
    rm -rf "${tmp}"
done
exit ${bad}
