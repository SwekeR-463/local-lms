import json
import os
import tempfile
def build_manifest(records, out_path, min_chars=10):
    stats = {"kept": 0, "dropped_short": 0, "superseded": 0, "dropped_dup_content": 0}
    valid = []
    for r in records:
        if len(r["caption"].strip()) < min_chars:
            stats["dropped_short"] += 1
        else:
            valid.append(r)
    best = {}
    for r in valid:
        if r["path"] in best:
            stats["superseded"] += 1
            if r["attempt"] >= best[r["path"]]["attempt"]:
                best[r["path"]] = r
        else:
            best[r["path"]] = r
    seen, rows = set(), []
    for path in sorted(best):
        r = best[path]
        if r["sha256"] in seen:
            stats["dropped_dup_content"] += 1
            continue
        seen.add(r["sha256"])
        rows.append({"path": path, "caption": r["caption"].strip(), "sha256": r["sha256"]})
    lines = [json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rows]
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(out_path)), prefix=".manifest-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.writelines(lines)
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    stats["kept"] = len(rows)
    return stats
