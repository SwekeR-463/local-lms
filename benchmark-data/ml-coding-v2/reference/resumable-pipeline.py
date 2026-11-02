import json
import os
import tempfile
def _done(path):
    try:
        with open(path) as fh:
            data = json.load(fh)
        return isinstance(data, dict) and "id" in data and "result" in data
    except (OSError, ValueError):
        return False
def process_all(items, work_fn, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    done = skipped = failed = 0
    for item_id in items:
        path = os.path.join(out_dir, f"{item_id}.json")
        if _done(path):
            skipped += 1
            continue
        try:
            result = work_fn(item_id)
        except Exception as exc:
            with open(os.path.join(out_dir, "errors.jsonl"), "a") as fh:
                fh.write(json.dumps({"id": item_id, "error": repr(exc)}) + "\n")
            failed += 1
            continue
        fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".tmp-")
        with os.fdopen(fd, "w") as fh:
            json.dump({"id": item_id, "result": result}, fh)
        os.replace(tmp, path)
        done += 1
    return {"done": done, "skipped": skipped, "failed": failed}
