import json
import tempfile
import os
from pipeline import build_clip_manifest

videos = [{"path": "b.mp4", "duration": 4.0, "fps": 30.0}, {"path": "a.mp4", "duration": 2.0, "fps": 30.0}]
out = os.path.join(tempfile.mkdtemp(), "m.jsonl")
build_clip_manifest(videos, 2.0, 2.0, out)
rows = [json.loads(line) for line in open(out)]
assert [r["source"] for r in rows] == ["a.mp4", "b.mp4", "b.mp4"]
assert all({"source", "clip_index", "start", "end", "start_frame", "end_frame"} <= set(r) for r in rows)
print("visible checks pass")
