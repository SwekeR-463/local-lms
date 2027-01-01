import json

from plan import plan_clips
from probe import probe


def build_clip_manifest(videos, clip_len, stride, out_path):
    """Write a JSONL manifest of clips for every video and return a summary."""
    rows = []
    for video in sorted(videos, key=lambda v: v["path"]):
        info = probe(video)
        for i, (start, end) in enumerate(plan_clips(info["duration"], clip_len, stride)):
            rows.append({
                "source": video["path"],
                "clip_index": i + 1,
                "start": start,
                "end": end,
                "start_frame": int(start * info["fps"]),
                "end_frame": int(end * info["fps"]),
            })
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return len(rows)
