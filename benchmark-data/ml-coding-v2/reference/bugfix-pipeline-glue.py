import json
from plan import plan_clips
from probe import probe
def build_clip_manifest(videos, clip_len, stride, out_path):
    rows, skipped = [], []
    for video in sorted(videos, key=lambda v: v["path"]):
        info = probe(video)
        clips = plan_clips(info["duration"], clip_len, stride)
        if not clips:
            skipped.append(video["path"])
            continue
        for i, (start, end) in enumerate(clips):
            start_frame, end_frame = int(round(start * info["fps"])), int(round(end * info["fps"]))
            rows.append({"source": video["path"], "clip_index": i, "start": start, "end": end,
                         "start_frame": start_frame, "end_frame": end_frame, "n_frames": end_frame - start_frame})
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return {"clips": len(rows), "skipped_short": skipped}
