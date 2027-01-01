import json
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np

class VideoError(Exception):
    pass

def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise VideoError(str(e))

def probe(path):
    r = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
              "stream=width,height,r_frame_rate,duration:format=duration", "-of", "json", str(path)])
    if r.returncode != 0:
        raise VideoError(r.stderr.decode(errors="replace")[:200])
    data = json.loads(r.stdout or b"{}")
    streams = data.get("streams") or []
    if not streams:
        raise VideoError("no video stream")
    s = streams[0]
    try:
        num, den = s["r_frame_rate"].split("/")
        duration = float(s.get("duration") or data["format"]["duration"])
        return {"duration": duration, "fps": float(num) / float(den), "width": int(s["width"]), "height": int(s["height"])}
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise VideoError(f"unreadable stream info: {e}")

def plan_clips(duration, clip_s, stride_s):
    clips, i = [], 0
    while i * stride_s + clip_s <= duration + 1e-6:
        clips.append((round(i * stride_s, 6), round(i * stride_s + clip_s, 6)))
        i += 1
    return clips

def extract_clip(path, start, clip_s, fps, size):
    n = int(np.floor(clip_s * fps + 0.5))
    r = _run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-vf", f"fps={fps},scale={size}:{size}",
              "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frame = size * size * 3
    if r.returncode != 0 or len(r.stdout) < n * frame:
        raise VideoError("could not decode the whole clip")
    return np.frombuffer(r.stdout[:n * frame], np.uint8).reshape(n, size, size, 3).transpose(3, 0, 1, 2).copy()

def _atomic_write(path, write):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            write(fh)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

def run(input_dir, output_dir, clip_s=2.0, stride_s=2.0, fps=8, size=64, overwrite=False):
    inp, out = Path(input_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"videos": 0, "clips_written": 0, "skipped_existing": 0, "too_short": [], "failed": []}
    rows = []
    for video in sorted(inp.rglob("*.mp4"), key=lambda p: p.relative_to(inp).as_posix()):
        rel = video.relative_to(inp).as_posix()
        try:
            clips = plan_clips(probe(video)["duration"], clip_s, stride_s)
            if not clips:
                summary["too_short"].append(rel)
                continue
            video_rows, written, skipped = [], 0, 0
            target = out / video.relative_to(inp).with_suffix("")
            target.mkdir(parents=True, exist_ok=True)
            for i, (start, end) in enumerate(clips):
                clip_path = target / f"clip_{i:05d}.npy"
                if clip_path.exists() and not overwrite:
                    skipped += 1
                    shape = list(np.load(clip_path, mmap_mode="r").shape)
                else:
                    arr = extract_clip(video, start, clip_s, fps, size)
                    _atomic_write(str(clip_path), lambda fh, a=arr: np.save(fh, a))
                    written += 1
                    shape = list(arr.shape)
                video_rows.append({"source": rel, "clip": clip_path.relative_to(out).as_posix(), "start": start,
                                   "end": end, "shape": shape, "fps": fps})
        except VideoError:
            summary["failed"].append(rel)
            continue
        rows += video_rows
        summary["videos"] += 1
        summary["clips_written"] += written
        summary["skipped_existing"] += skipped
    rows.sort(key=lambda r: (r["source"], r["start"]))
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    _atomic_write(str(out / "manifest.jsonl"), lambda fh: fh.write(body))
    return summary
