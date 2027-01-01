import json
import subprocess
import numpy as np
class VideoError(Exception):
    pass
def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise VideoError(str(e))
def probe_video(path):
    r = _run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
              "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path)])
    if r.returncode != 0:
        raise VideoError(r.stderr.decode(errors="replace")[:200])
    streams = json.loads(r.stdout or b"{}").get("streams") or []
    if not streams:
        raise VideoError("no video stream")
    s = streams[0]
    try:
        num, den = s["r_frame_rate"].split("/")
        fps, n = float(num) / float(den), int(s["nb_read_frames"])
        return {"duration": n / fps, "fps": fps, "n_frames": n, "width": int(s["width"]), "height": int(s["height"])}
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise VideoError(f"unreadable stream info: {e}")
def read_clip(path, start, n_frames, fps, size):
    r = _run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-vf", f"fps={fps},scale={size}:{size}",
              "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frame = size * size * 3
    if r.returncode != 0 or len(r.stdout) < n_frames * frame:
        raise VideoError("could not decode the requested frames")
    arr = np.frombuffer(r.stdout[:n_frames * frame], np.uint8)
    return arr.reshape(n_frames, size, size, 3).transpose(3, 0, 1, 2).copy()
