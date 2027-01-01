import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import os, subprocess, tempfile
import numpy as np
VideoError, probe, read_clip = ns["VideoError"], ns["probe_video"], ns["read_clip"]
d = tempfile.mkdtemp()
def mk(path, secs, rate, size="160x120"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={secs}:size={size}:rate={rate}",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "10", path], check=True)
good = os.path.join(d, "good.mp4"); mk(good, 2, 25)
info = probe(good)
assert info["width"] == 160 and info["height"] == 120, info
assert abs(info["fps"] - 25) < 1e-6 and info["n_frames"] == 50 and abs(info["duration"] - 2.0) < 0.05, info
clip = read_clip(good, 0.0, 8, 8, 64)
assert clip.shape == (3, 8, 64, 64) and clip.dtype == np.uint8, (clip.shape, clip.dtype)
assert not np.array_equal(clip[:, 0], clip[:, 1]), "consecutive frames should differ"
assert not np.array_equal(clip[:, 0], read_clip(good, 1.0, 8, 8, 64)[:, 0]), "start offset ignored"
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", good, "-vf", "fps=8,scale=64:64", "-frames:v", "8", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     capture_output=True).stdout
want = np.frombuffer(raw, np.uint8).reshape(8, 64, 64, 3).transpose(3, 0, 1, 2)
assert np.abs(clip.astype(int) - want.astype(int)).mean() < 6, "pixel content differs from ffmpeg's own decode"
try: read_clip(good, 1.9, 8, 8, 64)
except VideoError: pass
else: raise AssertionError("a clip that runs past the end must raise VideoError")
bad = os.path.join(d, "bad.mp4"); open(bad, "wb").write(open(good, "rb").read()[:100])
notvideo = os.path.join(d, "notes.mp4"); open(notvideo, "w").write("not a video at all")
gone = os.path.join(d, "missing.mp4")
for p in (bad, notvideo, gone):
    for fn, a in ((probe, (p,)), (read_clip, (p, 0.0, 4, 8, 32))):
        try: fn(*a)
        except VideoError: pass
        else: raise AssertionError(f"{fn.__name__}({os.path.basename(p)}) must raise VideoError")
print("ok")
