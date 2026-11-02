import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import json, os, shutil, subprocess, tempfile
import numpy as np
P = ns
root = tempfile.mkdtemp(); inp = os.path.join(root, "in"); out = os.path.join(root, "out")
os.makedirs(os.path.join(inp, "sub"))
def mk(path, secs, rate, size="160x120"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={secs}:size={size}:rate={rate}",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "10", path], check=True)
mk(os.path.join(inp, "a.mp4"), 5, 25); mk(os.path.join(inp, "sub", "b.mp4"), 4.5, 30); mk(os.path.join(inp, "short.mp4"), 1, 25)
open(os.path.join(inp, "corrupt.mp4"), "wb").write(open(os.path.join(inp, "a.mp4"), "rb").read()[:120])
# unit pieces
plan = P["plan_clips"]
def close(a, b): return len(a) == len(b) and all(abs(x - u) < 1e-6 and abs(y - v) < 1e-6 for (x, y), (u, v) in zip(a, b))
assert close(plan(5, 2, 2), [(0, 2), (2, 4)]) and close(plan(4.5, 2, 2), [(0, 2), (2, 4)]) and plan(1, 2, 2) == []
assert close(plan(6, 2, 1), [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]) and close(plan(4, 2, 2), [(0, 2), (2, 4)])
info = P["probe"](os.path.join(inp, "a.mp4"))
assert info["width"] == 160 and info["height"] == 120 and abs(info["fps"] - 25) < 1e-6 and abs(info["duration"] - 5.0) < 0.1, info
try: P["probe"](os.path.join(inp, "corrupt.mp4"))
except P["VideoError"]: pass
else: raise AssertionError("probe must raise VideoError for a corrupt file")
c = P["extract_clip"](os.path.join(inp, "a.mp4"), 2.0, 2.0, 8, 32)
assert c.shape == (3, 16, 32, 32) and c.dtype == np.uint8, (c.shape, c.dtype)
# full run
s = P["run"](inp, out, clip_s=2.0, stride_s=2.0, fps=8, size=32)
assert s["videos"] == 2 and s["clips_written"] == 4 and s["skipped_existing"] == 0, s
assert s["too_short"] == ["short.mp4"] and s["failed"] == ["corrupt.mp4"], s
paths = ["a/clip_00000.npy", "a/clip_00001.npy", "sub/b/clip_00000.npy", "sub/b/clip_00001.npy"]
arrs = [np.load(os.path.join(out, p)) for p in paths]
assert all(a.shape == (3, 16, 32, 32) and a.dtype == np.uint8 for a in arrs)
assert not np.array_equal(arrs[0], arrs[1]) and arrs[0].any(), "clips should differ and not be blank"
rows = [json.loads(x) for x in open(os.path.join(out, "manifest.jsonl")) if x.strip()]
assert [(r["source"], r["clip"]) for r in rows] == [("a.mp4", paths[0]), ("a.mp4", paths[1]), ("sub/b.mp4", paths[2]), ("sub/b.mp4", paths[3])], rows
assert [r["start"] for r in rows] == [0, 2, 0, 2] and all(abs(r["end"] - r["start"] - 2) < 1e-6 for r in rows)
assert all(r["shape"] == [3, 16, 32, 32] and r["fps"] == 8 for r in rows) and all(set(r) == {"source", "clip", "start", "end", "shape", "fps"} for r in rows)
def tree():
    return sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs)
assert all(x.endswith(".npy") or x == "manifest.jsonl" for x in tree()), f"stray files: {tree()}"
m1 = open(os.path.join(out, "manifest.jsonl"), "rb").read()
# resume: nothing to do, identical manifest
s = P["run"](inp, out, clip_s=2.0, stride_s=2.0, fps=8, size=32)
assert s["clips_written"] == 0 and s["skipped_existing"] == 4 and s["videos"] == 2, s
assert open(os.path.join(out, "manifest.jsonl"), "rb").read() == m1, "manifest changed on a no-op re-run"
# resume after losing one clip
os.remove(os.path.join(out, paths[1]))
s = P["run"](inp, out, clip_s=2.0, stride_s=2.0, fps=8, size=32)
assert s["clips_written"] == 1 and s["skipped_existing"] == 3, s
assert open(os.path.join(out, "manifest.jsonl"), "rb").read() == m1 and np.array_equal(np.load(os.path.join(out, paths[1])), arrs[1])
# overwrite
s = P["run"](inp, out, clip_s=2.0, stride_s=2.0, fps=8, size=32, overwrite=True)
assert s["clips_written"] == 4 and s["skipped_existing"] == 0, s
assert all(x.endswith(".npy") or x == "manifest.jsonl" for x in tree()), f"stray files: {tree()}"
print("ok")
