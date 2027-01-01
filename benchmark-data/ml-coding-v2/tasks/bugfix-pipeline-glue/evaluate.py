import json, os, runpy, signal, sys, tempfile
signal.alarm(120)
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[1])))   # plan.py and probe.py sit beside pipeline.py
ns = runpy.run_path(sys.argv[1])
f = ns["build_clip_manifest"]
videos = [{"path": "v/b.mp4", "duration": 5.0, "fps": 30.0}, {"path": "v/a.mp4", "duration": 4.0, "fps": 23.976},
          {"path": "v/short.mp4", "duration": 1.0, "fps": 30.0}, {"path": "v/c.mp4", "duration": 2.0, "fps": 25.0}]
out = os.path.join(tempfile.mkdtemp(), "m.jsonl")
res = f(videos, 2.0, 1.5, out)
assert res == {"clips": 6, "skipped_short": ["v/short.mp4"]}, res
def row(src, i, fps, s, e):
    sf, ef = int(round(s * fps)), int(round(e * fps))
    return {"source": src, "clip_index": i, "start": s, "end": e, "start_frame": sf, "end_frame": ef, "n_frames": ef - sf}
want = [row("v/a.mp4", 0, 23.976, 0.0, 2.0), row("v/a.mp4", 1, 23.976, 1.5, 3.5),
        row("v/b.mp4", 0, 30.0, 0.0, 2.0), row("v/b.mp4", 1, 30.0, 1.5, 3.5), row("v/b.mp4", 2, 30.0, 3.0, 5.0),
        row("v/c.mp4", 0, 25.0, 0.0, 2.0)]
text = open(out).read()
assert text == "".join(json.dumps(r, sort_keys=True) + "\n" for r in want), text
print("ok")
