import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import json, os, tempfile
f = ns["build_manifest"]
d = tempfile.mkdtemp(); out = os.path.join(d, "m.jsonl")
R = lambda p, c, h, a: {"path": p, "caption": c, "sha256": h, "attempt": a}
recs = [
  R("b.jpg", "a long enough caption", "h2", 0),
  R("a.jpg", "first try of a", "h1", 0),
  R("a.jpg", "second try of a better", "h1", 1),
  R("a.jpg", "short", "h1", 2),                    # too short: dropped before the retry comparison
  R("c.jpg", "  padded caption here  ", "h2", 0),  # same content hash as b.jpg, which sorts first
  R("d.jpg", "tiny", "h4", 0),
  R("e.jpg", "retry tie first", "h5", 3),
  R("e.jpg", "retry tie later", "h5b", 3),         # tie on attempt: the later record wins
  R("f.jpg", "caption with ünïcode ✓", "h6", 0),
]
stats = f(recs, out)
assert stats == {"kept": 4, "dropped_short": 2, "superseded": 2, "dropped_dup_content": 1}, stats
rows = [{"path": "a.jpg", "caption": "second try of a better", "sha256": "h1"},
        {"path": "b.jpg", "caption": "a long enough caption", "sha256": "h2"},
        {"path": "e.jpg", "caption": "retry tie later", "sha256": "h5b"},
        {"path": "f.jpg", "caption": "caption with ünïcode ✓", "sha256": "h6"}]
want = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
assert open(out, encoding="utf-8").read() == want, open(out, encoding="utf-8").read()
assert f([R("x.jpg", "tiny", "hx", 0)], os.path.join(d, "m2.jsonl"), min_chars=3)["kept"] == 1, "min_chars"
# atomicity: a record that cannot be serialised (bytes) comes last in path order, after valid ones
before, listing = open(out, "rb").read(), sorted(os.listdir(d))
bad = [R("a.jpg", "good caption one", "h1", 0), R("zzz.jpg", "a caption that fails", b"not json", 0)]
try: f(bad, out)
except Exception: pass
else: raise AssertionError("an unserialisable record must raise")
assert open(out, "rb").read() == before, "existing manifest was damaged by a failed write"
assert sorted(os.listdir(d)) == listing, f"temporary file left behind: {sorted(os.listdir(d))}"
print("ok")
