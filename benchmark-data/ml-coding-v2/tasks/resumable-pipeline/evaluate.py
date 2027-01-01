import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import json, os, tempfile
f = ns["process_all"]
d = os.path.join(tempfile.mkdtemp(), "out")
items = [f"item{i}" for i in range(8)]
calls = []
def crash_on_fourth(i):
    calls.append(i)
    if len(calls) == 4: raise KeyboardInterrupt
    return {"upper": i.upper()}
try: f(items, crash_on_fourth, d)
except KeyboardInterrupt: pass
else: raise AssertionError("KeyboardInterrupt must propagate")
assert calls == items[:4]
assert sorted(x for x in os.listdir(d) if x.endswith(".json")) == ["item0.json", "item1.json", "item2.json"], os.listdir(d)
assert json.load(open(os.path.join(d, "item1.json"))) == {"id": "item1", "result": {"upper": "ITEM1"}}
open(os.path.join(d, ".tmp-stale"), "w").write("left over from the crash")
open(os.path.join(d, "item1.json"), "w").write("{")                 # corrupted by the crash
calls2 = []
def ok(i):
    calls2.append(i); return {"upper": i.upper()}
s = f(items, ok, d)
assert s == {"done": 6, "skipped": 2, "failed": 0}, s
assert calls2 == ["item1", "item3", "item4", "item5", "item6", "item7"], calls2
assert all(json.load(open(os.path.join(d, f"{i}.json")))["result"] == {"upper": i.upper()} for i in items)
assert [x for x in os.listdir(d) if x.startswith(".tmp") and x != ".tmp-stale"] == [], os.listdir(d)
assert open(os.path.join(d, ".tmp-stale")).read() == "left over from the crash", "unrelated files must be left alone"
d2 = os.path.join(tempfile.mkdtemp(), "out2")
def flaky(i):
    if i == "item5": raise ValueError("bad media")
    return {"n": len(i)}
s = f(items, flaky, d2)
assert s == {"done": 7, "skipped": 0, "failed": 1}, s
errs = [json.loads(x) for x in open(os.path.join(d2, "errors.jsonl")) if x.strip()]
assert len(errs) == 1 and errs[0]["id"] == "item5" and "ValueError" in errs[0]["error"], errs
assert not os.path.exists(os.path.join(d2, "item5.json"))
s = f(items, lambda i: {"n": len(i)}, d2)
assert s == {"done": 1, "skipped": 7, "failed": 0}, s
print("ok")
