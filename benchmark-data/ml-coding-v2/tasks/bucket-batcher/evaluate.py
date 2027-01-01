import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import math
import numpy as np
f = ns["make_batches"]
def ref(items, max_tokens, bucket=64, patch=14):
    up = lambda v: -(-v // bucket) * bucket
    groups = {}
    for i, w, h in items: groups.setdefault((up(w), up(h)), []).append(i)
    out = []
    for (W, H) in sorted(groups):
        cost = math.ceil(W / patch) * math.ceil(H / patch)
        per = max_tokens // cost
        if per < 1: raise ValueError
        ids = sorted(groups[(W, H)])
        out += [ids[k:k + per] for k in range(0, len(ids), per)]
    return out
rng = np.random.default_rng(17)
for n, mt in [(1, 4000), (30, 6000), (200, 20000), (200, 3000)]:
    items = [(f"img{k:04d}", int(rng.integers(40, 900)), int(rng.integers(40, 700))) for k in range(n)]
    rng.shuffle(items)
    items = [tuple(x) for x in items]
    try: want = ref(items, mt)
    except ValueError: want = None
    if want is None:
        try: f(items, mt)
        except ValueError: continue
        raise AssertionError("an item that cannot fit must raise ValueError")
    got = f(items, mt)
    assert got == want, (n, mt)
    flat = [i for b in got for i in b]
    assert sorted(flat) == sorted(i for i, _, _ in items), "items lost or duplicated"
small = [("a", 100, 100), ("b", 100, 100), ("c", 100, 100)]       # bucket 128x128, cost 10*10 = 100
assert f(small, 250) == [["a", "b"], ["c"]] and f(small, 300) == [["a", "b", "c"]]
assert f([("x", 64, 64), ("y", 65, 64)], 10**6) == [["x"], ["y"]], "different buckets never share a batch"
try: f([("huge", 5000, 5000)], 1000)
except ValueError as e: assert "huge" in str(e), "the error must name the id"
else: raise AssertionError("expected ValueError")
print("ok")
