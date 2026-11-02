import math
def make_batches(items, max_tokens, bucket=64, patch=14):
    up = lambda v: -(-v // bucket) * bucket
    groups = {}
    for item_id, w, h in items:
        groups.setdefault((up(w), up(h)), []).append(item_id)
    batches = []
    for (W, H) in sorted(groups):
        cost = math.ceil(W / patch) * math.ceil(H / patch)
        per = max_tokens // cost
        ids = sorted(groups[(W, H)])
        if per < 1:
            raise ValueError(f"item {ids[0]!r} needs {cost} tokens, more than max_tokens={max_tokens}")
        batches += [ids[i:i + per] for i in range(0, len(ids), per)]
    return batches
