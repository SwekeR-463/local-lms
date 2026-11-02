import json
import re
def _tags(v):
    if not isinstance(v, list):
        return []
    out = []
    for t in v:
        if isinstance(t, str) and t.strip() and t.strip() not in out:
            out.append(t.strip())
    return out
def parse_caption(text):
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict):
            low = {str(k).lower(): v for k, v in obj.items()}
            cap = low.get("caption")
            if isinstance(cap, str) and cap.strip():
                return {"caption": cap.strip(), "tags": _tags(low.get("tags"))}
    m = re.search(r'"caption"\s*:\s*"((?:[^"\\]|\\.)*)"', cleaned, re.I)
    if m:
        try:
            cap = json.loads('"' + m.group(1) + '"').strip()
        except ValueError:
            cap = ""
        if cap:
            return {"caption": cap, "tags": []}
    return {"caption": text.strip(), "tags": []} if "{" not in text else None
