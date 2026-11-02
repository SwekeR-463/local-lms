import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
f = ns["parse_caption"]
cases = [
 ('{"caption": "A dog runs.", "tags": ["dog", "park"]}', ("A dog runs.", ["dog", "park"])),
 ('```json\n{"caption": "A cat.", "tags": ["cat"]}\n```', ("A cat.", ["cat"])),
 ('Sure! Here is the JSON:\n{"caption": "Two birds.", "tags": ["bird", "bird", "sky"]}\nHope this helps.', ("Two birds.", ["bird", "sky"])),
 ('{"Caption": "Capital key.", "Tags": ["x"]}', ("Capital key.", ["x"])),
 ('{"caption": "Trailing comma.", "tags": ["a", "b",],}', ("Trailing comma.", ["a", "b"])),
 ('{"caption": "Cut off in tags.", "tags": ["a", "b', ("Cut off in tags.", [])),
 ('{"caption": "Cut off in the capti', None),
 ('A plain sentence describing a beach.', ("A plain sentence describing a beach.", [])),
 ('   \n ', None),
 ('', None),
 ('{"description": "wrong key"}', None),
 ('{"caption": "", "tags": ["a"]}', None),
 ('{"caption": "Escapes \\"quoted\\" and\\nnewline", "tags": []}', ('Escapes "quoted" and\nnewline', [])),
 ('{"caption": "Tags mixed.", "tags": ["a", 3, null, " b ", ""]}', ("Tags mixed.", ["a", "b"])),
 ('Result: {"note": 1} then {"caption": "Second object wins.", "tags": []}', ("Second object wins.", [])),
 ('{"caption": "  padded  ", "tags": "notalist"}', ("padded", [])),
 ('Plain text with a brace { but no json', None),
]
for text, want in cases:
    got = f(text)
    if want is None:
        assert got is None, (text, got)
    else:
        assert got == {"caption": want[0], "tags": want[1]}, (text, got, want)
assert f(None) is None
print("ok")
