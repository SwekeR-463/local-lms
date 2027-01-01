import pandas as pd
from split import group_split

df = pd.DataFrame({"video": list("aabbbccddd"), "x": range(10)})
train, val = group_split(df, "video", 0.2, seed=0)
assert len(train) + len(val) == len(df)
assert len(val) > 0
print("visible checks pass")
