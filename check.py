import csv
import json
import sys
from pathlib import Path

from analyze import BASE, ROOT, hits, read

items = json.loads((ROOT / "pairs.json").read_text())
data = read()
assert len(items) == len(data) == 62
assert len({o[0] for r in items for o in r["objects"]}) == 50
with (ROOT / "scores.csv").open() as f:
    assert len(list(csv.DictReader(f))) == 620
for item in items:
    row = data[item["id"]]
    assert set(row) == set(BASE)
    assert row["full"][0] == row["full"][1]
    assert all(set(v) == {0, 1} for v in row.values())
    assert hits(row, "full") == 1
print("照片、五种视图及无框对照检查通过。")
if len(sys.argv) > 1:
    from PIL import Image

    from infer import Reader
    from pairs import view

    reader = Reader(Path(sys.argv[1]))
    im = Image.open(ROOT / "sample.jpg").convert("RGB")
    item = next(r for r in items if int(r["id"]) == 64)
    for k, obj in enumerate(item["objects"]):
        for m in ["box", "1"]:
            scores = reader.score(view(im, obj, m), [o[0] for o in item["objects"]])
            ref = data[item["id"]][m][k]
            print(k, m, scores)
            assert max(abs(a - b) for a, b in zip(scores, ref)) < 0.002
    print("街景样例的八个原始分差均与记录一致。")
