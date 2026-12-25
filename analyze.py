import csv
import json
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ["full", "box", "1", "1.5", "2.5"]


def read(path=ROOT / "scores.csv"):
    data = {}
    with open(path, encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = row["id"]
            d = data.setdefault(key, {})
            a, b = float(row["ab"]), float(row["ba"])
            assert abs((a - b) / 2 - float(row["margin"])) < 1e-6
            d.setdefault(row["mode"], {})[int(row["target"])] = (a, b)
    return data


def margins(row, mode):
    if mode == "fusion":
        return [(x + y) / 2 for x, y in zip(margins(row, "1"), margins(row, "1.5"))]
    return [(row[mode][k][0] - row[mode][k][1]) / 2 for k in range(2)]


def hits(row, mode):
    a, b = margins(row, mode)
    return int(a >= 0) + int(b < 0)


def bootstrap(delta):
    rng = random.Random(2026)
    n = len(delta)
    samples = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(10000))
    return [round(100 * x, 2) for x in [st.mean(delta), samples[249], samples[9749]]]


def summary(data):
    print("照片数", len(data))
    for mode in BASE + ["fusion"]:
        n = [hits(row, mode) for row in data.values()]
        z = [margins(row, mode) for row in data.values()]
        # 联合配对要求两个类别各用一次。
        print(
            mode,
            "正确题数",
            sum(n),
            "两对/一对/全错",
            *[n.count(k) for k in (2, 1, 0)],
            "联合正确/平分",
            sum(a > b for a, b in z),
            sum(a == b for a, b in z),
        )
        if mode in BASE:
            pairs = [row[mode][k] for row in data.values() for k in range(2)]
            print(
                "顺序变化后答案不同",
                sum((a >= 0) == (b >= 0) for a, b in pairs),
                "单次正序/反序",
                *[sum((v[j] >= 0) == (i % 2 == j) for i, v in enumerate(pairs)) for j in [0, 1]],
            )
    for m, t in [("1", "box"), ("1.5", "box"), ("1", "2.5"), ("fusion", "1")]:
        changes = [(hits(r, m) - hits(r, t)) / 2 for r in data.values()]
        print(
            m,
            t,
            "单题增益及区间",
            bootstrap(changes),
            "改善/持平/下降",
            *[
                sum(f(x) for x in changes)
                for f in (lambda x: x > 0, lambda x: x == 0, lambda x: x < 0)
            ],
        )
    print(
        "紧裁相对红框双题增益与区间",
        bootstrap([int(hits(r, "1") == 2) - int(hits(r, "box") == 2) for r in data.values()]),
    )
    for m in ["box", "1", "1.5", "fusion"]:
        print(
            m,
            "互换后偏向错误分配",
            [int(i) for i, r in data.items() if margins(r, m)[0] < margins(r, m)[1]],
        )


if __name__ == "__main__":
    data = read()
    assert len(data) == 62 and all(len(row) == 5 for row in data.values())
    items = json.loads((ROOT / "pairs.json").read_text())
    assert {r["id"] for r in items} == set(data)
    summary(data)
    for small in [True, False]:
        group = [
            (data[r["id"]], k)
            for r in items
            for k, o in enumerate(r["objects"])
            if (o[3] * o[4] < 0.1) == small
        ]
        print(
            "小于一成" if small else "至少一成",
            len(group),
            [sum((margins(row, m)[k] < 0) == k for row, k in group) for m in BASE],
        )
    for person in [True, False]:
        subset = [
            data[r["id"]] for r in items if ("person" in [o[0] for o in r["objects"]]) == person
        ]
        print("人物候选", person, len(subset), sum(hits(r, "1") - hits(r, "box") for r in subset))
