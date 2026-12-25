import json
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
NAMES = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,"
    "stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,"
    "baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,"
    "banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,"
    "bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,"
    "refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush"
).split(",")


def area(a):
    x, y, w, h = a[1:]
    return w * h


def iou(a, b):
    def ends(obj):
        _, x, y, w, h = obj
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2

    x, y, u, v = ends(a)
    xx, yy, uu, vv = ends(b)
    inter = max(0, min(u, uu) - max(x, xx)) * max(0, min(v, vv) - max(y, yy))
    return inter / (area(a) + area(b) - inter)


def select(folder):
    rows = []
    for path in sorted((folder / "labels/train2017").glob("*.txt")):
        # 跳过找不到对应照片的标注。
        if not (folder / "images/train2017" / (path.stem + ".jpg")).is_file():
            continue
        objects = []
        for line in path.read_text().splitlines():
            c, *xywh = line.split()
            obj = [NAMES[int(c)], *map(float, xywh)]
            if area(obj) >= 0.015:
                objects.append(obj)
        pairs = [(a, b) for a, b in combinations(objects, 2) if a[0] != b[0] and iou(a, b) <= 0.15]
        if pairs:
            pair = max(pairs, key=lambda ab: area(ab[0]) * area(ab[1]))
            rows.append(dict(id=path.stem, objects=sorted(pair)))
    return rows


def view(image, obj, mode):
    _, x, y, w, h = obj
    W, H = image.size

    def rect(factor):
        return (
            max(0, round(W * (x - w * factor / 2))),
            max(0, round(H * (y - h * factor / 2))),
            min(W, round(W * (x + w * factor / 2))),
            min(H, round(H * (y + h * factor / 2))),
        )

    if mode == "box":
        out = image.copy()
        ImageDraw.Draw(out).rectangle(
            rect(1), outline=(255, 0, 0), width=max(2, round(max(W, H) / 135))
        )
        return out
    if mode == "full":
        return image.copy()
    return image.crop(rect(float(mode)))


def standard(image):
    return ImageOps.pad(image, (512, 512), method=Image.Resampling.BICUBIC, color=(128, 128, 128))


if __name__ == "__main__":
    import sys

    items = select(Path(sys.argv[1]))
    print(len(items), "张图片")
    (ROOT / "pairs.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
