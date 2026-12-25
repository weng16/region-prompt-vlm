import json
import sys
from pathlib import Path

from PIL import Image

from pairs import ROOT, standard, view

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "coco128"
out = ROOT / "fig"
out.mkdir(exist_ok=True)
for rec in json.loads((ROOT / "pairs.json").read_text()):
    n = int(rec["id"])
    if n not in [64, 74, 136, 165, 127, 307, 490, 309, 620, 49, 110]:
        continue
    im = Image.open(folder / "images/train2017" / (rec["id"] + ".jpg")).convert("RGB")
    for k, obj in enumerate(rec["objects"]):
        for m in ["box", "1", "1.5", "2.5"]:
            image = view(im, obj, m)
            image.save(out / f"{n}-{k}-{m}.png")
            if n == 64 and k == 0:
                standard(image).save(out / f"input-{m}.png")
