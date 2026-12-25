import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from pairs import ROOT, standard, view

MODES = ["full", "box", "1", "1.5", "2.5"]
QUESTION = "What is the main object in the image? If there is a red box, focus on the object inside it. A: {}. B: {}. Answer with A or B only."


class Reader:
    def __init__(self, model):
        torch.set_num_threads(6)
        self.p = AutoProcessor.from_pretrained(
            model, do_image_splitting=False, local_files_only=True
        )
        self.m = AutoModelForImageTextToText.from_pretrained(
            model, torch_dtype=torch.float32, local_files_only=True
        ).eval()
        tokens = [self.p.tokenizer.encode(" " + c, add_special_tokens=False) for c in "AB"]
        assert all(len(t) == 1 for t in tokens)
        self.ids = [t[0] for t in tokens]

    def query(self, question):
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        return self.p.apply_chat_template(msg, add_generation_prompt=True)

    @torch.inference_mode()
    def score(self, image, labels):
        # 交换选项时复用同一份图像特征。
        scores = []
        features = None
        for order in [labels, labels[::-1]]:
            prompt = self.query(QUESTION.format(*order))
            inputs = self.p(text=prompt, images=[standard(image)], return_tensors="pt")
            if features is None:
                features = self.m.get_image_features(
                    inputs.pixel_values, inputs.pixel_attention_mask
                )
            pred = self.m(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                image_hidden_states=features,
                logits_to_keep=1,
                use_cache=False,
            )
            a, b = pred.logits[0, -1, self.ids].tolist()
            scores.append(a - b)
        return scores

    @torch.inference_mode()
    def ask(self, image, question):
        inputs = self.p(text=self.query(question), images=[standard(image)], return_tensors="pt")
        ids = self.m.generate(**inputs, max_new_tokens=28, do_sample=False)
        return self.p.decode(ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()


def evaluate(model, data, dest, modes):
    reader = Reader(model)
    items = json.loads((ROOT / "pairs.json").read_text())
    start = time.time()
    with open(dest, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "target", "mode", "first", "second", "ab", "ba", "margin"])
        for n, item in enumerate(items):
            image = Image.open(data / "images/train2017" / (item["id"] + ".jpg")).convert("RGB")
            labels = [obj[0] for obj in item["objects"]]
            for mode in modes:
                for k, obj in enumerate(item["objects"]):
                    # 无框时两题输入相同，第二题直接沿用第一题的分数。
                    if mode != "full" or k == 0:
                        a, b = reader.score(view(image, obj, mode), labels)
                    writer.writerow([item["id"], k, mode, *labels, a, b, (a - b) / 2])
            f.flush()
            print(n + 1, item["id"], round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "model")
    p.add_argument("--data", type=Path, default=ROOT / "coco128")
    p.add_argument("--out", type=Path, default=ROOT / "scores.csv")
    p.add_argument("--modes", nargs="+", default=MODES)
    args = p.parse_args()
    evaluate(args.model, args.data, args.out, args.modes)
