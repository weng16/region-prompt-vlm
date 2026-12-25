import base64
import json
import sys
from pathlib import Path

from analyze import ROOT, read

words = "人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 双板滑雪板 单板滑雪板 球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 杯子 餐叉 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 玩具熊 吹风机 牙刷".split()


def build(folder):
    from pairs import NAMES

    cn = dict(zip(NAMES, words, strict=True))
    data = read()
    records = []
    for item in json.loads((ROOT / "pairs.json").read_text()):
        key = item["id"]
        if key not in data:
            continue
        item["scores"] = {m: [s[0], s[1]] for m, s in data[key].items()}
        item["labels"] = [cn[o[0]] for o in item["objects"]]
        item["src"] = (
            "data:image/jpeg;base64,"
            + base64.b64encode((folder / "images/train2017" / (key + ".jpg")).read_bytes()).decode()
        )
        records.append(item)
    template = (ROOT / "viewer.html").read_text(encoding="utf8")
    (ROOT / "双击演示.html").write_text(
        template.replace("/*DATA*/[]", json.dumps(records, ensure_ascii=False)), encoding="utf8"
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "coco128")
