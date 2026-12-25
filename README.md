# 基于区域视觉提示的多模态视觉语言模型目标识别研究

## 最快体验

解压整个文件夹，直接用 Edge 或 Chrome 打开 **双击演示.html**。该页面内嵌 62 张样图和实测结果，可断网使用。默认打开图像 64。点击“框选汽车”和“框选时钟”，然后按“紧裁”观察视野变化。图像 49 展示紧裁反而出错的情形。页面使用原图按比例绘制示意框，推理输入的准确像素由 pairs.py 生成。

网页显示的分差为交换选项顺序后得到的绝对分差。它是两个候选的相对得分，不能当作置信概率。自由问答另见下文。

## 不下载模型即可复算

在本目录执行下列命令。Python 3.12 标准库即可复算，不需要 GPU。

```text
python check.py
python analyze.py
```

pairs.json 保留目标类别和中心坐标、宽、高，后四项按图像尺寸归一化。scores.csv 每行对应一个目标和一种输入，包含图像编号、目标索引、视图、两个候选名称、正反两序原始分差及合并分差。索引 0 是按字母排序的第一个类别。无框对照对两题复用同一个模型输出。

full、box、1、1.5、2.5 依次代表无框、红框、紧裁、1.5 倍与 2.5 倍外扩。fusion 是紧裁与 1.5 倍输入的等权平均。联合判别仅在已知两类各出现一次时成立。程序输出同时包含两题全对、只答对一题及全错的照片数，另按照片做一万次自助抽样。合并分差等于零时选第一类，联合分差相等时单独记平分。

## 本机自由问答

使用 Python 3.12 在本目录建立虚拟环境。以下为 Windows 命令，也可以使用其他已安装这些依赖的 Python 环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolVLM-256M-Instruct',local_dir='model',allow_patterns=['*.json','*.txt','model.safetensors'])"
.\.venv\Scripts\python.exe check.py model
.\.venv\Scripts\python.exe live.py
```

模型由 [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) 发布。本次取自 [ModelScope 镜像](https://modelscope.cn/models/HuggingFaceTB/SmolVLM-256M-Instruct)。下载困难时，可从镜像获取根目录的 JSON、TXT 和 model.safetensors 放入 model 目录。模型权重约 513 MB，未随压缩包上传。权重 SHA-256 为 74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e。

程序仅监听本机回环地址，按 Ctrl+C 结束。点击“试试街景图”后直接开始问答，或上传自己的照片并拖动鼠标框选目标。建议用简短英文。演示使用贪心解码，最多生成 28 个新词元。上传的图片会在浏览器内缩小并编码，因此回答可与定量评测不同。模型有可能忽略红框或生成不准确的自由文本。

## 重跑全套实验

从 [Ultralytics 发布页](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 获取 coco128.zip，解压后本目录下应有 coco128/images/train2017 和 coco128/labels/train2017。实验使用压缩包的 SHA-256 为 61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e。以下 python 指安装好依赖的解释器。重跑会更新同名输出，建议在副本操作。

```text
python pairs.py coco128
python infer.py
python analyze.py
python figures.py coco128
python build_demo.py coco128
```

pairs.py 先对文件名取交集，排除孤立标签 656、659 和缺少标签的照片 250、508，再筛选几何条件。infer.py 默认从 model 读取权重，使用 CPU 单精度、六个线程。每张照片只编码一次无框原图。原始运行按文件名顺序完成 62 张照片后，在读到孤立标签时停下，修正清单后逐行核对已覆盖所有有效样本，无需补造或删减预测。不同库版本、设备或浮点实现可能使接近零的分差翻转。

figures.py 可重建论文中的图像，build_demo.py 读取 viewer.html 模板生成独立回放页。查看论文原始实验请使用随包 CSV。数据与图像来自 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 和 [Microsoft COCO](https://cocodataset.org/)，图片编号保留原数据集标识。Git 历史记录了本次实际开发和实验过程。

