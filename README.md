# 二维码光照补偿与结构选图

计算机视觉课程设计。对正向、已裁剪的单个二维码生成原图、全局补偿、Sauvola 二值化和局部补偿四个候选。根据三个定位角区的横纵游程评分选出一个候选，再调用一次 OpenCV 解码器。

## 数据集

[合成二维码图像数据集](https://github.com/mrxing-afk/qr-illumination-selection/tree/main/data) 随仓库提供。克隆仓库即可获得 80 幅清晰原图、260 幅开发图和 960 幅测试图。开发集与测试集按原始二维码身份和文本隔离。划分、退化参数和复现说明见 [DATASET.md](DATASET.md)。

## 运行

在项目目录使用 Python 3.12 建立环境并运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe demo_app.py
```

`demo.py` 可生成单图对比。PyCharm 打开项目后，可选“交互演示”“完整实验”或“评分加速对比”。核对报告数字可选“补充实验核验”。无需训练、GPU 或模型权重。

## 实验结果

960 幅合成测试图上，直接解码正确 702 幅（73.13%），完整方法正确 752 幅（78.33%），Sauvola 正确 753 幅（78.44%）。完整方法相对直接解码净增 50 幅。测试覆盖合成光照退化，输入限定为正向、裁剪后的单码。

- [方法对照](results/test/summary.csv)与[逐图结果](results/test/per_image.csv)
- [候选误选分析](results/diagnostics/summary.json)与[评分加速对照](results/diagnostics/scoring_benchmark.json)

`verify_results.py` 核对原始实验记录。运行 `run_experiment.py --stage test` 可重新评价冻结参数，重跑会更新本地计时和逐图记录。建议在单独的工作副本中重跑。

## 如何复核报告

以下命令在仓库根目录运行。默认只使用随仓库提供的合成数据和逐图记录。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe check_supplement.py
```

第二条命令核对 8,640 条解码记录、最终调参结果和配对统计。它按原始二维码抽样 2,000 次，种子为 91027。每次保留同一码在相应等级下的全部图像。结果写入 [分级统计](results/review/paired_by_level.json)。其中 `correct` 先列完整方法，再列对照方法。差值和区间的单位为百分点。

### 第 4.2 节　开发集选参

[早期参数搜索](results/development/tuning.json) 记录了基线调参和早期试验。复核表 2 的选图器时使用 [最终九组记录](results/development/selector_tuning.json) 和 [冻结参数](configs/frozen.json)。固定 Sauvola 窗口宽度 25、系数 0.3 后，每组使用相同的 260 幅开发图。表中数字为读对的幅数。

| 图块边长占短边比例 | λ = 2 | λ = 3 | λ = 4 |
|---|---:|---:|---:|
| 0.12 | 214 | 214 | **215** |
| 0.18 | 210 | 210 | 210 |
| 0.24 | 209 | 209 | 209 |

要从图像重新计算这九组结果，可运行以下命令。它逐组检查正确率、错误解码率和平衡像素错误率，保留原来的冻结参数和测试记录。

```powershell
.\.venv\Scripts\python.exe check_supplement.py --replay-tuning
```

### 第 5.2 节　分级比较

| 退化程度 | 图像数 | 完整方法读对 | Sauvola 读对 | 相差幅数 |
|---|---:|---:|---:|---:|
| 清晰 | 60 | 60 | 60 | 0 |
| 轻度 | 300 | 295 | 300 | −5 |
| 中度 | 300 | 277 | 286 | −9 |
| 重度 | 300 | 120 | 107 | +13 |
| 合计 | 960 | 752 | 753 | −1 |

重度组相差 4.33 个百分点，配对 95% 区间为 [0.00, 8.67] 个百分点。这是事后分组比较，不能据此断定完整方法在重度退化下稳定占优。

### 第 5.6 节　可选的翻拍对照

原始翻拍照片及编码内容未公开。可用自己的同码亮、暗两张裁剪图检验流程。保留二维码静区，将文件放在 `results/phone_examples/` 下，命名为 `bright_input.png` 和 `dark_input.png`。同目录的 `summary.json` 使用 UTF-8 编码，填写两张图共同的原始文本，例如 `{"ground_truth":"EXAMPLE123"}`。

```powershell
.\.venv\Scripts\python.exe check_supplement.py --phone
```

原尺寸的四候选评分和解码判断写入同目录的 `candidate_check.json`。随后在原尺寸、430×430、256×256 下分别测试 25、41、65 像素的 Sauvola 窗口，固定 k = 0.3。18 次结果写入本机的 `results/phone_examples/window_check.json`。更换照片会改变结果，翻拍对照不计入 960 幅正式测试图。

### 第 5.7 节　论文方法对照

`compare_paper.py` 按 Chen 等（2023）第 3 节独立实现动态光照均衡。在相同的 960 幅测试图上，四种方法均用同一 OpenCV 解码器。论文方法的窗口参数在 260 幅开发图上选定。测试中有 394 幅图使用了尺度回退规则。[论文原文](https://doi.org/10.3390/electronics12194134)

| 方法 | 正确幅数 | 正确率 | 中位耗时 |
|---|---:|---:|---:|
| 直接解码 | 702 | 73.13% | 5.73 ms |
| Sauvola | 753 | 78.44% | 5.88 ms |
| Chen 等方法的实现 | 721 | 75.10% | 9.00 ms |
| 结构选图 | 752 | 78.33% | 34.57 ms |

波纹组中，结构选图比论文对照多读对 68 幅。其余 780 幅合计少读对 37 幅。分组统计、九组开发集参数、逐图结果和复现说明见[论文对照记录](results/paper_comparison/论文对照结果.md)。耗时含预处理与解码，为本轮重新测得的数据。

```powershell
.\.venv\Scripts\python.exe -B compare_paper.py --output results/paper_comparison_replay
```

PyCharm 中可运行“论文方法对照”。该配置将重跑数据写入 `results/paper_comparison_replay`。

## 实现来源

`qrshadow/methods.py`、`qrshadow/structure.py` 和 `qrshadow/fast_structure.py` 实现补偿、选图和批量评分。OpenCV 用于基础图像运算和解码，qrcode 用于生成合法码图。参考文献、第三方工具及各模块来源见 [来源说明](references/来源说明.md)。
