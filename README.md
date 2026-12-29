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

`demo.py` 可生成单图对比。PyCharm 打开项目后，可选“交互演示”“完整实验”或“评分加速对比”。无需训练、GPU 或模型权重。

## 实验结果

960 幅合成测试图上，直接解码正确 702 幅（73.13%），完整方法正确 752 幅（78.33%），Sauvola 正确 753 幅（78.44%）。完整方法相对直接解码净增 50 幅。测试覆盖合成光照退化，输入限定为正向、裁剪后的单码。

- [方法对照](results/test/summary.csv)与[逐图结果](results/test/per_image.csv)
- [候选误选分析](results/diagnostics/summary.json)与[评分加速对照](results/diagnostics/scoring_benchmark.json)

`verify_results.py` 核对原始实验记录。运行 `run_experiment.py --stage test` 可重新评价冻结参数，重跑会更新本地计时。

## 实现来源

`qrshadow/methods.py`、`qrshadow/structure.py` 和 `qrshadow/fast_structure.py` 实现补偿、选图和批量评分。OpenCV 用于基础图像运算和解码，qrcode 用于生成合法码图。参考文献、第三方工具及各模块来源见 [来源说明](references/来源说明.md)。
