# NYC Taxi Demand Forecasting and Vehicle Repositioning

这是 IEOR 4525 项目的完整实验包。Notebook 和英文报告都按同样的五人分工组织。

1. Person 1：Data Collection & Preprocessing（数据收集与预处理）
2. Person 2：Feature Engineering（特征工程）
3. Person 3：Model Training & Cross Validation（模型训练与交叉验证）
4. Person 4：Evaluation & Comparative Experiments（评估与对比实验）
5. Person 5：Vehicle Repositioning Optimization（车辆调度优化）

## 打开文件

- `NYC_Taxi_Project.ipynb`：五部分完整代码、说明和运行输出。
- `NYC_Taxi_Report.docx`：可编辑英文报告，严格五个主板块。
- `NYC_Taxi_Report.pdf`：同一报告的 PDF 版。
- `results/`：实际实验产生的指标、调参结果、分组误差、供需调度结果。
- `figures/`：报告图表。
- `data/download_manifest.json`：72 个文件的网址、行数、字节数和 SHA-256。
- `src/`：与 Notebook 一致的可独立运行的 Python 源码，方便各人修改自己的部分。

`NYC_Taxi_Submission.zip` 是轻量提交包，包含 Notebook（带运行输出）、两种格式的报告、代码、图表和汇总结果。原始行程、特征矩阵、逐行预测及模型缓存留在本机项目文件夹，不放进压缩包。直接打开 Notebook 可以查看已保存的结果；在另一台机器上选择“Run All”会按需重新下载和计算。

## 数据与实验约定

数据是 Yellow、Green、High Volume FHV 的 2023 和 2024 全年，每类每月一个文件，共 72 个。另使用 TLC 分区边界及 NOAA 中央公园站天气观测。原始文件完整保存在 `data/raw/`，不包含在轻量提交压缩包里。

2023 年 1–5 月训练、6 月调参；7–11 月执行五折扩展窗口验证；最终用 2023 全年训练、2024 全年测试。2023 年第一周作为滞后特征预热期，每年两个夏令时切换日不纳入建模与评分。模型做的是每小时滚动一步预测，允许使用此前已经观察到的 2024 年需求，不是站在 2023 年底一次预测未来全年。

所有有效行程都参与小时聚合。复杂模型每次最多从相应训练区间抽取 250,000 个区域小时，调参最多 120,000 个；验证和测试不抽样。历史均值基线使用完整训练区间。学习曲线比较相同时间范围内的 25,000、75,000、250,000 个训练样本。抽样和模型随机种子固定为 4525。

调度是情景模拟，不能宣称是真实运营收益：原始行程数据没有实时空闲车供给。模拟供给只用过去下车量及历史均值构造；同一小时、同一情景下所有模型使用完全相同的供给和成本。每辆车每小时最多服务一单，不模拟行程中的动态周转。报告披露全部假设。

## 在另一台电脑运行

建议 Python 3.12、至少 16 GB 内存、30 GB 可用磁盘。下载耗时取决于网络，完整建模需要较长时间。安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab NYC_Taxi_Project.ipynb
```

macOS 如果 XGBoost 报 `libomp.dylib` 缺失，安装 OpenMP：`brew install libomp`。项目当前环境已解决该依赖。

Notebook 从项目根目录运行。默认 `REBUILD = False`：已有结果会直接展示；缺失结果会执行相应阶段。需要重新跑实验时把 `REBUILD = True`，并根据说明清理对应检查点。为了防止反复消耗时间，调参、交叉验证、学习曲线和优化均支持断点续跑。

命令行也可以按模块运行：

```bash
python src/download_data.py
python src/run_pipeline.py --stage data
python src/run_pipeline.py --stage features
python src/run_pipeline.py --stage models
python src/run_pipeline.py --stage evaluation
python src/run_pipeline.py --stage optimization
```

实验完成后，运行 `python src/build_report.py` 可从结果表重新生成 Word 报告；可在 Word 中导出 PDF。`python src/build_notebook.py` 会重新组装 Notebook（清除原有单元格输出），之后需重新执行 Notebook 来保存输出。`python src/verify_project.py` 检查数据时序、测试覆盖、调度约束与交付结构。

如果修改特征或模型设置，需要移走旧的 `results/params_*.json`、`results/cv_*.csv`、`results/test_*.csv`、`results/predictions_*.parquet`、`results/learning_curves.csv` 和调度检查点，避免继续使用旧结果。修改调度设置后移走 `results/dispatch_detail.csv` 和 `results/dispatch_summary.csv` 再运行第五部分。原始下载文件无需重下。

## 五个人如何分工

每人负责对应编号的 Notebook 和报告章节；第三部分输出预测，第四和第五部分读取同一套预测进行比较。真实姓名没有提供，交付物使用 Person 1–5 作为分工标签，不声称某个具体人已经完成工作。报告中的结果来自本项目的实际运行，提交前可由各成员复核、理解并根据课程要求填写姓名。
