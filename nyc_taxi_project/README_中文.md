# 小组统一版：先看这里

## 文件在哪里

请克隆**整个仓库**。这一版依赖根目录 `nyc_flux/` 和 `data/processed/`，不要只下载 `nyc_taxi_project/` 子文件夹。

- [NYC_Taxi_Project.ipynb](NYC_Taxi_Project.ipynb)：五部分中文讲解，已保存实际运行输出。
- [NYC_Taxi_Report.pdf](NYC_Taxi_Report.pdf)：英文报告，同样五部分。
- [NYC_Taxi_Report.docx](NYC_Taxi_Report.docx)：可编辑报告。
- [results/](results/)：完整实验数字；[data/examples/](data/examples/)：便于阅读的小样例。
- [根目录小时数据](../data/processed/)：统一的区域×小时表；[天气原始输入表](../data/processed/weather_hourly_borough.csv)。

五人依次负责：数据整理、特征、模型与交叉验证、评估比较、车辆调度。每人先读对应 Notebook 段落，再看 `src/part1_data.py` 到 `src/part5_optimization.py` 的实现。

## 本版口径

本轮统一输入锁定到组员主分支 `ce629ca`（包含新节日、已完成行程拥堵、去重与冲销清理）。`results/environment.json` 保存数据、代码哈希和软件版本。

- 核心 Yellow + HVFHV；Green 补充。使用 2023–2024 每个月数据，普通 FHV 不进本次模型。
- 263 个 zone，包括 EWR；每车种 4,614,072 个原始 zone-hour。早期预热、疑似缺测和 DST 异常目标不参与拟合/评分。
- 直接调用组员 `nyc_flux`。天气使用六个代表点的 Open-Meteo 再分析，已经是纽约当地时间，不二次换算。天气类别、气温、降水分开。
- Yellow 2023-09-21 13:00 至 09-25 00:00 的 83 小时作为疑似缺测；过去周填补只用于特征，目标不填补，跨车种同样处理。
- 春季缺小时、秋季重复小时沿用团队近似：特征季节填补/计数减半，目标排除。不能还原每条行程的真实时区。
- 拥堵使用组员新 `zone_rel_speed`：上一小时已结束行程的速度，相对于过去六周同一时刻的中位数。Own-only 也限制拥堵来源，防止隐含跨车种数据。
- 节日更新为 `holiday_federal/holiday_partial_closure/holiday_eve_period`，覆盖 18/16/18 天；特殊事件默认排除，单列探索性增减实验。
- 同时报告全区域、排除团队六个低活跃区、2023 上半年预定繁忙区的误差。六区列表参考过测试年，因此只作补充诊断；调参仍用全部区域。
- 五折扩展窗口，继承团队 168 小时训练间隔。六月调参，七至十一月验证，2024 全年滚动测试；固定模型，只更新过去已观测特征。
- HistoricalMean 平均 log1p 单量；`RMSLE` 就是 log 目标的 RMSE，`MASE` 也在 log 尺度。`MAE/RMSE` 另列原始单量尺度。
- Green 不按接客范围删除观测（仍做统一去重与冲销清理）；trip_type 街招/派单/未知单独审计。接客范围 1/0/−1 表示明确子集/街招排除/未知。Manhattan 未做完整边界解析，−1 不等于禁止。
- Green 调度只使用明确的外行政区非机场子集，预测和实际服务评分都执行限制；没有声称覆盖完整 Green 合法运营范围。
- 只报告本次真实实验数字，不沿用未经匹配实验复核的“天气提升 0.15%”。

## 只读与复现

用 Jupyter 打开 Notebook，从第一格运行即可读取已提交的表、图与小样例。默认不会启动大规模下载或训练。

在仓库根目录安装：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r nyc_taxi_project/requirements.txt notebook
jupyter notebook nyc_taxi_project/NYC_Taxi_Project.ipynb
```

如本机只有 JupyterLab，使用 `jupyter lab`；也可以在 VS Code 选择该 Python 环境打开 Notebook。Apple Silicon 上 XGBoost 可能还需要系统 OpenMP 库。

完整实验可直接从根目录已提交的小时表重算，不需要再下载原始行程：

```bash
python nyc_taxi_project/src/run_pipeline.py --stage all
```

阶段参数：`data`、`features`、`models`、`evaluation`、`optimization`。`resume` 从模型阶段继续。训练检查点会复用：**修改特征/模型时，先把旧 `results/` 另存移走，再从 `all` 重跑，不能把两套结果混起来。输入或实现哈希改变时，程序会拒绝复用旧检查点。** `data` 阶段会重新生成范围表和输入校验。

全部回归/树模型正式拟合最多抽样 250,000 条训练行，六月调参最多 120,000；验证/测试不抽样。默认并行两个车种任务（`--jobs 1` 可降低内存使用）；完整重跑需要时间和数 GB 内存。每车种 2024 有 2,309,666 个有效测试 zone-hour。

交叉验证日志里的“unknown categories”主要来自首次出现的验证月份：线性编码器只用训练月份拟合，把未知月份编码为全零；这是预期处理，不是运行失败。

## 原始行程与天气

72 个原始 Parquet 共约 13 GB，下载清单在 [data/download_manifest.json](data/download_manifest.json)。GitHub 不存这些大文件、特征矩阵、逐行预测缓存或模型二进制。

```bash
python nyc_taxi_project/src/download_data.py
python scripts/aggregate_hourly.py --help
python nyc_taxi_project/src/audit_data.py --raw data/raw
```

下载脚本使用团队结构 `data/raw/<service>/`。按根目录 [data/README.md](../data/README.md) 的步骤从原始行程重建小时表，并执行 `scripts/aggregate_dropoff_speed.py` 生成已结束行程速度源。

天气输入、来源脚本、校验值见 [data/external/README.md](data/external/README.md)。该 CSV 是 API 结果整理后的输入表，不是原始 JSON，也不是实时站点观测。

## 重新生成展示文件

完成实验后：

```bash
python nyc_taxi_project/src/export_examples.py
python nyc_taxi_project/src/build_notebook.py
python nyc_taxi_project/src/execute_notebook.py
python nyc_taxi_project/src/build_report.py
python nyc_taxi_project/src/verify_project.py --completed
```

报告生成 Word；PDF 使用能正确排版 Word 的软件导出。提交包脚本包含团队源码与已聚合数据，排除 13 GB 原始行程。调度供给和成本是模拟假设，结果不能说成已实现的运营节省。
