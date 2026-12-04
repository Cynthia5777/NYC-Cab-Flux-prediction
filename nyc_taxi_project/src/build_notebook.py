"""Build a five-part reading notebook; implementation stays in source modules."""
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
md('''# NYC Taxi Demand and Vehicle Repositioning
这份 Notebook 按五位组员分工排列。**每一行是某区域的目标小时 t，预测在 t 开始时发布，只使用 t 之前的信息。**

统一使用仓库根目录 `nyc_flux` 的处理逻辑。Yellow 与 HVFHV 是核心分析，Green 是补充。报告也对应以下五部分。

默认阅读模式直接展示已跑好的完整实验和小样例；不要为了查看结果重新下载 13 GB 数据。完整重跑命令见 `README_中文.md`。本文件可从头运行，缓存不存在时仍能查看所有已提交的表格和讲解。''')
md('''## 1. Data Collection & Preprocessing — Person 1
**输入：** TLC 2023–2024 年每月 Yellow、Green、HVFHV 行程；组员已生成的区域×小时表；行政区天气与区域资料。

**工作：** 统一时间、检查断档、保留零值、区分缺测与低需求。**输出：** 可追溯的数据表、缺测规则、Green 行程类型与运营范围审计。''')
code('''from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
if not (ROOT / 'src').exists():
    ROOT = ROOT / 'nyc_taxi_project'
sys.path.insert(0, str(ROOT / 'src'))
def result(name):
    return pd.read_csv(ROOT / 'results' / name)
def figure(name):
    display(Image(filename=str(ROOT / 'figures' / name)))
display(result('data_audit.csv')[['fleet', 'zone_hours', 'zones', 'valid_pickups']])''')
md('''### 原始数据在哪里？
团队新清洗先去掉完全重复行，以及匹配到正金额记录的 Yellow/Green 负金额冲销；未匹配的负金额记录保留。原始行程下载链接和 SHA256 在 `data/download_manifest.json`；大文件保留本地，不放 GitHub。克隆整个仓库后，根目录 `data/processed/` 已含分析需要的小时表。天气输入是根目录 `weather_hourly_borough.csv`，共六个代表点，并非每个 taxi zone 一个站点。

统一版保留 **263 个区域（包括 EWR）**。2023–2024 的本地钟面网格有 17,544 小时，所以每种车有 4,614,072 行。零单量也保留，避免只研究繁忙区域。普通 FHV 没有加入本次模型。''')
code('''manifest = pd.DataFrame(json.loads((ROOT / 'data/download_manifest.json').read_text()))
display(manifest.groupby('fleet').agg(files=('filename','size'), GB=('bytes',lambda x: x.sum()/1e9)))
weather = pd.read_csv(ROOT.parent / 'data/processed/weather_hourly_borough.csv')
display(weather[['ts','borough','temperature_2m','precipitation','weather_code']].head())''')
md("""### 一步看懂原始行程如何变成小时表
下面用真实 Green 文件中的 1,000 条样例演示分桶计数。完整流程还会做去重、冲销清理、月份/区域过滤和全网格补零；正式模型从未用这个小样例代替全量数据。""")
code("""trips = pd.read_csv(ROOT / 'data/examples/raw_green_sample.csv', parse_dates=['pickup_datetime'])
trips['hour'] = trips.pickup_datetime.dt.floor('h')
small_panel = trips.groupby(['pickup_zone','hour']).size().rename('pickups').reset_index()
display(trips.head())
display(small_panel.head(10))""")
md('''### 黄车断档与夏令时
黄车 2023-09-21 13:00 至 09-25 00:00（不含结束点）共 **83 小时**出现严重断档。我们根据数据形态将其视为疑似记录缺失，尚无 TLC 官方原因确认。目标值不参与训练和评分；被 lag/滚动特征读取的缺测小时，用过去一周同一小时填补，并加 `imputed` 标记。跨车种读取黄车数据时也采用同一规则。

TLC 时间没有时区，无法拆开秋季重复的两个 01:00。统一流程保持纽约本地时间：春季不存在的一小时用过去周值供特征使用；秋季合并小时的计数除以二作为近似；两种小时都不做预测目标。这不是恢复每条行程的精确 UTC 时间。天气已经是纽约本地时间，不再换算。

下面看异常区间与前一周对照。机场单量很低，但并非完全归零。''')
code('''gap = result('september_gap_audit.csv')
summary = gap.groupby('fleet')[['pickups','previous_week','airport_pickups']].sum()
summary['fraction_of_previous_week'] = summary.pickups / summary.previous_week
display(summary)''')
md('''### Green 的零值不能一概解释成“没人打车”
`trip_type=1` 是 Street-hail，`2` 是 Dispatch，其他值单列未知。街招和预约限制不同，因此不按受限区域一概删记录；统一的去重与冲销清理仍然执行。下表审计的是清理前原始行程类型，包含未知区域 ID。

`green_pickup_eligibility`：1 是能明确确认的外行政区非机场子集；0 是 JFK/LGA 街招排除；-1 表示区域级规则尚未解析。Manhattan 全部暂记 -1，**不表示整个 Manhattan 禁止接客**。这是一份保守范围表，不是完整合法区域地图。预测仍覆盖全部 263 区。''')
code('''display(result('green_trip_type_summary.csv'))
eligibility = result('green_eligibility.csv')
display(eligibility.groupby(['green_pickup_eligibility','reason']).size().rename('zones').reset_index())''')
md('''## 2. Feature Engineering — Person 2
**输入：** 第一部分的小时表与天气。**工作：** 生成过去信息与已知日历特征。**输出：** 目标 `target_log=log(1+pickups)` 和模型特征。

例如预测 10:00–11:00：`lag_1` 读取 09:00–10:00 单量，`lag_24` 读取昨日 10:00–11:00；小时与节假日是预先知道的。

特征包括区域、行政区、日历与三档节日、1/2/3/24/168 小时 lag、3/24 小时滚动均值、同周小时均值、邻区需求、天气、近期下车量、拥堵和跨车种需求。计数特征在 `nyc_flux` 内已取 log1p，不再重复取对数。''')
code('''catalog = json.loads((ROOT / 'results/feature_catalog.json').read_text())
display(pd.DataFrame([{'fleet': k, 'combined_features': len(v['combined']),
                      'own_features': len(v['own']), 'eligible_rows': v['eligible_rows']}
                     for k,v in catalog.items()]))
example = pd.read_csv(ROOT / 'data/examples/features_yellow_zone161.csv', parse_dates=['time'])
display(example[['time','zone','pickups','target_log','lag_1','lag_24','imputed']].head())
assert np.allclose(example.target_log, np.log1p(example.pickups))''')
md("""下面在没有缺测的小时样例里手算 `lag_1`，并核对完整流程生成的同一列。`shift(1)` 把上一行的单量移到当前目标行，因此不会读到当前目标的答案。""")
code("""hourly = pd.read_csv(ROOT / 'data/examples/hourly_yellow_zone161.csv', parse_dates=['time'])
hourly = hourly.sort_values('time')
hourly['lag_1_demo'] = np.log1p(hourly.pickups.shift(1))
check = example.merge(hourly[['time','lag_1_demo']], on='time')
assert np.allclose(check.lag_1, check.lag_1_demo)
display(check[['time','pickups','lag_1','lag_1_demo']].head())""")
md('''### 天气是三类独立信息
`weather_type` 是天气类别；`temp_c` 是数值气温；`precip_mm` 是数值降水量。天气类别从 WMO 代码映射成晴、多云（含雾）、毛毛雨、雨、雪。线性/Lasso/随机森林对类别做 one-hot，XGBoost 使用原生类别。

数值天气还包括三小时降水、雪量、风速和湿度，均来自过去时点。天气源是 Open-Meteo 历史再分析，不能把它说成实时站点观测；滞后处理也不证明最终档案在当时已经发布。

拥堵沿用组员的新 `zone_rel_speed`：只读取上一小时已经下车的行程，比较速度与过去六周同一时刻的中位基准；正值表示比平常慢。稀疏区域向本行政区速度收缩。已知缺测按来源分别修复后再合并，避免缺失的 Yellow 改变车种组成。完成行程的速度仍可能偏向较短、较快行程，归一化不保证消除这种偏差。''')
code('''from part2_features import WEATHER_TYPES, WMO_GROUP
weather_demo = example[['time','temp_c','precip_mm','weather_type']].copy()
weather_demo['label'] = weather_demo.weather_type.map(WEATHER_TYPES)
display(weather_demo.head(8))
display(pd.get_dummies(weather_demo.label, prefix='weather', dtype=int).head(8))''')
md("""### 组员更新的三档节日
`holiday_federal`、`holiday_partial_closure`、`holiday_eve_period` 在两年中分别覆盖 18、16、18 天。前者是广泛放假的联邦节日子集，并非全部联邦节日；哥伦布日和退伍军人节归入 partial，工作日的部分宗教/文化节日也并入 partial。

三档默认进入主实验。UN 大会、Gridlock 和大型活动属于 `special_events`，默认不进入，只在单独的探索性增减实验中比较。下面的数字直接来自组员日期表，而非手抄截图。""")
code("""display(result('holiday_counts.csv').rename(columns={'Unnamed: 0':'feature'}))
display(result('calendar_dates.csv').query('holiday_partial_closure == 1')[['date','holiday_partial_closure']])""")
md("""### 区域评分范围
同时报告全部 263 区、去掉团队指定六个低活跃区域、以及在 2023 年上半年平均每小时至少一单的区域。六区名单的筛选参考了两年数据，因此我们把它作为补充诊断，主调参仍用全区域误差；不要把它说成完全预先确定的筛选。""")
md('''### 两套输入，公平比较
Combined 在自身历史上加入另一车种过去需求；Yellow 使用 HVFHV，HVFHV 使用 Yellow，Green 使用 HVFHV。Own 去掉跨车种数值及其缺测信息，保留自身缺测标记；Yellow/HVFHV 的拥堵也只用自己的行程。Green 没有本车种速度源，所以 Own 去掉拥堵项。两者使用相同训练样本、超参数和测试行，比较的是信息范围。

特征生成代码：`src/part2_features.py` 调用根目录 `nyc_flux/features.py`。查看示例足以理解含义；完整矩阵由重跑命令生成。''')
md('''## 3. Model Training & Cross Validation — Person 3
**输入：** 特征与 log1p 目标。**工作：** 先调参，再按时间扩展训练。**输出：** 五种模型、五折验证、2024 最终预测。

模型依次为 HistoricalMean、LinearRegression、Lasso、RandomForest、XGBoost。HistoricalMean 与组员流程一致，先按区域×星期×小时平均 **log1p 目标**，不是平均原始单量。额外展示一周前同小时的 SeasonalNaive。

2023 年 6 月用于小规模调参，7–11 月各自作为一折验证；2024 全年只做最后测试。继承组员默认的 168 小时训练间隔：每折训练结束于验证开始前七天，1 月第一周作为特征预热。日历边界不随机打乱，训练区间内部可固定种子抽样。

调参最多 120,000 条训练行；正式回归/树模型最多 250,000 条。验证与测试使用全部合格行，HistoricalMean 使用全部训练行。滚动测试可以使用预测小时之前已经发生的 2024 单量，但不重新拟合模型。''')
code('''folds = []
for month in range(7,12):
    start = pd.Timestamp(2023,month,1)
    folds.append({'fold': month-6, 'training_start': '2023-01-08',
                  'training_end_exclusive': start-pd.Timedelta(hours=168),
                  'validation_start': start})
display(pd.DataFrame(folds))
cv = result('cross_validation.csv')
display(cv.groupby(['fleet','model'])[['RMSLE','MAE','MASE']].mean().round(4))''')
md("""### 训练代码的最小例子
这个教学例子只取一个区域的前两天拟合、第三天演示预测，说明 `fit` 与 `predict` 怎样衔接。样本太小，输出不进入报告，也不用于挑选正式模型。完整实验采用上面的五折时间划分。""")
code("""from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
columns = ['lag_1','lag_24','hour']
mini_train = example[example.time < '2023-01-10']
mini_test = example[example.time >= '2023-01-10']
mini_model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LinearRegression())
mini_model.fit(mini_train[columns], mini_train.target_log)
mini_prediction = mini_model.predict(mini_test[columns])
print('仅教学样例的 log RMSE:', np.sqrt(np.mean((mini_prediction-mini_test.target_log)**2)))""")
md('''### Lasso 与 Boosting 参数怎么解释？
Lasso 的 alpha 越大，对系数收缩越强；过大会欠拟合。我们比较 0.0001/0.001/0.01/0.1。线性模型先在本折训练集拟合填补、标准化和 one-hot。

XGBoost 每棵新树拟合剩余误差；learning_rate 缩小每次更新。树数控制更新次数，depth 限制交互复杂度；min_child_weight 控制叶节点 Hessian 总量的下限，在平方误差下与样本量相关。subsample 与 colsample_bytree 随机选行/列；reg_alpha、reg_lambda 分别惩罚叶子权重的 L1/L2 大小。实验逐项改变参数，不是穷举所有组合，按六月 **RMSLE 最小**选择配置。''')
code('''tuning = pd.concat([result(f'tuning_{f}.csv') for f in catalog], ignore_index=True)
display(tuning[['fleet','model','variant','RMSLE','MAE','train_seconds']])
params = {f: json.loads((ROOT / f'results/params_{f}.json').read_text()) for f in catalog}
display(params)''')
md('''完整训练在 `src/part3_models.py`。默认不在阅读 Notebook 中触发几十次模型拟合；需要重跑时从仓库根目录执行：
```
python nyc_taxi_project/src/run_pipeline.py --stage all
```
旧结果不能混入新配置：改了特征或模型后，先另存并移走 `results` 中的模型指标、参数、预测缓存，再重跑。''')
md('''## 4. Evaluation & Comparative Experiments — Person 4
**输入：** 2024 实际单量与已冻结的模型预测。**工作：** 看总体、分组、繁忙时段、跨车种增益与计算开销。**输出：** 误差表和图。

`RMSLE` 等于 **log1p 目标的 RMSE**；`MAE_log` 是同尺度 MAE。`MAE` 和 `RMSE` 使用原始单量，单位是每区域每小时的单量。`MASE` 用 log 尺度 MAE 除以训练区间的一周季节基线绝对误差，不能和原始单量 MASE 混用。值小于 1 表示低于该训练误差尺度，并不自动表示优于测试集的季节基线。''')
code('''test = result('test_metrics.csv')
display(test[['fleet','model','RMSLE','MAE_log','MASE','MAE','RMSE']].round(4))
figure('model_comparison.png')''')
md('''下面用一个小时的 Yellow 预测手算误差。这个小文件是 2024-01-15 08:00 的全部 263 个区域；可先理解公式，再看全年表格。''')
code('''p = pd.read_csv(ROOT / 'data/examples/predictions_yellow_2024-01-15_08.csv')
error = p.XGBoost - p.pickups
print('Count MAE:', np.abs(error).mean())
print('Count RMSE:', np.sqrt(np.mean(error**2)))
print('Log RMSE:', np.sqrt(np.mean((np.log1p(p.XGBoost)-np.log1p(p.pickups))**2)))
display(p[['zone','pickups','XGBoost','HistoricalMean']].head())''')
md('''### 分组与结构性零值
按行政区、目标小时、观测需求档位拆开误差。Green 另外按接客范围和正需求/零需求拆分。正需求分组依赖事后观测，只用于诊断，不能筛选训练样本、选取预测时刻或作为特征。

繁忙小时以 2023 年合格小时全市单量的 95% 分位数作为固定阈值，检查 2024 超阈值小时。''')
code('''groups = result('group_errors.csv')
display(groups[(groups.fleet=='green') & (groups.model=='XGBoost') &
               groups.dimension.isin(['pickup_eligibility','nonzero_diagnostic'])]
        [['dimension','group','rows','RMSLE','MAE']])
display(result('busy_periods.csv')[['fleet','model','busy_hours','RMSLE','MAE']])
figure('hour_errors.png')''')
code("""display(test[['fleet','model','RMSLE_all','RMSLE_excl_empty','RMSLE_busy']].round(4))
display(result('special_event_ablation.csv'))""")
md('''### 加上另一车种到底有没有用？
表中 Combined−Own MAE 是每天误差差值的等权平均，为负才表示误差下降。置信区间使用 1,000 次按天重抽样，模型固定；它包含同日相关性，但没有覆盖重新训练的不确定性。不能把相关性说成因果，也不能把未经复核的“天气提升 0.15%”写成我们的实验结论。''')
code('''display(result('cross_fleet_bootstrap.csv'))
display(pd.read_csv(ROOT / 'results/cross_fleet_residual_correlation.csv', index_col=0))
display(test[['fleet','model','train_rows','train_seconds','prediction_seconds','peak_rss_mb']])
figure('learning_curves.png')''')
md('''学习曲线固定十一月验证区间，只改变训练样本数（25k/75k/250k）。RSS 是整个进程的内存，包括已载入的数据和本地库；并非模型单独大小。HistoricalMean 只记拟合后的快照，其他模型采样记录峰值。运行时间受机器负载影响。''')
md('''## 5. Vehicle Repositioning Optimization — Person 5
**输入：** 各区预测需求、假设的可用车辆、移动成本。**工作：** 解运输线性规划，并按真实需求评分。**输出：** 移动车辆方案、未满足需求与实际情景成本。

令 x(i,z) 是从 i 分配到 z 的车，u(z) 是未满足预测需求：

**最小化** Σ c(i,z)x(i,z)+ρΣu(z)，满足每个出发地分配量不超过供给、每个目的地到车量+u 不低于需求、所有变量非负。

六个团队指定低活跃区域在调度中设为零供给、零需求；这是一项情景范围约束，不表示从稀少记录就能判断当地法律。每辆车一小时最多服务一单。只允许距离不超过 8 km 的最多 12 个近邻（含自己），距离用区域中心直线距离。每公里 $2、每未满足单 $20 都是情景假设。车辆供给并非数据中的真实空闲库存：基准取训练历史预测总量的 80%，位置由上一小时下车和历史需求分配。

Green 用 `green_dispatch_subset` 限制目的地，同时限制实际服务评分；未分配车辆即使停在范围外，也不会被算成合法服务。该实验研究外行政区明确子集内的混合需求，不代表完整 Green 街招/预约运营。''')
code('''from part5_optimization import transport_network, solve_dispatch
# 两个区域：A 有两辆车、B 需要两辆；距离 2.5 km。
network = transport_network(np.array([[0.,2.5],[2.5,0.]]))
plan = solve_dispatch(np.array([0,2]), np.array([2,0]), network, rho=20)
print('移动成本:', plan['move_cost'], '；如果不动，两单未服务成本:', 2*20)
print('调度后各区可用车:', plan['available'])''')
md('''### 用同一批小时比较运营结果
预先选每月 15 日 02/08/14/20 点，共 48 小时；各模型用相同供给和成本。NoReposition 原地不动；Oracle 事先知道真实需求，只有比较下界的意义。

实际情景成本 = 移动成本 + ρ×实际未服务单量。比较预测模型时，不仅看误差最小者，也看成本最小者，二者目标可能不同。需求向上取整、缺单的单边惩罚，都可能改变排名。''')
code('''dispatch = result('dispatch_summary.csv')
base = dispatch[dispatch.scenario=='base']
display(base[['fleet','model','forecast_MAE','realized_cost','service_rate','regret']].round(3))
figure('dispatch_costs.png')''')
code('''for fleet in catalog:
    policies = base[(base.fleet==fleet) & ~base.model.isin(['Oracle','NoReposition'])]
    print(fleet, '同48小时 MAE 最优:', policies.loc[policies.forecast_MAE.idxmin(),'model'],
          '运营成本最优:', policies.loc[policies.realized_cost.idxmin(),'model'])
display(dispatch[dispatch.model=='XGBoost'][['fleet','scenario','realized_cost','service_rate']])
display(result('example_dispatch_flows.csv').query('origin != destination').head(10))''')
md('''**结论边界：** 这些是可复现的历史预测与假设供给下的运输实验，不是实际运营节省。道路通行时间、真实空闲车辆、预约规则细节、天气发布时刻和预测不确定性都需要后续数据。

**提交前分工：** 每人讲清自己部分的输入、处理、输出与一项限制；全组一起确认报告表格。报告与本 Notebook 的五部分对应，全部数值来自 `results/`，不用手动抄旧版本结果。''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'}})
nbf.write(nb,ROOT/'NYC_Taxi_Project.ipynb')
print('Built',len(cells),'cells')
