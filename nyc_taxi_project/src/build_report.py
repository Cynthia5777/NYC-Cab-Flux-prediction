"""Create the five-section report exclusively from completed experiment outputs."""
from pathlib import Path
import json,subprocess,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from part1_data import ROOT,FLEETS

NOTES=[]

def paragraph(doc,text,note=None):
    p=doc.add_paragraph(text)
    if note:
        marker=f'[[SOURCE_{len(NOTES)+1}]]';p.add_run(marker);NOTES.append((marker,*note))
    return p

def table(doc,frame,widths=None,decimals=3):
    frame=frame.copy();t=doc.add_table(rows=1,cols=len(frame.columns));t.autofit=False
    if widths is None:widths=[6.5/len(frame.columns)]*len(frame.columns)
    for column,width in zip(t.columns,widths):column.width=Inches(width)
    for j,col in enumerate(frame.columns):t.rows[0].cells[j].text=str(col)
    for _,record in frame.iterrows():
        cells=t.add_row().cells
        for j,value in enumerate(record):
            cells[j].text=(f'{int(value):,}' if pd.api.types.is_integer_dtype(frame.iloc[:,j].dtype) and not pd.isna(value) else f'{value:,.{decimals}f}' if isinstance(value,(float,np.floating)) and np.isfinite(value)
                           else '—' if pd.isna(value) else f'{value:,}' if isinstance(value,(int,np.integer)) else str(value))
    for i,row in enumerate(t.rows):
        for j,cell in enumerate(row.cells):
            cell.width=Inches(widths[j]);tcpr=cell._tc.get_or_add_tcPr()
            borders=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                b=OxmlElement('w:'+edge);b.set(qn('w:val'),'single');b.set(qn('w:sz'),'4');b.set(qn('w:color'),'D9D9D9');borders.append(b)
            tcpr.append(borders)
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E7E6E6' if i==0 else ('F7F7F7' if i%2==0 else 'FFFFFF'));tcpr.append(shade)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
                for r in p.runs:r.font.name='Times New Roman';r.font.size=Pt(10);r.bold=(i==0)
                if i and pd.api.types.is_number(frame.iloc[i-1,j]):p.alignment=2
        trpr=row._tr.get_or_add_trPr()
        no=OxmlElement('w:cantSplit');trpr.append(no)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for p in t.rows[0].cells[0].paragraphs:p.paragraph_format.keep_with_next=True
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

def caption(doc,text):
    p=doc.add_paragraph(text);p.paragraph_format.keep_with_next=True
    for r in p.runs:r.italic=True;r.font.size=Pt(10)

def picture(doc,path,description):
    caption(doc,description);doc.add_picture(str(path),width=Inches(6.5))

def heading(doc,text,level=2):
    p=doc.add_heading(text,level=level)
    if level==1 and not text.startswith('1.'):p.paragraph_format.page_break_before=True

def report_figures(test,dispatch,learning,groups):
    plt.rcParams.update({'font.size':10,'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                         'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    fig,ax=plt.subplots(figsize=(6.5,3.1))
    names=['HistoricalMean','LinearRegression','Lasso','RandomForest','XGBoost','XGBoostOwn']
    for i,name in enumerate(names):
        values=[]
        for fleet in FLEETS:
            sub=test[test.fleet==fleet].set_index('model');values.append(sub.loc[name,'MAE']/sub.loc['SeasonalNaive','MAE'])
        ax.bar(np.arange(3)+(i-2.5)*.12,values,width=.115,label=name)
    ax.axhline(1,color='black',lw=.8,ls='--');ax.set(xticks=range(3),xticklabels=['Yellow','Green','HVFHV'],ylabel='MAE / test seasonal-naive MAE')
    ax.legend(fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.30),frameon=False);fig.tight_layout();fig.savefig(ROOT/'figures/report_accuracy.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,3.1))
    sub=groups[(groups.fleet=='yellow')&(groups.dimension=='hour')].copy();sub['group']=sub['group'].astype(int)
    for name in ['HistoricalMean','RandomForest','XGBoost','SeasonalNaive']:
        s=sub[sub.model==name].sort_values('group');ax.plot(s['group'],s.MAE,label=name)
    ax.set(xlabel='Local hour',ylabel='Yellow-taxi MAE',xticks=[0,4,8,12,16,20,23]);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(ROOT/'figures/report_hours.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.1))
    for name in ['LinearRegression','Lasso','RandomForest','XGBoost']:
        s=learning[(learning.fleet=='yellow')&(learning.model==name)].sort_values('requested_rows')
        axes[0].plot(s.requested_rows,s.MAE,'o-',label=name);axes[1].plot(s.requested_rows,s.train_seconds,'o-',label=name)
    axes[0].set(xscale='log',ylabel='November MAE',xlabel='Training rows');axes[1].set(xscale='log',yscale='log',ylabel='Training seconds',xlabel='Training rows')
    from matplotlib.ticker import NullFormatter
    for axis in axes:
        axis.set_xticks([25000,75000,250000],labels=['25k','75k','250k'])
        axis.xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(ROOT/'figures/report_learning.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.5,3.2))
    names=['NoReposition','SeasonalNaive','HistoricalMean','RandomForest','XGBoost','Oracle']
    for i,name in enumerate(names):
        values=[]
        for fleet in FLEETS:
            s=dispatch[(dispatch.fleet==fleet)&(dispatch.scenario=='base')].set_index('model')
            values.append(s.loc[name,'realized_cost']/s.loc['NoReposition','realized_cost'])
        ax.bar(np.arange(3)+(i-2.5)*.12,values,width=.115,label=name)
    ax.set(xticks=range(3),xticklabels=['Yellow','Green','HVFHV'],ylabel='Realized cost / no-reposition cost');ax.legend(ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.30),frameon=False)
    fig.tight_layout();fig.savefig(ROOT/'figures/report_dispatch.png');plt.close(fig)

def main():
    audit=pd.read_csv(ROOT/'results/data_audit.csv');manifest=pd.read_json(ROOT/'data/download_manifest.json')
    test=pd.read_csv(ROOT/'results/test_metrics.csv');cv=pd.read_csv(ROOT/'results/cross_validation.csv')
    learning=pd.read_csv(ROOT/'results/learning_curves.csv');groups=pd.read_csv(ROOT/'results/group_errors.csv')
    busy=pd.read_csv(ROOT/'results/busy_periods.csv');cross=pd.read_csv(ROOT/'results/cross_fleet_bootstrap.csv')
    dispatch=pd.read_csv(ROOT/'results/dispatch_summary.csv')
    assert len(test)==21 and len(cv)==75 and len(learning)==45 and len(dispatch)==108
    report_figures(test,dispatch,learning,groups)
    doc=Document();section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Inches(1)
    for name in ['Normal','Title','Heading 1','Heading 2','Heading 3','Caption']:
        style=doc.styles[name];style.font.name='Times New Roman';style.font.color.rgb=RGBColor(0,0,0)
        fonts=style.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme','csTheme']:
            fonts.attrib.pop(qn('w:'+attr),None)
        for attr in ['ascii','hAnsi','eastAsia','cs']:fonts.set(qn('w:'+attr),'Times New Roman')
        style.font.size=Pt(12 if name=='Normal' else 18 if name=='Title' else 15 if name=='Heading 1' else 12)
        style.paragraph_format.line_spacing=1.1;style.paragraph_format.space_after=Pt(6)
        if name.startswith('Heading'):style.paragraph_format.space_before=Pt(12);style.paragraph_format.keep_with_next=True
    for b in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):b.set(qn('w:val'),'nil')
    footer=section.footer.paragraphs[0];footer.alignment=1
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    doc.add_heading('NYC Taxi Demand and Repositioning',0)
    paragraph(doc,'IEOR 4525 project report | 2023–2024 data | Five-part team structure'.replace(' | ','\n'))
    winners=test.loc[test.groupby('fleet').MAE.idxmin()]
    intro='This study evaluates next-hour taxi-zone demand forecasts and their operational value in a vehicle-repositioning simulation. '
    intro+='The lowest 2024 MAE is achieved by '+', '.join(f'{r.model} for {r.fleet} ({r.MAE:.3f})' for r in winners.itertuples())+'. '
    intro+='All reported empirical results come from executed code. The five sections below correspond directly to the five notebook sections and team responsibilities.'
    paragraph(doc,intro)

    heading(doc,'1. Data Collection & Preprocessing',1)
    paragraph(doc,'Person 1 responsibility: source acquisition, quality controls and complete hourly panels.')
    paragraph(doc,'We downloaded all 24 monthly files for each of Yellow Taxi, Green Taxi and High Volume For-Hire Vehicle (HVFHV) trips. Ordinary FHV is a different dataset and is outside the chosen scope. The study uses pickup/dropoff timestamps and taxi-zone identifiers; fares and passenger counts do not define the target.',
        ('New York City Taxi and Limousine Commission, “TLC Trip Record Data,” monthly files for 2023–2024 and taxi-zone lookup/boundaries, accessed December 3, 2026.',
         'TLC Trip Record Data','https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page'))
    totals=audit.groupby('fleet')[['raw_rows','valid_pickups','invalid_duration_rows']].sum().reset_index()
    totals['GB']=totals.fleet.map(manifest.groupby('fleet').bytes.sum()/1e9)
    caption(doc,'Table 1. Full-source counts before model sampling. Invalid-duration records may still contribute valid pickups.')
    table(doc,totals.rename(columns={'fleet':'Fleet','raw_rows':'Raw trips','valid_pickups':'Valid NYC pickups','invalid_duration_rows':'Invalid duration'}),[.65,1.35,1.5,1.65,1.35])
    paragraph(doc,f'The manifest contains 72 verified Parquet files totaling {manifest.bytes.sum()/1e9:.2f} GB and {manifest.rows.sum():,} records. SHA-256 hashes, exact URLs and row counts are included in data/download_manifest.json. Each monthly file is scanned independently using projected columns, then cached as small hourly aggregates. This bounds memory without sampling the underlying trip population.')
    heading(doc,'1.1 Cleaning rules and panel construction')
    paragraph(doc,'A pickup must fall within the calendar month named in its file and have a zone in one of the five NYC boroughs. Newark, unknown and unavailable locations are excluded, leaving 262 zones. We do not deduplicate identical four-field records: simultaneous distinct trips can share timestamps and zones, and the data lack a universal trip ID. Missing zone-hours are filled with zero, so low-demand zones remain represented.')
    paragraph(doc,'For completion-based predictors only, a trip must have a valid destination and a positive duration no greater than 180 minutes. The three-hour ceiling is a permissive local-trip screen against extreme timestamp errors, although it can exclude genuine long journeys. A suspicious duration does not remove an otherwise valid pickup. Dropoffs are indexed at completion time and can cross into the next month. Thus an ongoing trip cannot reveal its future realized duration to an earlier forecast. Excluded counts are recorded in results/data_audit.csv.')
    paragraph(doc,'The panel has 4,596,528 zone-hour rows per fleet (17,544 civil hours × 262 zones). Source timestamps lack UTC offsets. We retain local civil-hour bins and exclude the two daylight-saving transition dates in each year from modeling and scoring. The first 168 hours of 2023 provide lag warm-up. Weekly lags align by local clock; around DST they are not always exactly 168 elapsed hours. Autumn duplicated-hour information is not recoverable. The remaining lag windows may still reflect the transition, a limitation of this treatment.')
    heading(doc,'1.2 External data and reproducibility')
    paragraph(doc,'Weather comes from NOAA Central Park station 72505394728. We use temperature and one-hour precipitation with valid quality flags, convert UTC observations to New York time, and retain missingness indicators. The original NOAA access endpoint had migrated, so the files were retrieved from NOAA’s public Global Hourly S3 archive.',
        ('NOAA National Centers for Environmental Information, “Global Hourly – Integrated Surface Database,” Central Park station 72505394728, 2023–2024.',
         'Global Hourly – Integrated Surface Database','https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database'))
    paragraph(doc,'The package includes a five-part executable notebook, modular Python sources, dependency versions, cached results and verification checks. Random seed 4525 is fixed. Three CPU threads are used for model fitting. Raw trips are stored separately because of their size. The current TLC geometry snapshot is static and was retrieved in 2026; historical boundary revisions are not reconstructed. Zero-filling assumes an absent trip record means no pickup; source reporting gaps cannot be distinguished from true zero demand using these files alone.')

    heading(doc,'2. Feature Engineering',1)
    paragraph(doc,'Person 2 responsibility: build the response and predictors with explicit information timing.')
    paragraph(doc,'For zone z and target hour t, the response is y(z,t) = log(1 + pickups(z,t)). The forecast is issued at the beginning of t. Every trip-derived predictor ends before t, assuming an operational stream would make past events available promptly. Monthly public releases support retrospective research, not live deployment by themselves.')
    feature_rows=[
      ['Spatial','Zone, borough, projected centroid','Static; four nearest centroids define neighbors'],
      ['Calendar','Hour, weekday, month, federal holiday','Known in advance; US federal observance calendar'],
      ['Demand lags','1, 2, 3, 24 and 168 civil hours','Previous hours only'],
      ['Rolling means','3, 24 and 168 hours','Shift by one hour before rolling'],
      ['Trends','3h mean − 24h mean; lag1 − lag24','Short-term change relative to daily context'],
      ['Nearby demand','Four-neighbor mean at t−1','Geographic proximity, not road adjacency'],
      ['Weather','Temperature, precipitation, missing flag','Observations delayed two hourly bins'],
      ['Recent completions','Dropoffs at t−1 and over past 3h','Completed trips only'],
      ['Congestion proxy','Mean completed-trip duration over 3h','Duration-weighted by number of completed trips'],
      ['Other fleets','Other-fleet lags 1, 24 and 168','Six added predictors for each target fleet']]
    table(doc,pd.DataFrame(feature_rows,columns=['Family','Variables','Availability / interpretation']),[1.,2.5,3.])
    heading(doc,'2.1 Window choices and missing values')
    paragraph(doc,'Three hours smooth short-term noise while remaining responsive; 24 hours summarize a daily cycle; 168 hours summarize a weekly cycle. The trend contrasts distinguish rapid changes from the broader demand level. Four nearest centroids provide a simple, deterministic local-demand signal. These choices are fixed before testing, not optimized on 2024 outcomes. Centroid proximity can connect zones across water and does not describe feasible routes.')
    weather=pd.read_parquet(ROOT/'data/processed/weather_hourly.parquet')
    paragraph(doc,f'Weather has {weather.temperature_lag2.notna().mean():.2%} temperature coverage and {weather.precipitation_lag2.notna().mean():.2%} precipitation coverage across the study grid after lagging. Temperature is carried forward for at most six hours, then missing values remain missing. Precipitation is not imputed as zero. A two-bin lag adds reporting tolerance but does not prove that all historical observations were available in their final archived form at that time.')
    paragraph(doc,'Imputation medians and numeric scales are learned only from each training sample. XGBoost handles numeric missing values directly. Linear regression and Lasso use signed-log numeric transforms followed by standardization, reducing skew while preserving negative trends and below-zero temperatures. Categorical columns use one-hot indicators with a reference category dropped. The random forest uses category codes and coordinates; numeric ordering of zone labels is a limitation. XGBoost uses fixed domain categories with native categorical splits. One Central Park weather station approximates citywide conditions and cannot capture all local precipitation differences.')
    heading(doc,'2.2 Leakage and cross-fleet design')
    paragraph(doc,'At each test hour, earlier realized 2024 observations may enter the lag features. This is valid rolling one-hour forecasting; it is not a forecast of the entire year made on December 31, 2023. No model is refit on 2024 labels. The own-fleet model uses its own demand history, completions, spatial and weather predictors. The combined model adds the other two fleets’ lagged demand while keeping the target, training rows and model settings unchanged.')
    paragraph(doc,'Automated checks compare stored lag columns against the exact prior rows of the complete zone-hour panel and confirm that completion-time predictors use previous-hour dropoffs. This validates time alignment; it does not establish that a production data feed would have zero delay.')

    heading(doc,'3. Model Training & Cross Validation',1)
    paragraph(doc,'Person 3 responsibility: fit the required sequence of models, select settings without test leakage, and produce predictions.')
    table(doc,pd.DataFrame([
        ['Historical mean','Arithmetic mean pickups by zone × weekday × hour; fallback to zone mean'],
        ['Linear regression','Least-squares fit to log1p demand using one-hot and scaled numeric features'],
        ['Lasso','Linear regression with L1 coefficient penalty; alpha selected on June'],
        ['Random forest','70 trees, depth 16, minimum leaf 10, 70% bootstrap sample, 80% features'],
        ['XGBoost','Histogram boosting on log1p demand; June parameter sweep'],
        ['Seasonal naive','Additional benchmark: repeat the previous week’s same-hour count']
    ],columns=['Model','Specification']),[1.35,5.15])
    paragraph(doc,'One-hot encoding represents each category as a binary indicator rather than an ordered number. Lasso minimizes squared residual loss plus alpha times the sum of absolute coefficients. Larger alpha increases shrinkage and can set coefficients to zero; the sweep uses 0.0001, 0.001, 0.01 and 0.1.',
        ('scikit-learn developers, “Linear Models,” Lasso formulation and regularization behavior, documentation accessed December 3, 2026.',
         'Linear Models','https://scikit-learn.org/stable/modules/linear_model.html#lasso'))
    heading(doc,'3.1 Temporal protocol and sampling')
    split=[['Tuning','Jan–May 2023','Jun 2023'],['Fold 1','Jan–Jun 2023','Jul 2023'],['Fold 2','Jan–Jul 2023','Aug 2023'],
           ['Fold 3','Jan–Aug 2023','Sep 2023'],['Fold 4','Jan–Sep 2023','Oct 2023'],['Fold 5','Jan–Oct 2023','Nov 2023'],
           ['Final test','Jan–Dec 2023','Jan–Dec 2024']]
    table(doc,pd.DataFrame(split,columns=['Stage','Training interval','Validation / test']),[1.25,2.6,2.65])
    paragraph(doc,'The tuning interval precedes every reported cross-validation fold. MAE in original pickup units selects the June settings. Models then retain those settings across folds and final testing. No random split is applied to the time axis. For laptop feasibility, each fitted regressor uses at most 250,000 rows sampled only from its training interval; tuning uses at most 120,000. Historical means use the full interval. Validation and test rows are not sampled. The test has 2,288,832 rows per fleet: 8,736 eligible hours × 262 zones.')
    paragraph(doc,'To fit Lasso efficiently at a strict tolerance, we center its sparse design through sufficient statistics and factor the Gram matrix into a smaller equivalent design. Scaling preserves the original squared-error objective and L1 penalty. The solution is still Lasso; a numerical equivalence test against a direct scikit-learn fit verifies predictions on a collinear fixture. Iteration counts and duality gaps are retained with the results.')
    paragraph(doc,'Predictions from log-scale regressors are transformed by expm1 and floored at zero. No residual-smearing correction is applied, so they should not be interpreted as unbiased conditional count means. This is consistent with using MAE for selection, but can understate peaks and affect shortage-sensitive decisions. HistoricalMean directly averages counts and therefore uses a different loss-aligned summary.')
    heading(doc,'3.2 Hyperparameter experiments')
    paragraph(doc,'Boosting adds trees sequentially; learning rate scales each new contribution. More trees increase fitting capacity, and depth limits interactions. Minimum child weight requires sufficient summed Hessian in a split child. Row/column subsampling randomizes observations/features. L1 and L2 penalties shrink leaf weights. We vary these individually around a fixed baseline; interactions between settings are not exhaustively searched.',
        ('XGBoost developers, “XGBoost Parameters,” tree booster parameters, documentation accessed December 3, 2026.',
         'XGBoost Parameters','https://xgboost.readthedocs.io/en/stable/parameter.html'))
    settings=[]
    for fleet in FLEETS:
        params=json.loads((ROOT/f'results/params_{fleet}.json').read_text())
        x=params['XGBoost'];settings.append([fleet,f"{params['Lasso']['alpha']:g}",x['n_estimators'],x['learning_rate'],x['max_depth'],x['min_child_weight'],x['subsample'],x['colsample_bytree'],x['reg_alpha'],x['reg_lambda']])
    table(doc,pd.DataFrame(settings,columns=['Fleet','Lasso α','Trees','Rate','Depth','Child','Rows','Cols','L1','L2']),[.65,.65,.65,.65,.65,.65,.65,.65,.65,.65],decimals=3)
    paragraph(doc,'The full baseline is 140 trees, rate 0.07, depth 6, child weight 5, full row/column sampling, L1 = 0 and L2 = 1. Alternatives use 280 trees; rate 0.03 or 0.14; depth 4 or 8; child weight 20; row fraction 0.7; column fraction 0.7; L1 = 1; or L2 = 10. Each fleet has 11 XGBoost and four Lasso tuning fits. Exact June errors and fit times are in results/tuning_<fleet>.csv.')
    tuning=pd.concat([pd.read_csv(ROOT/f'results/tuning_{f}.csv') for f in FLEETS])
    sensitivity=tuning[tuning.model=='XGBoost'].pivot(index='variant',columns='fleet',values='MAE').reset_index()
    caption(doc,'Table 2. June validation MAE for the one-parameter-at-a-time XGBoost sweep.')
    table(doc,sensitivity,[2.,1.5,1.5,1.5])
    lasso=tuning[tuning.model=='Lasso'].pivot(index='variant',columns='fleet',values='MAE').reset_index()
    caption(doc,'Table 3. June validation MAE as the Lasso penalty changes.')
    table(doc,lasso,[2.,1.5,1.5,1.5])
    heading(doc,'3.3 Expanding-window results')
    cvavg=cv.groupby(['fleet','model'])[['MAE','RMSE','MASE']].mean().reset_index()
    caption(doc,'Table 4. Mean of five monthly validation-fold metrics. These are fold means, not pooled test results.')
    table(doc,cvavg,[.7,1.9,1.3,1.3,1.3])
    cvwinners=cvavg.loc[cvavg.groupby('fleet').MAE.idxmin()]
    paragraph(doc,'The lowest mean validation MAEs are '+', '.join(f'{r.fleet}: {r.model} ({r.MAE:.3f})' for r in cvwinners.itertuples())+'. The full fold table includes monthly errors and timings for examining seasonal variation.')

    heading(doc,'4. Evaluation & Comparative Experiments',1)
    paragraph(doc,'Person 4 responsibility: quantify held-out errors, diagnose subgroups, compare cross-fleet information and measure computational cost.')
    paragraph(doc,'MAE and RMSE are measured in pickups per zone-hour. RMSLE measures log1p error. MASE divides evaluation MAE by the average absolute lag-168 forecast error from the corresponding full training interval, pooled over zones. A MASE below one beats that training-period scale; it does not automatically beat the seasonal forecast under 2024 conditions, which is why SeasonalNaive is evaluated separately.')
    caption(doc,'Table 5. Full eligible 2024 test results. XGBoost uses cross-fleet predictors; XGBoostOwn excludes them.')
    table(doc,test[['fleet','model','MAE','RMSE','MASE','RMSLE']],[.65,1.65,1.05,1.05,1.05,1.05])
    picture(doc,ROOT/'figures/report_accuracy.png','Figure 1. Test MAE relative to the same fleet’s test-period seasonal-naive MAE. Lower is better.')
    for fleet in FLEETS:
        s=test[test.fleet==fleet].set_index('model');best=s.MAE.idxmin();improvement=100*(1-s.loc[best,'MAE']/s.loc['SeasonalNaive','MAE'])
        paragraph(doc,f'{fleet.upper()}: {best} achieves MAE {s.loc[best,"MAE"]:.3f}, a {improvement:.1f}% reduction relative to the 2024 seasonal-naive benchmark. RMSE is {s.loc[best,"RMSE"]:.3f}.')
    paragraph(doc,'The gaps between RMSE and MAE indicate concentrated large errors. Fleet-specific scores have different demand scales and should not be compared directly.')
    heading(doc,'4.1 Borough, hour, demand level and busy periods')
    borough=groups[(groups.model=='XGBoost')&(groups.dimension=='Borough')].pivot(index='group',columns='fleet',values='MAE').reset_index()
    caption(doc,'Table 6. XGBoost MAE by borough; every modeled borough is included.')
    table(doc,borough,[2.,1.5,1.5,1.5])
    demand=groups[(groups.model=='XGBoost')&(groups.dimension=='demand_level')].pivot(index='group',columns='fleet',values='MAE').reset_index()
    caption(doc,'Table 7. XGBoost MAE by realized demand band (pickups per zone-hour). Bands are diagnostic, not model inputs.')
    table(doc,demand,[2.,1.5,1.5,1.5])
    picture(doc,ROOT/'figures/report_hours.png','Figure 2. Yellow-taxi errors by local hour. Corresponding all-fleet tables are in group_errors.csv.')
    busytable=busy[busy.model.isin(['SeasonalNaive','HistoricalMean','XGBoost'])][['fleet','model','busy_hours','MAE','RMSE']]
    caption(doc,'Table 8. Busy-hour performance: 2024 citywide demand above the fleet’s 2023 95th percentile.')
    table(doc,busytable,[.7,1.9,1.3,1.3,1.3])
    paragraph(doc,'Busy hours are defined using a threshold estimated from training data, then identified using realized test demand for retrospective evaluation. They are not an early-warning event classifier. Airport demand, special events and supply shocks are not separately labeled, so these diagnostics cannot establish the causes of unusually large errors.')
    heading(doc,'4.2 Cross-fleet information')
    crossdisplay=cross[['fleet','combined_minus_own_MAE','ci_low','ci_high']].copy()
    crossdisplay.columns=['Fleet','Combined − own MAE','95% CI low','95% CI high']
    table(doc,crossdisplay,[.8,2.5,1.6,1.6],decimals=5)
    for r in cross.itertuples():
        wording='improves' if r.combined_minus_own_MAE<0 else 'worsens'
        evidence=('The interval includes zero, so it does not establish a clear directional improvement.' if r.ci_low<=0<=r.ci_high else 'The interval excludes zero under this conditional daily-block analysis.')
        paragraph(doc,f'On this test set, adding other-fleet history {wording} {r.fleet} MAE by {abs(r.combined_minus_own_MAE):.5f}; the paired daily-bootstrap interval for combined minus own is [{r.ci_low:.5f}, {r.ci_high:.5f}]. {evidence}')
    paragraph(doc,'Both variants use the combined model’s selected parameters, isolating information changes under fixed settings rather than comparing separately optimized pipelines.')
    corr=pd.read_csv(ROOT/'results/cross_fleet_residual_correlation.csv',index_col=0)
    paragraph(doc,f'After removing each zone × hour-of-week mean from 2023 counts, residual correlations are {corr.loc["yellow","green"]:.3f} for yellow/green, {corr.loc["yellow","fhvhv"]:.3f} for yellow/HVFHV and {corr.loc["green","fhvhv"]:.3f} for green/HVFHV. These are descriptive associations, not causal substitution estimates. Shared events can affect several fleets simultaneously.')
    paragraph(doc,'The confidence interval resamples complete days 1,000 times with fitted models held fixed. It preserves within-day dependence but not all multi-day dependence or parameter-estimation uncertainty. It should be read as conditional evidence, not a universal guarantee of improvement.')
    paragraph(doc,'Cross-fleet correlation does not by itself guarantee incremental forecasting value. A plausible interpretation is that own-fleet lags and calendar features already absorb much of the shared signal, while the additional predictors introduce estimation noise. This is an interpretation of the ablation, not a causal finding; other tuning choices or richer cross-fleet features could change the result.')
    heading(doc,'4.3 Compute and sample-size tradeoffs')
    runtime=test[test.model.isin(['LinearRegression','Lasso','RandomForest','XGBoost'])][['fleet','model','train_rows','train_seconds','prediction_seconds','peak_rss_mb']].copy()
    runtime.columns=['Fleet','Model','Fit rows','Fit sec','Test sec','Peak RSS MB']
    table(doc,runtime,[.65,1.5,1.1,1.05,1.05,1.15],decimals=2)
    picture(doc,ROOT/'figures/report_learning.png','Figure 3. Yellow-taxi learning curves with fixed November validation. All five models and all fleets are tabulated in learning_curves.csv.')
    curves=learning[learning.model=='XGBoost'][['fleet','requested_rows','MAE','train_seconds','prediction_seconds','peak_rss_mb']].copy()
    curves.columns=['Fleet','Fit rows','MAE','Fit sec','Predict sec','Peak RSS MB']
    table(doc,curves,[.7,1.15,1.1,1.1,1.2,1.25],decimals=3)
    paragraph(doc,'The learning-curve experiment varies only the sample size inside a fixed January–October training interval, evaluating every eligible November row. Thus it measures computational scaling with representative historical samples, not the effect of adding more calendar months. For fitted regressors, RSS is sampled every 20 ms and includes loaded data plus native model memory. HistoricalMean reports a post-fit RSS snapshot; its incremental memory is not instrumented. Allocator caching and shared machine load affect timing and RSS; these are observed run measurements, not controlled hardware benchmarks. Full records include prediction times and memory measurements across fleets and sample sizes.')

    heading(doc,'5. Vehicle Repositioning Optimization',1)
    paragraph(doc,'Person 5 responsibility: convert forecasts into constrained vehicle allocations and evaluate realized operational outcomes.')
    heading(doc,'5.1 Decision model and assumptions')
    paragraph(doc,'Let x(i,z) be vehicles assigned from origin i to zone z, s(i) available vehicles, d(z) predicted demand, and u(z) unmet predicted demand. We solve the supplied transportation formulation:')
    p=paragraph(doc,'minimize  Σ(i,z) c(i,z) x(i,z) + ρ Σ(z) u(z)');p.alignment=1
    p=paragraph(doc,'subject to  Σ(z) x(i,z) ≤ s(i);  Σ(i) x(i,z) + u(z) ≥ d(z);  x, u ≥ 0.');p.alignment=1
    paragraph(doc,'We additionally fix x(i,z) = 0 for moves outside the allowed relocation network. This is an explicit operational restriction on the supplied formulation; the Oracle uses the same restriction.')
    paragraph(doc,'The sparse LP is solved with SciPy’s HiGHS interface. Forecast demand is rounded upward to whole vehicles; supplies are integer. The transportation structure admits integral optima, and every solution is checked for integrality and supply/demand feasibility. Cars not assigned by the LP stay at their origin and can serve realized local demand.',
        ('SciPy developers, “scipy.optimize.linprog,” HiGHS linear-programming interface, documentation accessed December 3, 2026.',
         'scipy.optimize.linprog','https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html'))
    assumptions=[['Service horizon','One hour; at most one pickup served per available vehicle'],
      ['Allowed moves','Stay, or up to 11 nearest other centroids within 8 km; all 262 zones retained'],
      ['Movement cost','Illustrative $2 per straight-line km; no cost for staying'],
      ['Base penalty','Illustrative $20 per unmet actual/predicted pickup'],
      ['Total supply','80% of training-only historical predicted total; 60% and 100% sensitivity'],
      ['Supply locations','70% previous-hour dropoff shares + 30% historical-demand shares; +1 smoothing'],
      ['Test hours','02:00, 08:00, 14:00, 20:00 on each month’s 15th in 2024: 48 hours'],
      ['Comparison','Identical supply and costs for every forecast policy within an hour/scenario']]
    table(doc,pd.DataFrame(assumptions,columns=['Component','Specification']),[1.35,5.15])
    paragraph(doc,'The public trips do not reveal idle-vehicle inventory. Supply is therefore an explicit scenario input, not an estimate validated against actual availability. The cost coefficients are also scenario assumptions. Straight-line proximity ignores bridges, traffic and road access. The simulation does not enforce green-taxi pickup licensing restrictions, model vehicle compatibility, optimize dispatch arrival times, account for multiple trips per hour, or represent passenger response. Results must not be presented as measured operating savings.')
    heading(doc,'5.2 Realized outcomes and forecast accuracy')
    paragraph(doc,'After solving with forecast demand, we score the fixed allocation against actual 2024 pickups: realized cost = movement cost + ρ × actual unmet pickups. NoReposition keeps the same available fleet in place. Oracle solves the identical network with actual demand; it is a perfect-information lower bound, not an implementable forecast. Regret is realized cost minus Oracle cost.')
    base=dispatch[dispatch.scenario=='base'][['fleet','model','forecast_MAE','realized_cost','unmet','service_rate','regret']].copy()
    base['service_rate']=100*base.service_rate;base.columns=['Fleet','Policy','MAE','Cost $/h','Unmet/h','Served %','Regret $/h']
    caption(doc,'Table 9. Mean of 48 prespecified hourly scenarios under base supply and penalty assumptions.')
    table(doc,base,[.6,1.35,.75,.95,.95,.95,.95],decimals=2)
    picture(doc,ROOT/'figures/report_dispatch.png','Figure 4. Mean realized scenario cost relative to no repositioning. Oracle is a retrospective lower bound.')
    for fleet in FLEETS:
        s=dispatch[(dispatch.fleet==fleet)&(dispatch.scenario=='base')].set_index('model')
        policies=s.drop(index=['Oracle','NoReposition'])
        best=policies.realized_cost.idxmin();accuracy=policies.forecast_MAE.idxmin()
        reduction=100*(1-s.loc[best,'realized_cost']/s.loc['NoReposition','realized_cost'])
        rankcorr=policies.forecast_MAE.corr(policies.realized_cost,method='spearman')
        paragraph(doc,f'{fleet.upper()}: {best} has the lowest realized cost among forecasting policies, ${s.loc[best,"realized_cost"]:,.2f} per simulated hour, {reduction:.1f}% below keeping cars in place. On these same 48 hours, the lowest forecast MAE belongs to {accuracy}. '+('The best-model rankings agree.' if best==accuracy else 'The best-model rankings differ, illustrating that point-forecast accuracy alone does not determine operational value.')+f' Across the seven forecasting policies, the descriptive Spearman correlation between matched-hour MAE and realized cost is {rankcorr:.3f}.')
    paragraph(doc,'Table 9 measures forecast errors and costs on identical hours, whereas the earlier prediction table covers all eligible 2024 hours. The rank correlations are descriptive comparisons among seven fitted policies, not causal estimates or significance tests. Broader operational sampling would strengthen the result. The one-sided shortage penalty and ceil-to-vehicle rule differ from the symmetric log-scale training objective; upward rounding can be especially consequential for sparse green-taxi demand.')
    heading(doc,'5.3 Sensitivity, example plan and limitations')
    sensitive=dispatch[dispatch.model=='XGBoost'][['fleet','scenario','realized_cost','service_rate','move_cost','unmet']].copy()
    sensitive['service_rate']=100*sensitive.service_rate
    sensitive.columns=['Fleet','Scenario','Cost $/h','Served %','Move $/h','Unmet/h']
    table(doc,sensitive,[.65,1.45,1.1,1.1,1.1,1.1],decimals=2)
    paragraph(doc,'The low- and high-supply scenarios isolate fleet-size sensitivity. The low-penalty scenario changes the tradeoff between travel and shortage; absolute dollar objectives across different penalties are not directly comparable measures of quality. Service rate and movement cost should be inspected alongside the objective. A sample yellow-taxi plan for January 15, 2024 at 08:00 is provided as origin, destination, vehicle count and unit cost in results/example_dispatch_flows.csv.')
    flows=pd.read_csv(ROOT/'results/example_dispatch_flows.csv');flows=flows[flows.origin!=flows.destination].sort_values('vehicles',ascending=False).head(8)
    caption(doc,'Table 10. Largest inter-zone movements in the example XGBoost plan; zone IDs map to zones.csv.')
    table(doc,flows.rename(columns={'origin':'Origin','destination':'Destination','vehicles':'Vehicles','cost_per_vehicle':'$/vehicle'}),[1.5,1.5,1.5,2.],decimals=2)
    paragraph(doc,'Deployment would require observed idle supply, road travel costs, fleet operating restrictions and verified data-availability timestamps. Future work should also model demand uncertainty and align training losses with dispatch costs.')
    out=ROOT/'NYC_Taxi_Report.docx';doc.save(out)
    # Add real linked Word footnotes with the document skill’s validated helper.
    for marker,text,title,url in NOTES:
        temporary=out.with_name('report_with_note.tmp.docx')
        subprocess.run([sys.executable,str(ROOT/'src/insert_note.py'),str(out),'--kind','footnote',
                        '--marker',marker,'--text',text,'--link-text',title,'--link-url',url,'--out',str(temporary)],check=True)
        temporary.replace(out)
    print('Report created',out)

if __name__=='__main__':main()
