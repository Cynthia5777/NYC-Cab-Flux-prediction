"""Create the five-section report exclusively from completed experiment outputs."""
from pathlib import Path
import json,subprocess,sys
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1]
FLEETS=['yellow','green','fhvhv']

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
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    # Figures are authored at their printed width, keeping labels readable.
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
    order=['SeasonalNaive','HistoricalMean','LinearRegression','Lasso','RandomForest','XGBoost','XGBoostOwn']
    colors=['#8995a1','#335c81','#d57a28','#3a8b75','#9c5087','#c34848','#786bc4']
    fig,axes=plt.subplots(1,3,figsize=(6.5,3.3),sharey=True)
    for ax,fleet in zip(axes,FLEETS):
        q=test[test.fleet==fleet].set_index('model').reindex(order)
        ax.barh(order,q.RMSLE,color=colors);ax.set_title('HVFHV' if fleet=='fhvhv' else fleet.upper(),fontsize=10)
        ax.tick_params(axis='x',labelsize=8)
    axes[0].invert_yaxis();fig.supxlabel('RMSE of log1p demand',fontsize=10)
    fig.tight_layout(pad=.6);fig.savefig(ROOT/'figures/report_accuracy.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(6.5,2.8))
    for ax,fleet in zip(axes,FLEETS):
        q=groups[(groups.fleet==fleet)&(groups.dimension=='hour')].copy()
        q['group']=q['group'].astype(int)
        for name,color in [('SeasonalNaive','#8995a1'),('HistoricalMean','#335c81'),('XGBoost','#c34848')]:
            v=q[q.model==name].sort_values('group');ax.plot(v['group'],v.MAE,label=name,color=color)
        ax.set_title('HVFHV' if fleet=='fhvhv' else fleet.upper(),fontsize=10);ax.set_xticks([0,6,12,18,23]);ax.tick_params(labelsize=8)
    axes[0].set_ylabel('Count MAE');fig.supxlabel('Local target hour',fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,fontsize=8,frameon=False)
    fig.tight_layout(rect=[0,0,1,.87],pad=.6);fig.savefig(ROOT/'figures/report_hours.png');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(6.5,3.6))
    names=['HistoricalMean','LinearRegression','Lasso','RandomForest','XGBoost']
    for j,fleet in enumerate(FLEETS):
        for name,color in zip(names,colors[1:]):
            q=learning[(learning.fleet==fleet)&(learning.model==name)].sort_values('requested_rows')
            axes[0,j].plot(q.requested_rows/1000,q.RMSLE,'o-',ms=3,label=name,color=color)
            axes[1,j].plot(q.requested_rows/1000,q.train_seconds,'o-',ms=3,color=color)
        axes[0,j].set_title('HVFHV' if fleet=='fhvhv' else fleet.upper(),fontsize=10)
        for ax in axes[:,j]:ax.set_xscale('log');ax.set_xticks([25,75,250],['25','75','250']);ax.xaxis.set_minor_locator(NullLocator());ax.tick_params(labelsize=8)
        axes[1,j].set_yscale('log')
    axes[0,0].set_ylabel('Log RMSE');axes[1,0].set_ylabel('Fit seconds')
    fig.supxlabel('Training rows (thousands)',fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,fontsize=8,frameon=False)
    fig.tight_layout(rect=[0,0,1,.85],pad=.6);fig.savefig(ROOT/'figures/report_learning.png');plt.close(fig)
    order=['NoReposition']+order+['Oracle']
    fig,axes=plt.subplots(1,3,figsize=(6.5,3.7),sharey=True)
    for ax,fleet in zip(axes,FLEETS):
        q=dispatch[(dispatch.fleet==fleet)&(dispatch.scenario=='base')].set_index('model').reindex(order)
        ax.barh(order,100*q.realized_cost/q.loc['NoReposition','realized_cost'],color=[{'XGBoost':'#c34848','XGBoostOwn':'#786bc4','Oracle':'#3a8b75'}.get(name,'#8995a1') for name in order])
        ax.axvline(100,color='black',lw=.7,ls='--');ax.set_title('HVFHV' if fleet=='fhvhv' else fleet.upper(),fontsize=10);ax.tick_params(axis='x',labelsize=8)
    axes[0].invert_yaxis();fig.supxlabel('Scenario cost / no-reposition cost (%)',fontsize=10)
    fig.tight_layout(pad=.6);fig.savefig(ROOT/'figures/report_dispatch.png');plt.close(fig)

def main():
    doc=Document()
    section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Inches(1)
    for style in doc.styles:
        if style.type in (1,2):
            style.font.name='Times New Roman';style.font.color.rgb=RGBColor(0,0,0)
            fonts=style.element.xpath('.//w:rFonts')
            for f in fonts:
                for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
                    f.attrib.pop(qn('w:'+attr),None)
                for attr in ['ascii','hAnsi','eastAsia','cs']:f.set(qn('w:'+attr),'Times New Roman')
    normal=doc.styles['Normal'];normal.font.size=Pt(12)
    normal.paragraph_format.line_spacing=1.1;normal.paragraph_format.space_after=Pt(6)
    doc.styles['Title'].font.size=Pt(18)
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')
    for name,size in [('Heading 1',15),('Heading 2',13)]:
        doc.styles[name].font.size=Pt(size);doc.styles[name].paragraph_format.keep_with_next=True
    footer=section.footer.paragraphs[0];footer.alignment=1
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.add_heading('NYC Taxi Demand and Repositioning',0)
    paragraph(doc,'IEOR 4525 project | Unified five-part study'.replace(' | ',' — '))
    test=pd.read_csv(ROOT/'results/test_metrics.csv')
    cv=pd.read_csv(ROOT/'results/cross_validation.csv')
    dispatch=pd.read_csv(ROOT/'results/dispatch_summary.csv')
    learning=pd.read_csv(ROOT/'results/learning_curves.csv')
    cross=pd.read_csv(ROOT/'results/cross_fleet_bootstrap.csv')
    groups=pd.read_csv(ROOT/'results/group_errors.csv')
    audit=pd.read_csv(ROOT/'results/data_audit.csv')
    if '--skip-figures' not in sys.argv:report_figures(test,dispatch,learning,groups)
    if '--figures-only' in sys.argv:return
    for fleet in ['yellow','fhvhv']:
        sub=test[(test.fleet==fleet)&test.model.isin(['HistoricalMean','LinearRegression','Lasso','RandomForest','XGBoost'])]
        best=sub.loc[sub.RMSLE.idxmin()]
        paragraph(doc,f'On held-out 2024 {fleet.upper()} trips, {best.model} has the lowest log-scale RMSE among the five required models ({best.RMSLE:.4f}); its count-scale MAE is {best.MAE:.3f} pickups per zone-hour. These results use the unified nyc_flux preprocessing described below.')
    paragraph(doc,'Yellow taxis and high-volume for-hire vehicles (HVFHV, including Uber/Lyft) form the main study; green taxis provide a supplementary comparison. The five sections align with the five team responsibilities. The accompanying notebook explains the inputs, transformations and outputs with short worked examples. All reported numerical results are generated from the committed result tables.')

    heading(doc,'1. Data Collection and Preprocessing',1)
    paragraph(doc,'Person 1 provides audited hourly demand panels and documented data-quality decisions. We use all 24 monthly files for each of Yellow, Green and HVFHV during 2023–2024. Ordinary FHV is excluded from these experiments. Download links and SHA256 hashes are recorded in data/download_manifest.json.',
        ('New York City Taxi and Limousine Commission, “TLC Trip Record Data,” monthly trip files and zone metadata, accessed December 4, 2026.','TLC Trip Record Data','https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page'))
    paragraph(doc,'The canonical inputs are the team’s root data/processed tables. Every service uses 263 location IDs, including Newark Airport (EWR), on 17,544 local clock-hour slots: 4,614,072 rows per service. This shared grid makes cross-service lags comparable. It does not imply identical service rights or demand distributions. IDs outside 1–263 are not in the panel. The updated team cleaning keeps one copy of an exactly duplicated row and removes Yellow/Green negative-fare rows matched to a positive-fare trip by vendor, pickup/dropoff times and zones. Unmatched negative-fare rows remain. Aggregation retains zero-pickup hours and accepts pickups in each file’s nominal month.')
    a=audit[['fleet','zones','zone_hours','valid_pickups']].copy();a.columns=['Service','Zones','Zone-hours','Observed pickups']
    caption(doc,'Table 1. Canonical panels before target exclusions or feature imputation.');table(doc,a,[.9,.7,1.55,3.35],decimals=0)
    heading(doc,'1.1 Suspected September recording gap')
    gap=pd.read_csv(ROOT/'results/september_gap_audit.csv')
    totals=gap.groupby('fleet')[['pickups','previous_week','airport_pickups']].sum()
    y=totals.loc['yellow']
    paragraph(doc,f'Yellow records fall sharply from September 21, 2023 at 13:00 through September 24 at 23:00, an 83-hour interval. They contain {int(y.pickups):,} pickups compared with {int(y.previous_week):,} in the same hours one week earlier ({100*y.pickups/y.previous_week:.1f}%). The three airport zones still contain {int(y.airport_pickups):,} pickups; their counts are not literally zero. HVFHV does not show the same collapse. This evidence supports treating the period as a suspected recording gap, but does not establish an official cause or the true missing-trip count.')
    paragraph(doc,'These 83 yellow hours are excluded as targets. When a lag, rolling, neighbor, dropoff or congestion feature reads a gap hour, its input is replaced by the most recent non-gap observation at the same hour of week, stepping backward by 168 hours. A flag identifies rows affected by imputation. Cross-service features reading yellow use the same repair. This is a retrospective quality rule; an operational system would need an online outage detector. There is no imputed ground truth in the evaluation.')
    heading(doc,'1.2 Local time and daylight saving')
    paragraph(doc,'TLC pickup times are local timestamps without offsets, so the repeated autumn 01:00 cannot be separated into two physical hours. We keep the team’s local-time convention. The nonexistent spring hour is seasonally filled for feature inputs; the merged autumn count is divided by two as an average-hour approximation. All four transition hours across 2023–2024 are excluded as prediction targets. Ordinary lags near transitions follow clock-hour slots, not guaranteed elapsed-hour spacing. No attempt is made to reconstruct exact UTC trip times.')
    paragraph(doc,'The Open-Meteo input is already labeled in America/New_York local time and is not converted again. The two-hour autumn aggregation and hour-slot weather alignment remain approximations. A sensitivity analysis excluding wider windows around transitions would be useful future work; this report does not claim that such a sensitivity test was run.')
    heading(doc,'1.3 Green trips and service geography')
    paragraph(doc,'Street-hail eligibility excludes Manhattan south of East 96th Street and West 110th Street and New York City airports. The prearranged exclusion in the 2023 TLC resolution concerns the Manhattan area; it does not justify treating the street-hail airport ban as a blanket dispatch ban.',
        ('New York City Taxi and Limousine Commission, “Resolution Approving Street Hail Livery Pilot Program,” May 3, 2023, p. 1 and notes 1–2.','Resolution Approving Street Hail Livery Pilot Program','https://www.nyc.gov/assets/tlc/downloads/pdf/SHL_Pilot_Resolution_05_03_2023.pdf'))
    types=pd.read_csv(ROOT/'results/green_trip_type_audit.csv').groupby('trip_type').trips.sum().reset_index()
    paragraph(doc,'We audit trip_type before applying any geographical interpretation: 1 denotes street-hail, 2 dispatch, and other or missing values remain unknown. This field is not infallible because the driver can modify it. This type audit includes all in-month rows, including unknown location IDs; the canonical forecasting panel retains IDs 1–263. No row is removed merely because its pickup eligibility is excluded or unresolved. Low counts are not automatically treated as data gaps.',
        ('New York City Taxi and Limousine Commission, “Data Dictionary—LPEP Trip Records,” March 18, 2025, trip_type definition, p. 1.','Data Dictionary—LPEP Trip Records','https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf'))
    table(doc,types.rename(columns={'trip_type':'Recorded type','trips':'Raw rows, 2023–2024'}),[3.5,3.])
    elig=pd.read_csv(ROOT/'results/green_eligibility.csv');n_allowed=int(elig.green_dispatch_subset.sum());n_geo=int((elig.green_pickup_eligibility==1).sum())
    paragraph(doc,f'For a conservative zone-level representation, {n_geo} Bronx, Brooklyn, Queens and Staten Island zones outside JFK/LGA are marked eligible. JFK/LGA are marked street-hail excluded; all Manhattan zones and EWR remain unresolved, as do airport dispatch permissions. Unresolved means not classified, not prohibited. This deliberately omits eligible Upper Manhattan areas instead of inventing a precise boundary from zone centroids. The two eligibility fields are static geography indicators, potentially redundant with zone ID. They are not complete regulatory maps. The additional six-zone scenario exclusion leaves {n_allowed} Green dispatch destinations.')

    heading(doc,'2. Feature Engineering',1)
    paragraph(doc,'Person 2 converts the panels into one row per zone and target hour t. The forecast is issued at t for pickups during [t,t+1 hour). The response is y=log(1+pickups). Recent histories use hours before t; calendar features describe the known target hour. The root nyc_flux/features.py is the single source of feature definitions, with an adapter exposing readable column names to the five-part study.')
    rows=[['Zone and calendar','Zone, borough, hour, weekday, month, weekend and cyclic hour/weekday encodings.'],
      ['Holidays','Three closure/eve groups by the updated team calendar; special events excluded by default.'],
      ['Own history','Lags 1/2/3/24/168; prior 3/24-hour means; log-level trend; same hour over up to four past weeks.'],
      ['Neighbors','Mean and distance-weighted neighbor demand at lag 1; neighbor three-hour mean.'],
      ['Weather','Separate categorical weather type, temperature and precipitation; three-hour rain, snow, wind and humidity.'],
      ['Dropoffs','Previous-hour dropoffs and three-hour sum, counted at completion time.'],
      ['Congestion','Last-hour completed-trip speed relative to a past six-week same-hour baseline.'],
      ['Cross-service','Other-service demand at lags 1/24 and prior three-hour mean.'],
      ['Quality and Green scope','Affected-input imputation flag; Green pickup/dispatch eligibility indicators.']]
    table(doc,pd.DataFrame(rows,columns=['Block','Definition']),[1.25,5.25])
    paragraph(doc,'Count-like predictors are already stored as log1p values. The three-hour window follows short changes; the 24-hour window provides a daily reference; 168-hour lags represent weekly periodicity. Long-window features use only prior observations. The first 168 hours are excluded because the seasonal reference is unavailable. Training-fold medians and scalers are fitted inside each model pipeline, never on the full two-year feature matrix.')
    holidays=pd.read_csv(ROOT/'results/holiday_counts.csv').rename(columns={'Unnamed: 0':'Feature','days':'Days'})
    table(doc,holidays,[4.5,2.])
    paragraph(doc,'The calendar groups are holiday_federal, holiday_partial_closure and holiday_eve_period. The first contains selected broad-closure federal holidays, not every federal holiday. Columbus Day and Veterans Day are in partial closure; weekday religious/cultural dates from the team list are also included there. Weekend occurrences are omitted as a modeling convention, not evidence of no demand effect. The six flags and their dates are exported in calendar_dates.csv. UN General Assembly, gridlock and large public events form a separate optional feature group, excluded from the main experiment.')
    heading(doc,'2.1 Weather source and category encoding')
    paragraph(doc,'The team’s weather table covers one representative point for each of five boroughs and EWR. Zones use their borough series. Open-Meteo supplies archived weather reanalysis, not a network of observed taxi-zone stations. The checked-in hourly CSV is the exact pre-feature input; scripts/fetch_weather_borough.py records the acquisition method. A checksum pins the input used in this run.',
        ('Open-Meteo, “Historical Weather API,” reanalysis data and hourly variables, accessed December 4, 2026.','Historical Weather API','https://open-meteo.com/en/docs/historical-weather-api'))
    paragraph(doc,'Weather type groups WMO codes into clear, cloudy (including fog), drizzle, rain and snow. It is distinct from numeric temperature and precipitation. Linear regression, Lasso and random forest one-hot encode categorical inputs; XGBoost uses native categorical splits. Unknown categories are not inferred from test targets. Weather uses the previous labeled hour; three-hour precipitation also excludes the target hour. Archive lagging avoids target-hour values but cannot prove the finalized data were available at the original forecast time. This is a retrospective proxy, not a live-weather backtest.')
    heading(doc,'2.2 Congestion timing and cross-service comparison')
    paragraph(doc,'The updated team congestion source aggregates trips by completion hour and dropoff zone, storing additive trip counts, miles and minutes. zone_rel_speed is log(baseline speed / last-hour speed), with a median of up to six previous same-hour-of-week speeds as baseline. Sparse zone speeds shrink toward their borough with 20 pseudo-trips. Only trips completed before the forecast enter. Source cleaning restricts duration to 1–180 minutes, distance to (0,100) miles and speed to at most 80 mph. This completion-based sample can still overrepresent faster trips; normalization is not proof that selection bias disappears. Known source gaps are seasonally repaired before pooling. The pickup gap is extended by three completion hours, and affected current/baseline inputs are flagged.')
    paragraph(doc,'Combined models add HVFHV history for Yellow and Green, and Yellow history for HVFHV. Own models remove those three predictors and use an own-service-only imputation flag. Yellow/HVFHV own-only congestion is also recomputed from that service alone, so the shared road-speed input cannot hide cross-service information. The source has no Green speed aggregate, so Green Own omits congestion. Sampled training rows and selected XGBoost parameters are fixed. The comparison tests information restrictions, not independently optimized pipelines.')

    heading(doc,'3. Model Training and Cross Validation',1)
    paragraph(doc,'Person 3 fits five required methods: HistoricalMean, LinearRegression, Lasso, RandomForest and XGBoost. HistoricalMean averages log1p demand by zone, weekday and hour, falling back to zone or global means; this matches the team baseline definition. SeasonalNaive supplies an additional reference from the preceding week. Predictions are transformed back with expm1 and clipped at zero. There is no count-mean bias correction, so an inverse log prediction should not be interpreted as an unbiased conditional count mean.')
    heading(doc,'3.1 Chronological tuning and evaluation')
    folds=[]
    for month in range(7,12):
        start=pd.Timestamp(2023,month,1)
        folds.append([month-6,'Jan 8, 2023',(start-pd.Timedelta(hours=169)).strftime('%b %d, %H:%M'),start.strftime('%B 2023')])
    table(doc,pd.DataFrame(folds,columns=['Fold','Train starts','Last train hour','Validation']),[.55,1.6,2.05,2.3])
    paragraph(doc,'We preserve the team’s default seven-day gap between training and validation. Thus the expanding folds follow the assignment’s July–November sequence but truncate each nominal training month by seven days. Tuning uses January–May history with the same gap before June. Final fitting ends December 24, 2023 at 23:00; all eligible 2024 hours form the final test. Models are not refitted during 2024, although rolling forecasts can use past 2024 demand. This is an offline reconstruction that assumes prior-hour trip counts are available; the public TLC archive is published with delay and is not a live dispatch feed. The inherited feature definitions were revised while the historical archive was accessible, so 2024 is held out from fitting and parameter selection, not guaranteed independent of every feature-design decision.')
    paragraph(doc,'Training rows are sampled only within each chronological interval with seed 4525: at most 120,000 during tuning and 250,000 for the fitted regressors. HistoricalMean uses the complete eligible training interval. Validation and test sets are not sampled. This compute constraint should be considered when comparing model classes; a small difference is not proof of an intrinsic advantage. The learning-curve experiment later gives every model the same requested sample sizes.')
    heading(doc,'3.2 Regularization and boosting experiments')
    paragraph(doc,'Lasso minimizes squared log-target error plus alpha times the absolute coefficient sum. Standardization makes the penalty more comparable across numeric predictors. We test alpha=0.0001, 0.001, 0.01 and 0.1. Large penalties shrink more coefficients, trading variance against bias. The implementation compresses the centered Gram matrix into an equivalent small least-squares problem; an independent numerical check verifies its agreement with direct Lasso.',
        ('Scikit-learn developers, “Lasso,” objective and alpha parameter, accessed December 4, 2026.','Lasso','https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html'))
    paragraph(doc,'Boosting adds trees to reduce remaining error. Learning rate shrinks each update; tree count controls the number of updates. Depth limits interactions. Minimum child weight bounds the sum of Hessians in a child and is related to sample count for squared error. Row and column subsampling reduce the data or predictors available to a tree. L1/L2 penalties constrain leaf weights. These parameters interact, so our one-factor-at-a-time sweep is an informative experiment rather than an exhaustive optimum search.',
        ('XGBoost developers, “XGBoost Parameters,” tree-booster parameters, accessed December 4, 2026.','XGBoost Parameters','https://xgboost.readthedocs.io/en/stable/parameter.html'))
    tuning=pd.concat([pd.read_csv(ROOT/f'results/tuning_{f}.csv') for f in FLEETS])
    comparisons=tuning[tuning.model=='XGBoost'].pivot(index='variant',columns='fleet',values='RMSLE').reset_index()
    caption(doc,'Table 2. June validation log-scale RMSE for the XGBoost sensitivity variants.');table(doc,comparisons,[2.,1.5,1.5,1.5],decimals=4)
    lasso=tuning[tuning.model=='Lasso'].pivot(index='variant',columns='fleet',values='RMSLE').reset_index()
    caption(doc,'Table 3. June validation log-scale RMSE versus Lasso alpha.');table(doc,lasso,[2.,1.5,1.5,1.5],decimals=4)
    paragraph(doc,'XGBoost defaults are 140 trees, rate 0.07, depth 6, child weight 5, full row/column samples, L1=0 and L2=1. Variants test 280 trees, rates 0.03/0.14, depths 4/8, child weight 20, row/column fractions 0.7, L1=1 or L2=10. Lowest June log-scale RMSE selects the configuration. The random forest uses 70 trees, depth 16, leaf size 10, 80% feature subsampling and 70% bootstrap samples. Full selected dictionaries are stored in params_<service>.json.')
    selected=[]
    for fleet in FLEETS:
        for name in ['XGBoost','Lasso']:
            row=tuning[(tuning.fleet==fleet)&(tuning.model==name)].sort_values('RMSLE').iloc[0]
            selected.append([fleet,name,row.variant,row.RMSLE])
    table(doc,pd.DataFrame(selected,columns=['Fleet','Model','Selected variant','June log RMSE']),[1.,1.4,2.5,1.6],decimals=4)
    c=cv.groupby(['fleet','model'])[['RMSLE','MAE','MASE']].mean().reset_index()
    c.columns=['Fleet','Model','Log RMSE','Count MAE','Log MASE']
    caption(doc,'Table 4. Mean of five chronological validation folds; full fold results retain the actual interval boundaries.');table(doc,c,[.8,1.6,1.35,1.35,1.4],decimals=4)

    heading(doc,'4. Evaluation and Comparative Experiments',1)
    paragraph(doc,'Person 4 evaluates frozen predictions, using no test targets to tune models. Log RMSE (RMSLE) is the primary accuracy measure because the requested target is log1p demand. We also report log MAE and original-count MAE/RMSE. Log MASE divides test log MAE by the mean absolute log difference between training targets and their 168-hour seasonal reference. MASE below one is relative to that training scale; compare the held-out SeasonalNaive row directly to judge test-period superiority.')
    paragraph(doc,'We report three zone scopes: all 263 zones, exclusion of the team’s six low-activity zones (2, 103, 104, 105, 110, 199), and service-specific busy zones averaging at least one pickup/hour in eligible January–June 2023 data. The six-zone list was informed by 2023–2024 counts, so exclusion scores are supplementary retrospective diagnostics; all-zone error remains the tuning criterion. Busy membership is fixed before July 2023. The same all-zone training denominator is retained when displaying scoped MASE.')
    scope=test[test.model.isin(['HistoricalMean','XGBoost'])][['fleet','model','RMSLE_all','RMSLE_excl_empty','RMSLE_busy']].copy()
    scope.columns=['Fleet','Model','All zones','Excl. six','Busy zones']
    caption(doc,'Log-scale RMSE on three reporting scopes.');table(doc,scope,[.8,1.6,1.35,1.35,1.4],decimals=4)
    for fleet in FLEETS:
        rows=test[test.fleet==fleet][['model','RMSLE','MAE_log','MASE','MAE','RMSE']].copy()
        rows.columns=['Model','Log RMSE','Log MAE','Log MASE','Count MAE','Count RMSE']
        caption(doc,f'Table 5 ({fleet}). All eligible 2024 target hours, {int(test[test.fleet==fleet].test_rows.iloc[0]):,} zone-hours.');table(doc,rows,[1.5,1.,1.,1.,1.,1.],decimals=4)
    picture(doc,ROOT/'figures/report_accuracy.png','Figure 1. Held-out log-scale RMSE across all eligible 2024 target hours.')
    heading(doc,'4.1 Group errors and Green structural zeros')
    paragraph(doc,'Results are split by borough, local hour and observed demand band (0, 1–9, 10–49, 50+ pickups). Demand-band and positive-demand subsets are retrospective diagnostics, not training filters or forecast-time features. Structural zeros from operating restrictions can make all-zone errors appear small; Green therefore also reports the conservative eligible subset and unresolved/excluded categories. These labels do not classify each observed trip as lawful or unlawful.')
    g=groups[(groups.fleet=='green')&(groups.model=='XGBoost')&groups.dimension.isin(['pickup_eligibility','nonzero_diagnostic'])][['group','rows','RMSLE','MAE']]
    table(doc,g.rename(columns={'group':'Green diagnostic','rows':'Rows','RMSLE':'Log RMSE','MAE':'Count MAE'}),[3.1,1.2,1.1,1.1],decimals=4)
    busy=pd.read_csv(ROOT/'results/busy_periods.csv')
    paragraph(doc,'Unusually busy hours exceed the fixed 95th percentile of eligible citywide training-hour pickups. The threshold is estimated before 2024. Full model/borough/hour/demand-band tables are provided in group_errors.csv, and all busy-period models are in busy_periods.csv.')
    b=busy[busy.model=='XGBoost'][['fleet','busy_hours','RMSLE','MAE']].copy();b.columns=['Fleet','Busy hours','Log RMSE','Count MAE']
    table(doc,b,[1.4,1.7,1.7,1.7],decimals=4)
    picture(doc,ROOT/'figures/report_hours.png','Figure 2. Count MAE by local target hour on the held-out year.')
    heading(doc,'4.2 Cross-service information')
    cr=cross[['fleet','combined_minus_own_MAE','ci_low','ci_high']].copy();cr.columns=['Fleet','Mean daily ΔMAE','95% low','95% high']
    table(doc,cr,[.9,2.6,1.5,1.5],decimals=5)
    for row in cross.itertuples():
        direction='reduces' if row.combined_minus_own_MAE<0 else 'increases'
        uncertainty='includes zero' if row.ci_low<=0<=row.ci_high else 'excludes zero'
        paragraph(doc,f'For {row.fleet}, adding cross-service history {direction} mean daily count MAE by {abs(row.combined_minus_own_MAE):.5f}. The conditional daily-bootstrap interval {uncertainty}. Days receive equal weight. The interval resamples complete days 1,000 times with fitted models fixed, preserving within-day dependence but not all multi-day or fitting uncertainty.')
    corr=pd.read_csv(ROOT/'results/cross_fleet_residual_correlation.csv',index_col=0)
    paragraph(doc,f'After removing zone-by-hour-of-week means on the common eligible 2023 rows, residual correlations are {corr.loc["yellow","fhvhv"]:.3f} for Yellow/HVFHV, {corr.loc["yellow","green"]:.3f} for Yellow/Green and {corr.loc["green","fhvhv"]:.3f} for Green/HVFHV. Shared variation does not establish causal substitution or guarantee incremental prediction value. These experiments do not separately identify the effect of switching from one weather point to six; no previously quoted weather-improvement percentage is treated as a measured result of this run.')
    events=pd.read_csv(ROOT/'results/special_event_ablation.csv')
    paragraph(doc,'A separate exploratory experiment adds the three special-event flags with the main model’s frozen parameters and training sample. These events were partly selected after inspecting historical data, so this is a sensitivity comparison, not independent confirmatory evidence. No event result changes the main selected model.')
    table(doc,events[['fleet','base_RMSLE','events_RMSLE','base_MAE','events_MAE']],[.8,1.4,1.4,1.45,1.45],decimals=4)
    heading(doc,'4.3 Computation and training-sample size')
    runtime=test[test.model.isin(['LinearRegression','Lasso','RandomForest','XGBoost'])][['fleet','model','train_rows','train_seconds','prediction_seconds','peak_rss_mb']].copy()
    runtime.columns=['Fleet','Model','Fit rows','Fit sec','Test sec','Peak RSS MB']
    table(doc,runtime,[.65,1.5,1.1,1.05,1.05,1.15],decimals=2)
    picture(doc,ROOT/'figures/report_learning.png','Figure 3. Accuracy and fit time at 25,000, 75,000 and 250,000 training rows, with fixed November validation.')
    paragraph(doc,'Learning curves keep the November interval, seven-day training gap and selected parameters fixed while varying sampled training rows. CSV outputs include prediction time and memory. RSS includes loaded data and native allocations: regressors are sampled every 20 ms, while HistoricalMean reports a post-fit snapshot. Up to three independent jobs and three model threads per job run concurrently. These measurements are not isolated-machine benchmarks or separately retuned models at each sample size.')

    heading(doc,'5. Vehicle Repositioning Optimization',1)
    paragraph(doc,'Person 5 translates forecasts into allocations and evaluates realized outcomes. Available supply is a scenario input because public trip data do not reveal idle vehicles. Let x(i,z) be cars assigned from origin i to destination z, s(i) supply, d(z) forecast pickups, and u(z) unmet forecast demand. We solve:')
    paragraph(doc,'minimize Σ c(i,z)x(i,z) + ρΣu(z)').alignment=1
    paragraph(doc,'subject to Σz x(i,z) ≤ s(i); Σi x(i,z) + u(z) ≥ d(z); x,u ≥ 0.').alignment=1
    paragraph(doc,'Only up to 12 nearest centroids, including the origin, within 8 km are connected. Movement costs $2 per straight-line km and the base unmet-demand penalty is $20. Demand is rounded upward to cars; integer supply is allocated by largest remainders. HiGHS solves the transportation LP, with solution integrality and feasibility checked. Unassigned cars remain at their origin.',
        ('SciPy developers, “scipy.optimize.linprog,” HiGHS interface, accessed December 4, 2026.','scipy.optimize.linprog','https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html'))
    paragraph(doc,f'Green destinations and actual service scoring are restricted to the same {n_allowed}-zone conservative subset from Section 1 after the six-zone scenario exclusion. Demand outside the subset is excluded from this operational experiment, although it remains in forecasting evaluation. Unassigned cars in excluded or unresolved zones cannot serve local demand. This tests mixed observed Green demand in an unambiguous geographic subset, not separate complete street-hail and dispatch systems. Dropping off or traversing an area is not interpreted as permission to pick up there.')
    heading(doc,'5.1 Matched operational scenarios')
    settings=[['Base supply','80% of training-only historical predicted demand in the experiment’s service area'],
        ['Supply locations','70% past dropoff + 30% historical-demand shares, +1 smoothing, renormalized over allowed supply zones'],
        ['Service capacity','At most one pickup per available vehicle in the one-hour scenario'],
        ['Evaluation hours','Each month’s 15th at 02:00, 08:00, 14:00 and 20:00 during 2024: 48 fixed hours'],
        ['Sensitivity','Supply ratios 60% and 100%; unmet-demand penalty reduced from $20 to $5'],
        ['Comparators','NoReposition, seasonal baseline, five required models, own-only XGBoost and Oracle']]
    table(doc,pd.DataFrame(settings,columns=['Component','Assumption']),[1.25,5.25])
    paragraph(doc,'The six team-designated low-activity zones have zero supply and demand and no incoming dispatch arcs. This is a scenario scope assumption, not a legal conclusion inferred from low counts. Every policy sees the same supply and costs within an hour/scenario. Realized cost equals movement cost plus the penalty for actual unmet pickups. Oracle uses actual demand in the same network as a perfect-information lower bound; it is not deployable. Regret is the gap to that bound. All tested allocations are checked against it. These are illustrative scenario dollars, not observed business savings; straight-line distance ignores bridges, road access and arrival times.')
    base=dispatch[dispatch.scenario=='base']
    for fleet in FLEETS:
        d=base[base.fleet==fleet][['model','forecast_MAE','realized_cost','service_rate','regret']].copy()
        d.service_rate*=100;d.columns=['Policy','Matched MAE','Cost $/hour','Served %','Regret $/hour']
        caption(doc,f'Table 6 ({fleet}). Mean across the same 48 base-scenario hours.');table(doc,d,[1.5,1.1,1.3,1.,1.6],decimals=2)
        policies=base[(base.fleet==fleet)&~base.model.isin(['Oracle','NoReposition'])]
        cost_best=policies.loc[policies.realized_cost.idxmin()];accuracy_best=policies.loc[policies.forecast_MAE.idxmin()]
        paragraph(doc,f'{fleet.upper()}: lowest matched-hour forecast MAE belongs to {accuracy_best.model}, while lowest realized cost among forecasting policies belongs to {cost_best.model} (${cost_best.realized_cost:,.2f}/hour). '+('The rankings agree at the top.' if accuracy_best.model==cost_best.model else 'The rankings differ at the top, illustrating that symmetric point error and asymmetric shortage cost can prefer different forecasts.'))
    picture(doc,ROOT/'figures/report_dispatch.png','Figure 4. Cost as a percentage of no repositioning; Green covers the conservative subset.')
    heading(doc,'5.2 Sensitivity and interpretation')
    d=dispatch[dispatch.model=='XGBoost'][['fleet','scenario','realized_cost','service_rate','move_cost']].copy();d.service_rate*=100
    d.columns=['Fleet','Scenario','Cost $/hour','Served %','Move $/hour'];table(doc,d,[.65,1.5,1.5,1.25,1.6],decimals=2)
    paragraph(doc,'Lower shortage penalties change the objective itself; costs across different penalties are not directly comparable quality scores. Service rates and movement expenditure show the underlying tradeoff. Upward demand rounding matters especially for sparse Green counts. The sample plan in example_dispatch_flows.csv records origin, destination, assigned cars and unit cost for Yellow on January 15 at 08:00.')
    paragraph(doc,'The study establishes a reproducible forecasting and optimization comparison under explicit assumptions. Deployment needs verified data publication times, real idle supply, road travel times, a complete pickup-eligibility map, separate service-type demand and demand uncertainty. The current retrospective weather archive, manual outage mask, DST approximations and conservative Green subset should remain visible when interpreting results.')
    out=ROOT/'NYC_Taxi_Report.docx';doc.save(out)
    for marker,text,title,url in NOTES:
        temporary=out.with_name('report_with_note.tmp.docx')
        subprocess.run([sys.executable,str(ROOT/'src/insert_note.py'),str(out),'--kind','footnote',
            '--marker',marker,'--text',text,'--link-text',title,'--link-url',url,'--out',str(temporary)],check=True)
        temporary.replace(out)
    print('Report created',out)
if __name__=='__main__':main()
