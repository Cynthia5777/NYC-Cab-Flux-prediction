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
    labels={'RMSLE_excl_empty':'Log RMSE\nexcl. six','RMSLE':'Log RMSE','RMSLE_busy':'Log RMSE\nbusy zones',
        'MAE':'Count MAE','MASE':'Log MASE','RMSLE_all':'Log RMSE\nall zones',
        'combined_minus_own_MAE':'Cross minus own\ncount MAE','forecast_MAE':'Forecast\ncount MAE',
        'realized_cost':'Realized\ncost ($)','service_rate':'Service\nrate (%)','regret':'Regret ($)',
        'peak_rss_mb':'Peak RSS\n(MB)','prediction_seconds':'Predict\nseconds','train_seconds':'Fit\nseconds'}
    for j,col in enumerate(frame.columns):t.rows[0].cells[j].text=labels.get(col,str(col).replace('_',' '))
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
    order=['SeasonalNaive','HistoricalMean','LinearRegression','Ridge','Lasso','RandomForest','XGBoost','GBT','XGBoostCross']
    colors=['#8995a1','#335c81','#d57a28','#647b49','#3a8b75','#9c5087','#c34848','#ad7e9c','#786bc4']
    fig,axes=plt.subplots(1,3,figsize=(6.5,3.3),sharey=True)
    for ax,fleet in zip(axes,FLEETS):
        q=test[test.fleet==fleet].set_index('model').reindex(order)
        ax.barh(order,q.RMSLE_excl_empty,color=colors);ax.set_title('HVFHV' if fleet=='fhvhv' else fleet.upper(),fontsize=10)
        ax.tick_params(axis='x',labelsize=8)
    axes[0].invert_yaxis();fig.supxlabel('Log RMSE excluding the six low-activity zones',fontsize=10)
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
    # Compact print-size diagnostics: one shared legend and explicit size ticks.
    names=['HistoricalMean','LinearRegression','Ridge','Lasso','RandomForest','XGBoost','GBT']
    fig,axes=plt.subplots(2,2,figsize=(6.5,4.5))
    labels={'RMSLE':'Log RMSE','train_seconds':'Fit seconds','prediction_seconds':'Prediction seconds','peak_rss_mb':'Peak process RSS (MB)'}
    for ax,metric in zip(axes.flat,labels):
        for name in names:
            q=learning[(learning.fleet=='yellow')&(learning.model==name)].sort_values('requested_rows')
            ax.plot(q.requested_rows/1000,q[metric],'o-',ms=3,label=name)
        ax.set(xscale='log',xlabel='Training rows (thousands)',ylabel=labels[metric])
        ax.set_xticks([25,75,250],['25','75','250']);ax.xaxis.set_minor_locator(NullLocator())
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,fontsize=7,frameon=False)
    fig.tight_layout(rect=[0,0,1,.87]);fig.savefig(ROOT/'figures/report_resources.png');plt.close(fig)
    for dimension in ['Borough','demand_level']:
        fig,axes=plt.subplots(1,2,figsize=(6.5,3.3),sharey=False)
        for ax,fleet in zip(axes,['yellow','fhvhv']):
            q=groups[(groups.fleet==fleet)&(groups.dimension==dimension)&groups.model.isin(names)]
            wide=q.pivot(index='group',columns='model',values='RMSLE').reindex(columns=names)
            if dimension=='demand_level':wide=wide.reindex(['0','1-4','5-19','20-99','100+'])
            wide.plot.bar(ax=ax,legend=False)
            ax.set(title='HVFHV' if fleet=='fhvhv' else 'YELLOW',ylabel='Log RMSE',xlabel='')
            ax.tick_params(axis='x',rotation=35,labelsize=7)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,fontsize=7,frameon=False)
        fig.tight_layout(rect=[0,0,1,.83]);fig.savefig(ROOT/f'figures/report_errors_{dimension}.png');plt.close(fig)
    order=['NoReposition']+order+['Oracle']
    fig,axes=plt.subplots(1,3,figsize=(6.5,3.7),sharey=True)
    for ax,fleet in zip(axes,FLEETS):
        q=dispatch[(dispatch.fleet==fleet)&(dispatch.scenario=='base')].set_index('model').reindex(order)
        ax.barh(order,100*q.realized_cost/q.loc['NoReposition','realized_cost'],color=[{'XGBoost':'#c34848','XGBoostCross':'#786bc4','Oracle':'#3a8b75'}.get(name,'#8995a1') for name in order])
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
    paragraph(doc,'IEOR 4525 project: five-part study aligned with the team checklist')
    test=pd.read_csv(ROOT/'results/test_metrics.csv');cv=pd.read_csv(ROOT/'results/cross_validation.csv')
    dispatch=pd.read_csv(ROOT/'results/dispatch_summary.csv');learning=pd.read_csv(ROOT/'results/learning_curves.csv')
    groups=pd.read_csv(ROOT/'results/group_errors.csv');audit=pd.read_csv(ROOT/'results/data_audit.csv')
    if '--skip-figures' not in sys.argv:report_figures(test,dispatch,learning,groups)
    if '--figures-only' in sys.argv:return
    required=['HistoricalMean','LinearRegression','Lasso','RandomForest','XGBoost']
    for fleet in ['yellow','fhvhv']:
        sub=test[(test.fleet==fleet)&test.model.isin(required)];best=sub.loc[sub.RMSLE_excl_empty.idxmin()]
        paragraph(doc,f'For {fleet.upper()}, {best.model} has the lowest 2024 log-scale RMSE among the five required models: {best.RMSLE_excl_empty:.4f} excluding the six designated low-activity zones, and {best.RMSLE:.4f} across all zones. Its all-zone count MAE is {best.MAE:.3f} pickups per zone-hour.')
    paragraph(doc,'Yellow and high-volume for-hire vehicles (HVFHV, including Uber/Lyft) form the main study. Green is a supplementary service with a conservative operating-area analysis. All formal fits use every eligible training row; fixed stratified subsets are used only for tuning, solver diagnostics, feature ablations and learning curves. The five sections map to the five team responsibilities.')
    heading(doc,'1. Data Collection and Preprocessing',1)
    paragraph(doc,'Person 1 supplies reproducible hourly data and diagnostic evidence. We use all 24 monthly Yellow, Green and HVFHV files for 2023–2024. Ordinary FHV is excluded. Canonical inputs are the repository’s data/processed panels; download URLs and hashes are recorded with the project.',('New York City Taxi and Limousine Commission, “TLC Trip Record Data,” trip files and zone metadata, accessed December 5, 2026.','TLC Trip Record Data','https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page'))
    paragraph(doc,'Each service has 263 location IDs, including EWR, on 17,544 local clock-hour slots: 4,614,072 rows. A shared grid supports aligned service comparisons; it does not imply identical pickup permissions. Exact duplicate records are kept once. Yellow/Green negative-fare rows matched to a positive-fare trip by vendor, pickup/dropoff timestamps and zones are removed; unmatched negatives remain. Pickups must fall inside their file’s month and zones 1–263.')
    table(doc,audit[['fleet','zones','zone_hours','valid_pickups']].rename(columns={'fleet':'Service','zones':'Zones','zone_hours':'Zone-hours','valid_pickups':'Clean pickups'}),[.9,.7,1.7,3.2],decimals=0)
    quality=pd.read_csv(ROOT/'results/raw_quality_summary.csv')
    caption(doc,'Cleaning audit across all 72 monthly files. Stages are sequential, so removed counts do not overlap.')
    for _,r in quality.iterrows():
        paragraph(doc,f'{r.fleet.upper()}: {int(r.raw_rows):,} raw rows; {int(r.exact_duplicates_removed):,} exact duplicates and {int(r.matched_reversals_removed):,} matched reversals removed. A further {int(r.outside_nominal_month_or_missing_time):,} rows fail the nominal-month/time filter and {int(r.invalid_pickup_zone):,} fail the pickup-zone filter; {int(r.retained_pickups):,} pickups remain.')
    zeros=pd.read_csv(ROOT/'results/panel_zero_audit.csv');table(doc,zeros[['fleet','panel_rows','zero_pickup_cells']],[1.2,2.65,2.65],decimals=0)
    paragraph(doc,'Dense zero cells are groups with no retained pickups. They are not proof of true zero demand when recording is missing. The separate monthly audit preserves every removal count; zero-distance trips remain demand observations.')
    heading(doc,'1.1 Missing recording and local clock time')
    gap=pd.read_csv(ROOT/'results/september_gap_audit.csv');g=gap.groupby('fleet')[['pickups','previous_week','airport_pickups']].sum().loc['yellow']
    paragraph(doc,f'Yellow has a suspected 83-hour recording gap, September 21, 2023 13:00 through September 24 23:00: {int(g.pickups):,} pickups versus {int(g.previous_week):,} one week earlier. The airport zones still contain {int(g.airport_pickups):,} pickups. This supports a recording-gap treatment, not an officially verified cause. These hours are excluded as targets. Feature sources use the most recent valid same-hour-of-week value; imputation flags also cover later weekly references and cross-service inputs.')
    paragraph(doc,'TLC timestamps have no UTC offset. The two autumn 01:00 hours cannot be reconstructed individually. We retain local clock labels: spring’s nonexistent hour is seasonally filled for inputs, autumn’s merged count is halved, and all four transition slots are excluded as targets. Clock-slot lags near transitions are approximations. Weather is already labeled in New York time and is not converted again. Congestion source gaps extend three hours beyond a pickup gap to cover the retained maximum trip duration.')
    heading(doc,'1.2 Green service restrictions')
    paragraph(doc,'We audit Green trip_type before interpreting service geography: 1 denotes street-hail, 2 dispatch, and other values remain unknown. We do not discard all records from restricted or unresolved zones. Street-hail airport exclusions do not establish a blanket ban on airport dispatch.',('New York City Taxi and Limousine Commission, “Resolution Approving Street Hail Livery Pilot Program,” May 3, 2023, p. 1 and notes 1–2.','Resolution Approving Street Hail Livery Pilot Program','https://www.nyc.gov/assets/tlc/downloads/pdf/SHL_Pilot_Resolution_05_03_2023.pdf'))
    types=pd.read_csv(ROOT/'results/green_trip_type_audit.csv').groupby('trip_type').trips.sum().reset_index();table(doc,types,[3.,3.5],decimals=0)
    paragraph(doc,'These trip-type counts precede cleaning and include unknown location IDs. The field is driver-editable, so it is an audit category rather than proof that a trip is lawful.',('New York City Taxi and Limousine Commission, “Data Dictionary—LPEP Trip Records,” trip_type definition.','Data Dictionary—LPEP Trip Records','https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf'))
    elig=pd.read_csv(ROOT/'results/green_eligibility.csv');n_allowed=int(elig.green_dispatch_subset.sum())
    paragraph(doc,f'The conservative map marks outer-borough nonairport zones as eligible, JFK/LGA as street-hail excluded, and Manhattan/EWR as unresolved. Unresolved does not mean prohibited: this deliberately omits eligible Upper Manhattan territory until a full boundary analysis is available. Removing the six scenario-excluded zones leaves {n_allowed} Green dispatch destinations. Forecasts still cover all 263 zones.')
    heading(doc,'1.3 Exploratory evidence from 2023')
    eda=pd.read_csv(ROOT/'results/eda_summary.csv')
    for r in eda.itertuples():
        paragraph(doc,f'{r.fleet.upper()}, January–November 2023: {100*r.zero_fraction:.1f}% of eligible zone-hours have zero pickups. Count skewness is {r.raw_skew:.2f}, versus {r.log_skew:.2f} after log1p; the 20 busiest zones account for {100*r.top20_share:.1f}% of pickups. These differences motivate the log target and separate all-zone, low-activity-excluded and busy-zone scores.')
    picture(doc,ROOT/'figures/eda_distribution.png','EDA 1. Count and log distributions; all panels use eligible January–November 2023 rows.')
    picture(doc,ROOT/'figures/eda_temporal.png','EDA 2. Weekday/weekend profiles and monthly means motivate calendar interactions and chronological validation.')
    picture(doc,ROOT/'figures/eda_spatial.png','EDA 3. Spatial concentration. Maps omit locations absent from the supplied zone polygons; tables retain all 263 IDs.')
    paragraph(doc,'Additional saved figures show holiday profiles, normalized cross-service profiles and the distribution of low-demand zones. These are descriptive associations, not causal effects. A separate annual-volume table describes the already-held-out 2024 drift after configuration freezing; it is not used to select features.')
    drift=pd.read_csv(ROOT/'results/annual_drift.csv');drift['growth_percent']=100*drift.pop('growth')
    table(doc,drift,[.8,1.9,1.9,1.9],decimals=2)
    paragraph(doc,'These are recorded-trip totals. Changes can reflect recording coverage as well as travel demand, particularly for Yellow given the suspected 2023 gap.')
    heading(doc,'2. Feature Engineering',1)
    paragraph(doc,'Person 2 uses nyc_flux/features.py as the single feature definition. At the start of target hour t, the response is log(1 + pickups during [t,t+1 hour)). Trip and weather inputs come from earlier labeled hours; calendar information describes t. Numeric count features are already log1p transformed.')
    rows=[['Zone/calendar','Zone, borough, hour, weekday, month, weekend, cyclic encodings; hour_of_week tested diagnostically but excluded from formal models, following PR 10.'],['Holidays','holiday_federal, holiday_partial_closure, holiday_eve_period: 18, 16, 18 dates across both years.'],['History','Lags 1/2/3/24/168; prior 3/24-hour means and their log difference; same-hour mean across up to 8 past weeks.'],['Anomaly','anom_3h: log1p recent 3-hour mean minus log1p median of equivalent 3-hour means over four previous weeks.'],['Neighbors','Team 50-foot-tolerance polygon-contact graph with five-nearest-centroid supplementation. Mean and distance-weighted prior demand; nbr_anom_3h averages available neighbor anomalies.'],['Weather','Separate weather_type, temperature and precipitation, plus 3-hour rain, snow, wind and humidity.'],['Dropoffs/congestion','Completed prior-hour dropoffs; own-service completed-trip speed versus the six-week same-hour median.'],['Optional','Cross-service demand and special events are separate additions, excluded from the main model.']]
    table(doc,pd.DataFrame(rows,columns=['Group','Definition']),[1.15,5.35])
    paragraph(doc,'The three-hour window tracks short changes; 24 and 168 hours capture daily and weekly recurrence. The team’s updated 8-week seasonal mean and four-week anomaly baseline are retained. ACF diagnostics and the five-fold feature ablations provide supporting evidence, not a guarantee that one window is universally optimal. No history is replaced by future observations; early weekly averages use available past weeks only.')
    picture(doc,ROOT/'figures/eda_acf.png','EDA 4. Raw and seasonally centered autocorrelation on the complete clock grid, preserving gaps.')
    picture(doc,ROOT/'figures/eda_neighbors.png','EDA 5. Correlations after zone × hour-of-week centering, grouped by polygon contact.')
    paragraph(doc,'The EDA contact graph is deliberately distinct from the main prediction graph, which retains the team’s nearest-neighbor supplementation. PR 10 found no single alternative neighbor definition best for both services. Its new nbr_anom_3h averages available neighboring anom_3h values, renormalizing weights for missing values. The transport network is a third, distance-based object; adjacency correlations are descriptive and may reflect shared borough effects.',('Grace Shiyuan Xu, “Add nbr_anom_3h feature, EDA scripts and feature-engineering report,” NYC-Cab-Flux-prediction, pull request 10, merged December 5, 2026 (New York time), methods and validation tables.','Add nbr_anom_3h feature, EDA scripts and feature-engineering report','https://github.com/Cynthia5777/NYC-Cab-Flux-prediction/pull/10'))
    paragraph(doc,'Six representative Open-Meteo points supply borough/EWR archived reanalysis. weather_type groups WMO codes into clear, cloudy/fog, drizzle, rain and snow; temperature and precipitation remain distinct numeric predictors. Linear models one-hot encode categories. XGBoost uses native categories; RandomForest and GBT follow the team’s numerical-ID convention, whose arbitrary zone ordering is a limitation. The 255-category HGB restriction does not apply to XGBoost.',('Open-Meteo, “Historical Weather API,” reanalysis variables and timestamps.','Historical Weather API','https://open-meteo.com/en/docs/historical-weather-api'))
    picture(doc,ROOT/'figures/eda_weather_congestion.png','EDA 6. Weather and congestion associations with demand; these unadjusted relationships do not establish causality.')
    paragraph(doc,'Congestion is log(seasonal baseline speed / last-hour speed), using only completed trips and a 20-pseudo-trip borough shrinkage. Positive values mean slower than usual. Main Yellow/HVFHV models use their own service’s speeds; Green lacks a matching speed source and omits this feature. The cross experiment adds three other-service demand columns and the associated imputation information while retaining the same own-service speed. Known gaps are repaired source by source. Completed trips can overrepresent faster trips, and archive lagging does not establish real-time publication availability.')
    paragraph(doc,'The holiday flags are modeling categories: holiday_federal is the selected broad-closure subset, not all federal holidays; Columbus and Veterans Day are partial closures. Weekday cultural/religious school closures are included by the team’s date list. Special events remain optional. One-hot encoding, imputation and scaling are fitted within training folds. Redundant calendar/borough encodings allow different model classes to use different representations; they are not independent causal effects.')
    heading(doc,'3. Model Training and Cross Validation',1)
    paragraph(doc,'Person 3 fits the required HistoricalMean, unregularized LinearRegression, Lasso, RandomForest and XGBoost models, plus Ridge and the team’s HistGradientBoosting (GBT) reference. HistoricalMean averages log targets by zone, weekday and hour, with zone/global fallbacks. SeasonalNaive uses the previous week. All final and formal CV fits use every eligible training row; no training cap is applied.')
    paragraph(doc,'All formal runs call the team’s make_folds(), final_test_fold() and evaluate(). Five expanding folds validate July through November 2023. The initial week is warmup. Following merged PR 9, there is no purge gap: each fold uses all eligible hours before validation starts. A historical target reappearing as a later lag is not future leakage because it is already observed at prediction time. Final training ends December 31, 2023 at 23:00, and the complete eligible 2024 year is evaluated with frozen models.')
    paragraph(doc,'Tuning compares variants on the five 2023 folds using a fixed proportional month × borough × hour sample of at most 120,000 training rows per fold. Singleton strata are pooled when necessary; a sample hash verifies common rows across models. Validation is never sampled. The main selection score is mean log RMSE excluding the team’s six low-activity zones, with all-zone/busy-zone scores retained. Because the zone list was informed by 2023–2024 data, this scope has retrospective selection limitations.')
    paragraph(doc,'Boosting early stopping uses a chronological tail wholly inside each training interval, without overlapping target hours; it does not use the fold’s scored validation month. Selected iteration counts are frozen from the median of the inner stopping counts for the chosen variant. The full-data CV scores are post-selection descriptions, not nested unbiased estimates. 2024 is excluded from this round’s parameter choices; prior project iterations already examined that archive, so it is not an untouched external validation.')
    chosen=[]
    for fleet in FLEETS:
        params=json.loads((ROOT/f'results/params_{fleet}.json').read_text())
        for name,value in params.items():chosen.append(dict(Service=fleet,Model=name,Parameters=json.dumps(value,sort_keys=True)))
    table(doc,pd.DataFrame(chosen),[.7,1.25,4.55])
    heading(doc,'3.1 Regularization and solvers')
    paragraph(doc,'Ridge penalizes squared coefficients; Lasso penalizes absolute coefficients and can set them to zero. Numeric standardization occurs inside the fold. The intercept is unpenalized. Centered X-transpose-X and X-transpose-y are sufficient for the implemented OLS/Ridge solves and an equivalent compressed Lasso problem. Independent numerical checks compare against sklearn; solver timing experiments compare Gram Cholesky, lsqr/default Ridge and direct warm-start coordinate-descent Lasso.',('Scikit-learn developers, “Lasso,” objective and regularization parameter.','Lasso','https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html'))
    for fleet in ['yellow','fhvhv']:
        picture(doc,ROOT/f'figures/regularization_{fleet}.png',f'Regularization ({fleet}): coefficient paths on the fixed diagnostic sample and mean five-fold selection errors.')
        sol=pd.read_csv(ROOT/f'results/solver_{fleet}.csv');table(doc,sol[['model','solver','alpha','fit_seconds','RMSLE','converged']],[.65,2.0,.65,.9,1.,1.3],decimals=4)
    heading(doc,'3.2 Tree complexity and computation')
    paragraph(doc,'RandomForest variants change tree count, depth, minimum leaf size and feature fraction. Every fit receives the full eligible formal training set; individual bootstrap trees sample with replacement as part of the algorithm. XGBoost compares tree caps, learning rates, depths, child Hessian thresholds, row/column fractions and L1/L2 leaf penalties. Learning rate shrinks each additive tree update; depth controls interactions; minimum child weight restricts summed Hessian mass, not a general count of observations. Row/column sampling randomizes training cases/features, and L1/L2 regularize leaf scores.',('XGBoost developers, “XGBoost Parameters,” tree-booster parameters.','XGBoost Parameters','https://xgboost.readthedocs.io/en/stable/parameter.html'))
    paragraph(doc,'A one-factor-at-a-time sweep is a controlled comparison, not an exhaustive search over interactions. Tuning tables retain requested caps, stopping iterations and whether a cap was reached; reaching a cap is not proof of convergence. GBT is an additional sklearn reference, not another name for XGBoost.')
    conv=pd.concat([pd.read_csv(ROOT/f'results/tuning_{f}.csv').assign(service=f) for f in FLEETS])
    conv=conv[conv.model.isin(['XGBoost','GBT'])].groupby(['service','model']).agg(min_iterations=('stopping_iterations','min'),max_iterations=('stopping_iterations','max'),cap_hits=('hit_iteration_limit','sum')).reset_index()
    table(doc,conv,[.8,1.3,1.45,1.45,1.5],decimals=0)
    caption(doc,'Full-data CV on the updated PR 10 inputs, after parameter selection on stratified tuning subsets. All final fits omit hour_of_week; its variants remain diagnostic.')
    c=cv.groupby(['fleet','model'])[['RMSLE_excl_empty','RMSLE','MAE','MASE']].mean().reset_index();table(doc,c,[.7,1.4,1.25,1.,1.,1.15],decimals=4)
    heading(doc,'4. Evaluation and Comparative Experiments',1)
    paragraph(doc,'Person 4 uses the canonical team metric and breakdown functions. Log RMSE is primary; log MAE, count MAE/RMSE and log MASE are also retained. MASE divides held-out log MAE by training-period seasonal-naive error. A value below one is relative to that training scale, not necessarily superiority to naive predictions on the same test rows; those direct predictions are also scored.')
    paragraph(doc,'Three scopes are reported: all 263 zones, excluding IDs 2/103/104/105/110/199, and busy zones averaging at least one pickup/hour before July 2023. The six zones are low-activity, not all literally zero or legally inaccessible. Green additionally reports eligibility and positive-demand diagnostics; positive-demand filtering is never a training rule.')
    for fleet in ['yellow','fhvhv']:
        scores=test[(test.fleet==fleet)&test.model.isin(required+['Ridge','GBT'])].set_index('model')
        winner=scores.RMSLE_excl_empty.idxmin();best=scores.loc[winner,'RMSLE_excl_empty']
        baseline=scores.loc['HistoricalMean','RMSLE_excl_empty'];change=100*(baseline-best)/baseline
        paragraph(doc,f'{fleet.upper()}: among the seven main models, {winner} has the lowest observed 2024 log RMSE excluding the six low-activity zones ({best:.4f}), versus {baseline:.4f} for HistoricalMean, a {change:.1f}% reduction. This is a retrospective ranking of the frozen model comparisons, not a new tuning decision.')
    for fleet in ['yellow','fhvhv','green']:
        q=test[test.fleet==fleet][['model','RMSLE_excl_empty','RMSLE','RMSLE_busy','MAE','MASE']]
        caption(doc,f'{fleet.upper()} 2024 results; {int(test[test.fleet==fleet].test_rows.iloc[0]):,} eligible test rows. Green is supplementary.')
        table(doc,q,[1.4,1.15,1.,1.05,1.,.9],decimals=4)
    picture(doc,ROOT/'figures/report_accuracy.png','Held-out accuracy on the team’s main zone scope.')
    heading(doc,'4.1 Error patterns and busy periods')
    paragraph(doc,'Breakdowns use borough, local hour and observed demand bands 0, 1–4, 5–19, 20–99 and 100+. Following the team’s evaluate-period diagnostic convention, city_busy denotes the top 5% of city totals and zone_busy exceeds each zone’s own 95th percentile within the scored period. These outcome-defined masks describe performance after prediction; they do not enter forecasts or select parameters.')
    busy=pd.read_csv(ROOT/'results/busy_periods.csv');b=busy[(busy.model=='XGBoost')&(busy.period!='all')][['fleet','period','rows','RMSLE','MAE']];table(doc,b,[.75,1.4,1.4,1.45,1.5],decimals=4)
    picture(doc,ROOT/'figures/report_hours.png','Count MAE by target hour.')
    picture(doc,ROOT/'figures/report_errors_Borough.png','Borough error comparison on held-out 2024.')
    picture(doc,ROOT/'figures/report_errors_demand_level.png','Demand-band errors are retrospective diagnostics, not forecast-time strata.')
    g=groups[(groups.fleet=='green')&(groups.model=='XGBoost')&groups.dimension.isin(['pickup_eligibility','nonzero_diagnostic'])][['group','rows','RMSLE','MAE']];table(doc,g,[3.1,1.2,1.1,1.1],decimals=4)
    heading(doc,'4.2 Cross-service and feature-group comparisons')
    cross=pd.read_csv(ROOT/'results/cross_fleet_bootstrap.csv');table(doc,cross[['fleet','combined_minus_own_MAE','ci_low','ci_high']],[.8,2.7,1.5,1.5],decimals=5)
    paragraph(doc,'Differences are cross-added minus own-only mean daily count MAE; negative favors adding other-service history. Both models use the same full training rows, frozen XGBoost parameters and test rows. The 1,000-replicate daily bootstrap gives equal weight to days and preserves within-day dependence, but conditions on fitted models and does not capture all multi-day or fitting uncertainty.')
    for _,r in cross[cross.fleet.isin(['yellow','fhvhv'])].iterrows():
        interpretation=('supports lower error with cross-service inputs' if r.ci_high<0 else 'supports higher error with cross-service inputs' if r.ci_low>0 else 'includes zero, so the sign is uncertain under this resampling design')
        paragraph(doc,f'{r.fleet.upper()}: the daily mean count-MAE difference is {r.combined_minus_own_MAE:+.5f}, with interval [{r.ci_low:+.5f}, {r.ci_high:+.5f}]. The interval {interpretation}.')
    events=pd.read_csv(ROOT/'results/special_event_ablation.csv');table(doc,events,[.8,1.4,1.4,1.45,1.45],decimals=4)
    paragraph(doc,'Special-event additions and feature ablations are exploratory. The inherited event definitions and prior versions were developed with the archive accessible. No post-test improvement is fed back into the selected main model. The saved per-zone cross-service correlations and residual correlation matrix describe association rather than causal substitution.')
    for fleet in ['yellow','fhvhv']:
        ab=pd.read_csv(ROOT/f'results/ablation_{fleet}.csv').groupby('variant')[['RMSLE_excl_empty','MAE']].mean().reset_index();caption(doc,f'{fleet}: five-fold feature ablations on identical stratified training subsets.');table(doc,ab,[3.3,1.6,1.6],decimals=4)
        paired=pd.read_csv(ROOT/f'results/ablation_{fleet}.csv').pivot(index='fold',columns='variant',values='RMSLE_excl_empty')
        delta=paired['main']-paired['without_neighbor_anomaly'];wins=int((delta<0).sum())
        paragraph(doc,f'In this XGBoost comparison, including nbr_anom_3h lowers log RMSE in {wins} of five folds; its mean included-minus-removed difference is {delta.mean():+.5f}. These results use this study\'s own-service features and fixed sampled-training protocol. They are distinct from PR 10\'s Ridge/HGB experiment and need not reproduce its fold-by-fold findings.')
    heading(doc,'4.3 Learning curves and resource use')
    picture(doc,ROOT/'figures/report_resources.png','Yellow learning curves: accuracy, fit time, prediction time and peak process RSS. Corresponding three-service tables are saved.')
    paragraph(doc,'All model classes receive the same stratified sample at each size: 25,000, 75,000 and 250,000 rows. November is the fixed validation interval, with no purge gap, following PR 9. Parameters remain frozen. Peak RSS includes loaded data and native allocations; it is sampled every 20 ms. Timings run on the same machine with up to two model processes and three threads per process, with occasional audit work, so they are not isolated-machine benchmarks.')
    runtime=test[test.model.isin(required[1:]+['Ridge','GBT'])][['fleet','model','train_rows','train_seconds','prediction_seconds','peak_rss_mb']];table(doc,runtime,[.65,1.45,1.1,1.1,1.1,1.1],decimals=2)
    heading(doc,'5. Vehicle Repositioning Optimization',1)
    paragraph(doc,'Person 5 converts frozen predictions into matched operational scenarios. Available vehicles are simulated, because trip records do not reveal idle supply. The transportation LP minimizes movement cost plus a penalty for unmet forecast demand:')
    paragraph(doc,'minimize Σ c(i,z)x(i,z) + ρΣu(z)').alignment=1
    paragraph(doc,'subject to Σz x(i,z) ≤ s(i); Σi x(i,z) + u(z) ≥ d(z); x,u ≥ 0.').alignment=1
    paragraph(doc,'Demand is exp(predicted log demand) − 1, clipped at zero. The base threshold sets forecasts below 0.5 to zero, then rounds positive demand upward to integer cars. Thresholds 0 and 1 test sensitivity. Integer supply and demand yield integral transportation solutions; integrality and feasibility are checked after HiGHS optimization.',('SciPy developers, “scipy.optimize.linprog,” HiGHS interface.','scipy.optimize.linprog','https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html'))
    paragraph(doc,'The network is the symmetric union of each zone’s 12 nearest centroids, including itself, with a 30-km radius limit. It is separate from prediction adjacency. Base costs are $2 per straight-line km, plus a $10 scenario surcharge on an interzone arc touching EWR; the surcharge is not a quoted toll. Cost rates $1 and $4/km are sensitivity cases. Road paths, bridge access and arrival times are not modeled.')
    paragraph(doc,f'Green dispatch and realized service use the same conservative {n_allowed}-zone subset. The six low-activity scenario zones have zero supply/demand and no incoming arcs. These are explicit experiment scopes, not universal claims about pickup law. Unassigned vehicles stay at origin; vehicles outside allowed service areas cannot satisfy local demand.')
    table(doc,pd.DataFrame([['Supply total','80% of historical predicted demand; 60% and 100% sensitivity'],['Supply distribution','70% prior dropoff shares + 30% historical-demand shares, with smoothing and allowed-area renormalization'],['Penalty','Base $20 per unmet pickup; $5 sensitivity'],['Dates','15th of each 2024 month at 02:00, 08:00, 14:00, 20:00: 48 preselected hours'],['Capacity','One pickup per available car during the one-hour scenario']],columns=['Item','Assumption']),[1.3,5.2])
    paragraph(doc,'All policies share the same hour, supply and cost assumptions. Realized cost uses actual unmet pickups, not forecast shortage. Oracle uses actual demand in the same network, without a forecast threshold, as a perfect-information lower bound. All regret values are checked against that bound. Scenario dollars are not observed business savings.')
    base=dispatch[dispatch.scenario=='base']
    for fleet in ['yellow','fhvhv','green']:
        d=base[base.fleet==fleet][['model','forecast_MAE','realized_cost','service_rate','regret']].copy();d.service_rate*=100
        caption(doc,f'{fleet.upper()}: mean across the 48 matched base-scenario hours.');table(doc,d,[1.45,1.1,1.35,1.,1.6],decimals=2)
        candidates=base[(base.fleet==fleet)&~base.model.isin(['Oracle','NoReposition'])];acc=candidates.loc[candidates.forecast_MAE.idxmin()];cost=candidates.loc[candidates.realized_cost.idxmin()]
        paragraph(doc,f'{fleet.upper()}: the smallest matched-hour forecast MAE is obtained by {acc.model}; the smallest realized cost among forecast policies is obtained by {cost.model}. '+('These rankings agree at the top.' if acc.model==cost.model else 'These rankings differ: minimizing symmetric prediction error need not minimize asymmetric shortage and movement costs.'))
    picture(doc,ROOT/'figures/report_dispatch.png','Scenario cost relative to no repositioning. Green covers only its conservative operating subset.')
    caption(doc,'XGBoost sensitivity. Cost totals under different penalties are different objectives, not directly comparable quality scores.')
    d=dispatch[dispatch.model=='XGBoost'][['fleet','scenario','realized_cost','service_rate','move_cost']].copy();d.service_rate*=100;table(doc,d,[.65,1.65,1.4,1.3,1.5],decimals=2)
    paragraph(doc,'The principal limitations are retrospective weather availability, manually identified gaps, local-clock DST approximations, previously inspected historical test data, numerical zone IDs for sklearn tree models, and a conservative Green scope. Deployment requires verified live publication times, actual idle supply, road travel costs and a complete service-permission map. The team’s separate feature-engineering report and linear-model results remain available under reports/feature_engineering and results/linear; their different designs are not pooled into these experiments. The saved checklist maps every deliverable to code and results, while the notebook explains the five sections through short worked examples.')
    out=ROOT/'NYC_Taxi_Report.docx';doc.save(out)
    for marker,text,title,url in NOTES:
        temporary=out.with_name('report_with_note.tmp.docx')
        subprocess.run([sys.executable,str(ROOT/'src/insert_note.py'),str(out),'--kind','footnote',
            '--marker',marker,'--text',text,'--link-text',title,'--link-url',url,'--out',str(temporary)],check=True)
        temporary.replace(out)
    print('Report created',out)
if __name__=='__main__':main()
