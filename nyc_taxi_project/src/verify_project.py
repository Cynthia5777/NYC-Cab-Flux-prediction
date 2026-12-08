"""Focused checks for causal features, metric scales, categorical models and LP restrictions."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Lasso, Ridge, LinearRegression
from part1_data import ROOT,REPO
from part3_models import GramLasso,GramRidge,metrics,sample_training,SEED,MODEL_NAMES,team_cv
from part5_optimization import transport_network,solve_dispatch
sys.path.insert(0,str(REPO))
from nyc_flux import features as f

def verify_core():
    # Finished-trip feature: an observation in hour h first affects forecast h+1.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        hours=pd.date_range('2023-01-01',periods=1200,freq='h')
        source=pd.DataFrame({'dropoff_hour':np.repeat(hours,2),'zone_id':np.tile([1,2],len(hours)),
            'service':'yellow','n_trips':10,'miles':10.,'minutes':60.})
        path=Path(tmp)/'dropoff_speed_hourly.parquet';source.to_parquet(path,index=False)
        borough=pd.Series(['Queens','Queens'],index=[1,2])
        base=f._zone_rel_speed(Path(tmp),hours,np.array([1,2]),borough,services=('yellow',)).reshape(-1,2)
        source.loc[(source.dropoff_hour==hours[1100])&(source.zone_id==1),'miles']=1.
        source.to_parquet(path,index=False)
        changed=f._zone_rel_speed(Path(tmp),hours,np.array([1,2]),borough,services=('yellow',)).reshape(-1,2)
        assert np.allclose(base[:1101],changed[:1101],equal_nan=True)
        assert changed[1101,0]>base[1101,0]
        other=source.copy();other['service']='fhvhv';other['miles']*=3
        pd.concat([source,other]).to_parquet(path,index=False)
        only_own=f._zone_rel_speed(Path(tmp),hours,np.array([1,2]),borough,services=('yellow',)).reshape(-1,2)
        assert np.allclose(changed,only_own,equal_nan=True)
    from nyc_flux.calendar_events import event_flags,HOLIDAY_COLUMNS
    days=pd.date_range('2023-01-01','2024-12-31',freq='D')
    assert event_flags(days)[HOLIDAY_COLUMNS].sum().tolist()==[18,16,18]
    assert not set(f.SPECIAL_EVENT_COLUMNS)&set(f.feature_columns())
    gap=np.array([False]*168+[True]*3+[False]*5)
    panel=pd.DataFrame({'z':np.arange(len(gap))})
    filled=f._seasonal_fill(panel,gap)
    assert np.array_equal(filled.iloc[168:171,0],np.array([0,1,2]))
    # Equivalent compressed objective versus independent direct Lasso.
    rng=np.random.default_rng(4525)
    x=rng.normal(size=(600,12));x[:,11]=x[:,0]+x[:,1]
    y=x[:,0]*2-x[:,3]+rng.normal(0,.1,600)
    a=GramLasso(alpha=.01,tol=1e-9).fit(sparse.csr_matrix(x),y)
    b=Lasso(alpha=.01,tol=1e-9,max_iter=50000).fit(x,y)
    assert np.max(np.abs(a.predict(x)-b.predict(x)))<1e-5
    for alpha in [0., .1, 10.]:
        a=GramRidge(alpha=alpha).fit(sparse.csr_matrix(x),y)
        b=(LinearRegression() if alpha==0 else Ridge(alpha=alpha)).fit(x,y)
        assert np.max(np.abs(a.predict(x)-b.predict(x)))<1e-6
    # A singleton stratum must not make deterministic inner sampling fail.
    sample_frame=pd.DataFrame({'time':pd.date_range('2023-01-01',periods=1000,freq='h'),
        'borough':0,'hour':0})
    sample_frame.loc[999,'borough']=1
    sampled=sample_training(sample_frame,300)
    assert len(sampled)==300 and sampled.index.equals(sample_training(sample_frame,300).index)
    import inspect
    assert inspect.signature(f.build_features).parameters['cross_with'].default is None
    assert {'same_hour_8wk_mean','anom_3h','nbr_anom_3h'} <= set(f.feature_columns())
    adjacency=pd.read_csv(REPO/'data/processed/zone_boundary_neighbors.csv')
    pairs=set(zip(adjacency.zone_id,adjacency.neighbor_id))
    assert len(pairs)==692 and all((b,a) in pairs and a!=b for a,b in pairs)
    mat,_=f._neighbor_matrices(np.arange(1,264),adjacency)
    assert np.isfinite(mat).all() and np.isin(np.round(mat.sum(axis=1),6),[0.,1.]).all()
    # EWR interzone surcharge is a model assumption, applied in both directions.
    ewr=transport_network(np.array([[0.,2.],[2.,0.]]),zones=np.array([1,2]))
    assert np.allclose(ewr[2][ewr[0]!=ewr[1]],14.)
    m=metrics(np.array([0.,3.]),np.array([1.,1.]),2.)
    assert np.isclose(m['MAE'],1.5) and np.isclose(m['MASE'],np.log(2)/2)
    # No dispatch arc may target an excluded area. Stranded cars are not service.
    allowed=np.array([False,True])
    net=transport_network(np.array([[0.,2.],[2.,0.]]),eligible=allowed)
    assert allowed[net[1]].all()
    plan=solve_dispatch(np.array([0,3]),np.array([3,0]),net,20.)
    assert np.array_equal(plan['available']*allowed,[0,3])
    no_move=solve_dispatch(np.array([0,0]),np.array([3,0]),net,20.)
    assert (no_move['available']*allowed).sum()==0
    # Actual adapter outputs preserve the team's masks and local lag semantics.
    p=ROOT/'data/processed/features_yellow.parquet'
    df=pd.read_parquet(p,columns=['time','zone','pickups','target_log','lag_1','eligible','imputed','weather_type','temp_c','precip_mm'])
    z=df[df.zone==161].set_index('time')
    assert not z.loc['2023-09-21 13:00':'2023-09-24 23:00','eligible'].any()
    assert z.loc['2023-09-21 14:00','imputed']==1
    reference=z.loc[pd.Timestamp('2023-09-21 13:00')-pd.Timedelta(hours=168),'pickups']
    assert np.isclose(z.loc['2023-09-21 14:00','lag_1'],np.log1p(reference))
    assert not z.loc[pd.to_datetime(f.DST_HOURS),'eligible'].any()
    assert np.allclose(z.loc[z.eligible,'target_log'],np.log1p(z.loc[z.eligible,'pickups']))
    weather=pd.read_csv(REPO/'data/processed/weather_hourly_borough.csv',parse_dates=['ts'])
    wx=weather[weather.borough=='Manhattan'].set_index('ts')
    stamp=pd.Timestamp('2024-01-15 08:00');previous=wx.loc[stamp-pd.Timedelta(hours=1)]
    assert z.loc[stamp,'weather_type']==f._WMO_GROUP[previous.weather_code]
    assert np.isclose(z.loc[stamp,'temp_c'],previous.temperature_2m)
    assert np.isclose(z.loc[stamp,'precip_mm'],previous.precipitation)
    catalog=json.loads((ROOT/'results/feature_catalog.json').read_text())
    assert 'own_imputed' in catalog['fhvhv']['own'] and 'imputed' not in catalog['fhvhv']['own']
    assert not any(c.startswith('x_') for c in catalog['fhvhv']['own'])
    assert 'own_zone_rel_speed' in catalog['fhvhv']['own']
    assert 'zone_rel_speed' not in catalog['fhvhv']['own']
    # PR 10 neighbor anomaly must use available-neighbor weights, on the main graph.
    nf=pd.read_parquet(p,columns=['time','zone','anom_3h','nbr_anom_3h'])
    stamp=pd.Timestamp('2023-03-10 12:00')
    hour=nf[nf.time==stamp].sort_values('zone')
    weights,_=f._neighbor_matrices(hour.zone.to_numpy(),pd.read_csv(REPO/'data/processed/zone_neighbors.csv'))
    values=hour.anom_3h.to_numpy();den=weights@np.isfinite(values).astype(float)
    expected=np.divide(weights@np.nan_to_num(values),den,out=np.full(len(values),np.nan),where=den>0)
    assert np.allclose(hour.nbr_anom_3h,expected,atol=1e-6,equal_nan=True)
    print('Core checks passed: finished-trip causality and holiday counts, gap fill/masks, DST, weather, Lasso, metrics, Green LP.')

def verify_completed():
    import nbformat
    from docx import Document
    cv=pd.read_csv(ROOT/'results/cross_validation.csv')
    assert len(cv)==105 and not cv.duplicated(['fleet','fold','model']).any()
    assert ((pd.to_datetime(cv.validation_start)-pd.to_datetime(cv.train_end))==pd.Timedelta(hours=1)).all()
    test=pd.read_csv(ROOT/'results/test_metrics.csv')
    assert len(test)==30 and np.isfinite(test[['RMSLE','MAE_log','MASE','MAE','RMSE']]).all().all()
    assert test.test_rows.eq(8782*263).all()
    lc=pd.read_csv(ROOT/'results/learning_curves.csv');assert len(lc)==63
    assert len(pd.read_csv(ROOT/'results/special_event_ablation.csv'))==3
    detail=pd.read_csv(ROOT/'results/dispatch_detail.csv');assert len(detail)==3*8*48*11
    assert detail.regret.ge(-1e-5).all() and detail.service_rate.between(0,1).all()
    raw=pd.read_csv(ROOT/'results/raw_quality_monthly.csv')
    assert len(raw)==72 and not raw.filename.duplicated().any()
    stages=['exact_duplicates_removed','matched_reversals_removed',
        'outside_nominal_month_or_missing_time','invalid_pickup_zone','retained_pickups']
    assert raw[stages].sum(axis=1).equals(raw.raw_rows)
    expected_totals={'yellow':78081820,'green':1438626,'fhvhv':471936107}
    assert raw.groupby('fleet').retained_pickups.sum().to_dict()==expected_totals
    frozen=json.loads((ROOT/'results/frozen_plan.json').read_text())
    assert frozen['formal_training']=='all eligible rows; no cap'
    assert frozen['gap_hours']==0 and frozen['team_input_commit']=='ac4ad98'
    assert frozen['features']==json.loads((ROOT/'results/feature_catalog.json').read_text())
    for fleet in ['yellow','green','fhvhv']:
        assert frozen['parameters'][fleet]==json.loads((ROOT/f'results/params_{fleet}.json').read_text())
        assert not any(frozen['parameters'][fleet][m].get('_hour_of_week',False) for m in ['LinearRegression','Ridge','Lasso'])
        tune=pd.read_csv(ROOT/f'results/tuning_{fleet}.csv')
        assert len(tune)==170 and tune.groupby('fold').sample_sha256.nunique().eq(1).all()
        df=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet',columns=['time','eligible'])
        for i,fold in enumerate(team_cv.make_folds(),1):
            expected=((df.time>=fold.train_start)&(df.time<fold.train_end)&df.eligible).sum()
            q=cv[(cv.fleet==fleet)&(cv.fold==i)]
            assert set(q.model)==set(MODEL_NAMES) and q.train_rows.eq(expected).all()
        fold=team_cv.final_test_fold()
        expected=((df.time>=fold.train_start)&(df.time<fold.train_end)&df.eligible).sum()
        assert test[(test.fleet==fleet)&(test.model!='SeasonalNaive')].train_rows.eq(expected).all()
        if fleet!='green':
            assert len(pd.read_csv(ROOT/f'results/solver_{fleet}.csv'))==11
            assert len(pd.read_csv(ROOT/f'results/ablation_{fleet}.csv'))==55
        p=pd.read_parquet(ROOT/f'results/predictions_{fleet}.parquet',columns=['pickups','XGBoost'])
        row=test[(test.fleet==fleet)&(test.model=='XGBoost')].iloc[0]
        actual=metrics(p.pickups,p.XGBoost,row.mase_scale)
        assert all(np.isclose(row[k],v,rtol=1e-5) for k,v in actual.items())
    assert set(pd.read_csv(ROOT/'results/busy_periods.csv').period)=={'all','city_busy','zone_busy'}
    nb=nbformat.read(ROOT/'NYC_Taxi_Project.ipynb',4)
    assert sum(c.cell_type=='markdown' and c.source.startswith('## ') for c in nb.cells)==5
    for c in nb.cells:
        if c.cell_type=='code':
            assert c.execution_count is not None and len(c.source.splitlines())<=20
            assert not any(o.output_type=='error' for o in c.outputs)
    doc=Document(ROOT/'NYC_Taxi_Report.docx')
    assert sum(p.style.name=='Heading 1' for p in doc.paragraphs)==5
    assert '[[SOURCE_' not in '\n'.join(p.text for p in doc.paragraphs)
    from datetime import datetime,timezone
    (ROOT/'results/verification.json').write_text(json.dumps({
        'checked_utc':datetime.now(timezone.utc).isoformat(),'passed':True,
        'cv_rows':len(cv),'final_metric_rows':len(test),'learning_curve_rows':len(lc),
        'dispatch_scenarios':len(detail),'notebook_code_cells':sum(c.cell_type=='code' for c in nb.cells),
        'report_sections':5,
        'checks':['finished-trip causality','own-speed excludes other services','holiday counts and default exclusion of events',
                  'gap seasonal repair and target masks','DST masks','previous-hour weather','Lasso objective equivalence',
                  'log/count metric scales','Green destination and realized service masks','Oracle lower bound',
                  'chronological folds and uncapped formal training','Gram OLS/Ridge objective equivalence',
                  'deterministic singleton-stratum sampling','72 raw file cleaning balances',
                  'frozen parameters and common tuning samples','prediction-to-score reconciliation',
                  'polygon-contact adjacency and EWR cost','executed notebook and native report structure']},indent=2))
    print('Completed checks passed: 105 CV fits, 30 final rows, 63 learning fits, 12672 dispatches, notebook and report.')
if __name__=='__main__':
    verify_core()
    if '--completed' in sys.argv:verify_completed()
