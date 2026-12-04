"""Focused scientific and deliverable integrity checks; no network required."""
from pathlib import Path
import json,tempfile
import numpy as np
import pandas as pd
import nbformat
from part1_data import ROOT,FLEETS,aggregate_month
from part5_optimization import transport_network,solve_dispatch
from part3_models import GramLasso
from sklearn.linear_model import Lasso
from scipy import sparse

def unit_checks():
    rng=np.random.default_rng(123)
    X=rng.normal(size=(3000,25));X[:,4]=X[:,0]+X[:,1]
    y=2+X[:,0]*2-X[:,2]+rng.normal(size=3000)
    for alpha in [.0001,.001,.01,.1]:
        a=GramLasso(alpha=alpha).fit(sparse.csr_matrix(X),y)
        b=Lasso(alpha=alpha,max_iter=50000,tol=1e-8).fit(X,y)
        assert np.max(np.abs(a.predict(X)-b.predict(X)))<.0002
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'green_tripdata_2023-01.parquet'
        pd.DataFrame({'lpep_pickup_datetime':pd.to_datetime(['2023-01-01 00:10','2023-01-01 00:20','2023-01-31 23:50','2023-02-01 00:00']),
            'lpep_dropoff_datetime':pd.to_datetime(['2023-01-01 01:10','2023-01-01 00:10','2023-02-01 00:10','2023-02-01 00:20']),
            'PULocationID':[2,2,3,2],'DOLocationID':[3,3,2,3]}).to_parquet(path,index=False)
        pu,do,audit=aggregate_month(path,[2,3])
        assert pu.pickups.sum()==3 and audit['invalid_duration_rows']==1
        assert do.dropoffs.sum()==2
        assert do.loc[do.time==pd.Timestamp('2023-01-01 01:00'),'dropoffs'].sum()==1
        assert do.loc[do.time==pd.Timestamp('2023-02-01 00:00'),'dropoffs'].sum()==1
    net=transport_network(np.array([[0.,1.],[1.,0.]]))
    plan=solve_dispatch(np.array([0,5]),np.array([5,0]),net,20.)
    assert plan['move_cost']==10 and np.array_equal(plan['available'],[0,5])
    plan=solve_dispatch(np.array([0,5]),np.array([5,0]),net,1.)
    assert plan['move_cost']==0
    plan=solve_dispatch(np.array([0,0]),np.array([5,0]),net,20.)
    assert np.array_equal(plan['available'],[5,0])
    return ['Gram-design Lasso matches direct Lasso on a collinear fixture','monthly timestamp filtering','completion-time dropoffs','invalid-duration pickup retention',
            'month-boundary dropoffs','LP transfer','LP penalty tradeoff','idle vehicle retention']

def full_checks():
    checks=unit_checks()
    manifest=pd.read_json(ROOT/'data/download_manifest.json')
    assert len(manifest)==72 and not manifest.filename.duplicated().any()
    assert manifest.groupby('fleet').size().eq(24).all()
    audit=pd.read_csv(ROOT/'results/data_audit.csv')
    assert len(audit)==72
    assert audit.groupby('fleet').raw_rows.sum().equals(manifest.groupby('fleet').rows.sum())
    checks.append('72 complete monthly sources')
    for fleet in FLEETS:
        f=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet',
            columns=['time','zone','pickups','lag_1','lag_24','lag_168','dropoffs_lag1','eligible'])
        h=pd.read_parquet(ROOT/f'data/processed/hourly_{fleet}.parquet',columns=['time','zone','dropoffs'])
        n=f.zone.nunique()
        assert n==262 and len(f)==17544*262
        assert int(f.pickups.sum())==int(audit[audit.fleet==fleet].valid_pickups.sum())
        for lag in [1,24,168]:
            assert np.array_equal(f[f'lag_{lag}'].to_numpy()[lag*n:],f.pickups.to_numpy()[:-lag*n])
        assert np.array_equal(f.dropoffs_lag1.to_numpy()[n:],h.dropoffs.to_numpy()[:-n])
        p=pd.read_parquet(ROOT/f'results/predictions_{fleet}.parquet')
        assert p.time.min()==pd.Timestamp('2024-01-01') and p.time.max()==pd.Timestamp('2024-12-31 23:00')
        assert p.time.nunique()==8784-48 and len(p)==(8784-48)*262
        assert not p[['time','zone']].duplicated().any()
        for model in ['SeasonalNaive','HistoricalMean','LinearRegression','Lasso','RandomForest','XGBoost','XGBoostOwn']:
            assert np.isfinite(p[model]).all() and (p[model]>=0).all()
        checks.append(f'{fleet}: exact past lags, 262-zone coverage, full eligible 2024 test, finite predictions')
        del f,h,p
    cv=pd.read_csv(ROOT/'results/cross_validation.csv');assert len(cv)==75
    assert (pd.to_datetime(cv.train_end)<pd.to_datetime(cv.validation_start)).all()
    assert len(pd.read_csv(ROOT/'results/learning_curves.csv'))==45
    checks.extend(['75 chronological CV fits','45 learning-curve fits'])
    detail=pd.read_csv(ROOT/'results/dispatch_detail.csv');assert len(detail)==3*4*48*9
    assert (detail.realized_cost>=detail.oracle_cost-1e-5).all()
    assert detail.groupby(['fleet','scenario','time']).supply.nunique().eq(1).all()
    checks.extend(['5184 matched dispatch outcomes','Oracle lower bound','identical supply across policies'])
    notebook=nbformat.read(ROOT/'NYC_Taxi_Project.ipynb',as_version=4);nbformat.validate(notebook)
    headings=[c.source for c in notebook.cells if c.cell_type=='markdown' and c.source.startswith('## ')]
    assert len(headings)==5
    assert all(isinstance(c.execution_count,int) for c in notebook.cells if c.cell_type=='code')
    assert all(not any(o.output_type=='error' for o in c.get('outputs',[])) for c in notebook.cells)
    checks.append('valid five-part notebook without error outputs')
    from docx import Document
    document=Document(ROOT/'NYC_Taxi_Report.docx')
    assert len([p for p in document.paragraphs if p.style.name=='Heading 1'])==5
    assert not any('[[SOURCE_' in p.text for p in document.paragraphs)
    checks.append('five report sections with resolved citation markers')
    (ROOT/'results/verification.json').write_text(json.dumps({'passed':checks},indent=2))
    print('\n'.join('PASS '+x for x in checks))

if __name__=='__main__':
    import sys
    if '--unit' in sys.argv:print(unit_checks())
    else:full_checks()
