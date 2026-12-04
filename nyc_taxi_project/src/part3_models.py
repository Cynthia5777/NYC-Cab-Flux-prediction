"""Person 3: temporally separated tuning, expanding-window CV and final models."""
from pathlib import Path
import os, json, time, gc, threading, pickle
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.base import BaseEstimator, RegressorMixin
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from part1_data import ROOT, FLEETS

SEED=4525
TRAIN_CAP=250_000
TUNE_CAP=120_000
CAT=['zone','borough','hour','dow','month','weather_type','green_pickup_eligibility','green_dispatch_eligibility']
BASE_XGB=dict(n_estimators=140,learning_rate=.07,max_depth=6,min_child_weight=5,
              subsample=1.,colsample_bytree=1.,reg_alpha=0.,reg_lambda=1.)
VARIANTS={'base':{},'trees_280':{'n_estimators':280},'lr_003':{'learning_rate':.03},
          'lr_014':{'learning_rate':.14},'depth_4':{'max_depth':4},
          'depth_8':{'max_depth':8},'child_20':{'min_child_weight':20},
          'rows_07':{'subsample':.7},'cols_07':{'colsample_bytree':.7},
          'l1_1':{'reg_alpha':1.},'l2_10':{'reg_lambda':10.}}
MODEL_NAMES=['HistoricalMean','LinearRegression','Lasso','RandomForest','XGBoost']

class GramLasso(RegressorMixin,BaseEstimator):
    """Lasso on an equivalent small design preserving centered X'X and X'y.

    For q compressed rows and n original rows, scale the square-root Gram
    design by sqrt(q/n). Its squared-error objective differs only by a constant,
    so the same alpha solves the original 1/(2n)||y-Xb||^2 + alpha||b||_1.
    This avoids repeatedly scanning millions of sparse entries during descent.
    """
    def __init__(self,alpha=.001,max_iter=50000,tol=1e-6):
        self.alpha=alpha;self.max_iter=max_iter;self.tol=tol
    def fit(self,X,y):
        X=X.astype('float64');y=np.asarray(y,dtype='float64');n,q=X.shape
        self.n_features_in_=q
        mean=np.asarray(X.mean(axis=0)).ravel();ym=float(y.mean())
        gram=X.T@X;gram=gram.toarray() if sparse.issparse(gram) else gram
        gram-=n*np.outer(mean,mean)
        cross=np.asarray(X.T@y).ravel()-n*mean*ym
        eigenvalues,eigenvectors=np.linalg.eigh((gram+gram.T)/2)
        keep=eigenvalues>max(1.,eigenvalues.max())*1e-12
        values=eigenvalues[keep];vectors=eigenvectors[:,keep]
        rank=len(values);factor=np.sqrt(rank/n)
        small_x=factor*np.sqrt(values)[:,None]*vectors.T
        small_y=factor*(vectors.T@cross)/np.sqrt(values)
        solver=Lasso(alpha=self.alpha,fit_intercept=False,max_iter=self.max_iter,tol=self.tol,
                     selection='cyclic',random_state=SEED)
        solver.fit(np.asfortranarray(small_x),small_y)
        self.coef_=solver.coef_;self.intercept_=ym-mean@self.coef_
        self.n_iter_=solver.n_iter_;self.dual_gap_=solver.dual_gap_
        return self
    def predict(self,X):return np.asarray(X@self.coef_).ravel()+self.intercept_

class MemoryMonitor:
    """Sample process RSS, including native model allocations, every 20 ms."""
    def __enter__(self):
        self.process=psutil.Process(); self.base=self.process.memory_info().rss
        self.peak=self.base; self.stop=threading.Event()
        def sample():
            while not self.stop.wait(.02): self.peak=max(self.peak,self.process.memory_info().rss)
        self.thread=threading.Thread(target=sample,daemon=True); self.thread.start(); return self
    def __exit__(self,*args):
        self.peak=max(self.peak,self.process.memory_info().rss); self.stop.set(); self.thread.join()

def sample_training(frame,cap=TRAIN_CAP):
    # Sampling occurs ONLY inside a chronological training interval, never across folds.
    return frame if len(frame)<=cap else frame.sample(n=cap,random_state=SEED).sort_index()

def make_model(name,columns,params=None):
    params=params or {}
    if name in ['LinearRegression','Lasso']:
        numeric=[c for c in columns if c not in CAT]
        cats=[c for c in CAT if c in columns]
        transform=ColumnTransformer([
            ('category',OneHotEncoder(handle_unknown='ignore',drop='first',dtype=np.float32),cats),
            ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),
                                  ('scale',StandardScaler())]),numeric)],sparse_threshold=1.)
        estimator=LinearRegression(tol=1e-5) if name=='LinearRegression' else GramLasso(alpha=params.get('alpha',.001))
        return Pipeline([('features',transform),('model',estimator)])
    if name=='RandomForest':
        cats=[c for c in CAT if c in columns]
        numeric=[c for c in columns if c not in cats]
        transform=ColumnTransformer([
            ('category',OneHotEncoder(handle_unknown='ignore',dtype=np.float32),cats),
            ('numeric',SimpleImputer(strategy='median',add_indicator=True),numeric)],sparse_threshold=1.)
        return Pipeline([('features',transform),('model',RandomForestRegressor(
            n_estimators=70,max_depth=16,min_samples_leaf=10,max_features=.8,
            max_samples=.7,n_jobs=3,random_state=SEED))])
    if name=='XGBoost':
        return XGBRegressor(**(BASE_XGB|params),objective='reg:squarederror',tree_method='hist',
                            enable_categorical=True,max_bin=128,n_jobs=3,random_state=SEED)
    raise ValueError(name)

def model_input(frame,columns,name):
    x=frame[columns].copy()
    if name=='XGBoost':
        # Categories are domain definitions, not estimates from test outcomes.
        domains={'zone':range(1,266),'borough':range(6),'hour':range(24),
                 'dow':range(7),'month':range(1,13),'weather_type':range(5),'green_pickup_eligibility':[-1,0,1],'green_dispatch_eligibility':[-1,0,1]}
        for c in CAT:
            if c in columns: x[c]=pd.Categorical(x[c],categories=domains[c])
    return x

def fit_model(name,train,columns,params=None,cap=TRAIN_CAP):
    if name=='HistoricalMean':
        # Match nyc_flux.baselines: mean of log1p targets, then invert for count scoring.
        model=(train.groupby(['zone','dow','hour']).target_log.mean(),
               train.groupby('zone').target_log.mean(),float(train.target_log.mean()))
        return model,{'train_seconds':0.,'train_rows':len(train),'peak_rss_mb':psutil.Process().memory_info().rss/1e6,'fit_rss_increase_mb':0.}
    subset=sample_training(train,cap); x=model_input(subset,columns,name)
    model=make_model(name,columns,params); start=time.perf_counter()
    with MemoryMonitor() as memory, threadpool_limits(limits=3): model.fit(x,subset.target_log.to_numpy())
    info=dict(train_seconds=time.perf_counter()-start,train_rows=len(subset),
              peak_rss_mb=memory.peak/1e6,fit_rss_increase_mb=(memory.peak-memory.base)/1e6)
    if name=='Lasso':
        info['lasso_iterations']=int(model['model'].n_iter_)
        info['lasso_dual_gap']=float(model['model'].dual_gap_)
        info['lasso_converged']=bool(model['model'].n_iter_<model['model'].max_iter)
    return model,info

def predict_model(model,name,frame,columns):
    if name=='HistoricalMean':
        mean,zone_mean,fallback=model
        idx=pd.MultiIndex.from_frame(frame[['zone','dow','hour']])
        p=mean.reindex(idx).to_numpy(); fallback_zone=frame.zone.map(zone_mean).fillna(fallback).to_numpy()
        return np.expm1(np.where(np.isnan(p),fallback_zone,p)).astype('float32')
    result=[]
    for start in range(0,len(frame),100_000):
        x=model_input(frame.iloc[start:start+100_000],columns,name)
        with threadpool_limits(limits=3): logp=model.predict(x)
        result.append(np.maximum(0,np.expm1(np.clip(logp,-20,20))).astype('float32'))
    return np.concatenate(result)

def mase_scale(train):
    return float(np.mean(np.abs(np.log1p(train.pickups.to_numpy())-train.lag_168.to_numpy())))

def metrics(y,p,scale):
    mae=float(mean_absolute_error(y,p))
    return {'MAE':mae,'RMSE':float(np.sqrt(mean_squared_error(y,p))),
            'MAE_log':float(mean_absolute_error(np.log1p(y),np.log1p(p))),
            'MASE':float(mean_absolute_error(np.log1p(y),np.log1p(p)))/scale if scale>0 else np.nan,
            'RMSLE':float(np.sqrt(mean_squared_error(np.log1p(y),np.log1p(p))))}

def scoped_metrics(frame,pred,scale,busy):
    masks={'all':np.ones(len(frame),dtype=bool),
           'excl_empty':~frame.zone.isin([2,103,104,105,110,199]).to_numpy(),
           'busy':frame.zone.isin(busy).to_numpy()}
    return {f'{key}_{scope}':value for scope,mask in masks.items()
            for key,value in metrics(frame.pickups.to_numpy()[mask],np.asarray(pred)[mask],scale).items()}

def tune_models(frame,columns,fleet):
    train=frame[frame.time<pd.Timestamp('2023-06-01')-pd.Timedelta(hours=168)]; valid=frame[(frame.time>='2023-06-01')&(frame.time<'2023-07-01')]
    scale=mase_scale(train); records=[]
    for label,override in VARIANTS.items():
        model,info=fit_model('XGBoost',train,columns,override,TUNE_CAP)
        p=predict_model(model,'XGBoost',valid,columns)
        records.append(dict(fleet=fleet,model='XGBoost',variant=label,parameters=json.dumps(BASE_XGB|override),
                            **metrics(valid.pickups,p,scale),**info))
        print(f'Tune {fleet} XGB {label}: MAE {records[-1]["MAE"]:.4f}',flush=True)
        del model; gc.collect()
    for alpha in (.0001,.001,.01,.1):
        model,info=fit_model('Lasso',train,columns,{'alpha':alpha},TUNE_CAP)
        p=predict_model(model,'Lasso',valid,columns)
        records.append(dict(fleet=fleet,model='Lasso',variant=str(alpha),parameters=json.dumps({'alpha':alpha}),
                            **metrics(valid.pickups,p,scale),**info))
        print(f'Tune {fleet} Lasso {alpha}: MAE {records[-1]["MAE"]:.4f}',flush=True)
        del model; gc.collect()
    table=pd.DataFrame(records)
    table.to_csv(ROOT/f'results/tuning_{fleet}.csv',index=False)
    chosen={name:json.loads(table[table.model==name].sort_values('RMSLE').iloc[0].parameters) for name in ['XGBoost','Lasso']}
    return chosen

def train_all(fleets=None, aggregate=True):
    catalogs=json.loads((ROOT/'data/processed/feature_catalog.json').read_text())
    all_cv=[]; all_final=[]; selected={}
    model_dir=ROOT/'results/models'; model_dir.mkdir(exist_ok=True)
    for fleet in (FLEETS if fleets is None else fleets):
        final_path=ROOT/f'results/test_{fleet}.csv'
        cv_path=ROOT/f'results/cv_{fleet}.csv'
        prediction_path=ROOT/f'results/predictions_{fleet}.parquet'
        if final_path.exists() and cv_path.exists() and prediction_path.exists():
            saved_cv=pd.read_csv(cv_path);saved_final=pd.read_csv(final_path)
            if len(saved_cv)==25 and len(saved_final)==7:
                all_cv.extend(saved_cv.to_dict('records'));all_final.extend(saved_final.to_dict('records'))
                print('Reused completed models and predictions:',fleet,flush=True)
                continue
        frame=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet')
        frame=frame[frame.eligible].reset_index(drop=True)
        reference=frame[frame.time<'2023-07-01'].groupby('zone').pickups.mean()
        busy=reference.index[reference>=1].to_numpy()
        columns=catalogs[fleet]['combined']
        choice_file=ROOT/f'results/params_{fleet}.json'
        if choice_file.exists(): chosen=json.loads(choice_file.read_text())
        else:
            chosen=tune_models(frame[frame.time<'2024-01-01'],columns,fleet)
            choice_file.write_text(json.dumps(chosen,indent=2))
        selected[fleet]=chosen
        cvfile=ROOT/f'results/cv_{fleet}.csv'
        records=pd.read_csv(cvfile).to_dict('records') if cvfile.exists() else []
        done={(int(r['fold']),r['model']) for r in records}
        for month in range(7,12):
            date=pd.Timestamp(2023,month,1); end=date+pd.offsets.MonthBegin(1)
            train=frame[frame.time<date-pd.Timedelta(hours=168)]; valid=frame[(frame.time>=date)&(frame.time<end)]
            scale=mase_scale(train)
            for name in MODEL_NAMES:
                if (month-6,name) in done: continue
                start=time.perf_counter(); model,info=fit_model(name,train,columns,chosen.get(name))
                if name=='HistoricalMean': info['train_seconds']=time.perf_counter()-start
                tic=time.perf_counter(); p=predict_model(model,name,valid,columns)
                records.append(dict(fleet=fleet,fold=month-6,model=name,train_end=str(date-pd.Timedelta(hours=169)),
                    validation_start=str(date),validation_rows=len(valid),prediction_seconds=time.perf_counter()-tic,
                    **metrics(valid.pickups,p,scale),**scoped_metrics(valid,p,scale,busy),**info))
                pd.DataFrame(records).to_csv(cvfile,index=False)
                print(f'CV {fleet} fold {month-6} {name}: MAE {records[-1]["MAE"]:.4f}',flush=True)
                del model; gc.collect()
        all_cv.extend(records)
        train=frame[frame.time<pd.Timestamp('2024-01-01')-pd.Timedelta(hours=168)]; test=frame[frame.time>='2024-01-01']
        scale=mase_scale(train)
        predictions=test[['time','zone','borough','hour','pickups','lag_168','dropoffs_lag1']].copy()
        predictions['SeasonalNaive']=test.seasonal_count.to_numpy()
        final_records=[dict(fleet=fleet,model='SeasonalNaive',**metrics(test.pickups,test.seasonal_count,scale),
                            **scoped_metrics(test,test.seasonal_count,scale,busy),
                            train_seconds=0.,prediction_seconds=0.,train_rows=0,test_rows=len(test),mase_scale=scale)]
        for name in MODEL_NAMES:
            start=time.perf_counter(); model,info=fit_model(name,train,columns,chosen.get(name))
            if name=='HistoricalMean': info['train_seconds']=time.perf_counter()-start
            tic=time.perf_counter(); p=predict_model(model,name,test,columns); predict_secs=time.perf_counter()-tic
            predictions[name]=p
            path=model_dir/f'{fleet}_{name}.pkl'
            with path.open('wb') as f: pickle.dump(model,f)
            final_records.append(dict(fleet=fleet,model=name,test_rows=len(test),mase_scale=scale,
                prediction_seconds=predict_secs,model_mb=path.stat().st_size/1e6,**metrics(test.pickups,p,scale),**scoped_metrics(test,p,scale,busy),**info))
            print(f'TEST {fleet} {name}: MAE {final_records[-1]["MAE"]:.4f}',flush=True)
            del model; gc.collect()
        # Matched cross-fleet comparison uses the same XGB parameters and training rows.
        own=catalogs[fleet]['own']; model,info=fit_model('XGBoost',train,own,chosen['XGBoost'])
        tic=time.perf_counter(); p=predict_model(model,'XGBoost',test,own)
        predictions['XGBoostOwn']=p
        final_records.append(dict(fleet=fleet,model='XGBoostOwn',test_rows=len(test),mase_scale=scale,
            prediction_seconds=time.perf_counter()-tic,**metrics(test.pickups,p,scale),**scoped_metrics(test,p,scale,busy),**info))
        with (model_dir/f'{fleet}_XGBoostOwn.pkl').open('wb') as f: pickle.dump(model,f)
        predictions.to_parquet(ROOT/f'results/predictions_{fleet}.parquet',index=False)
        pd.DataFrame(final_records).to_csv(ROOT/f'results/test_{fleet}.csv',index=False)
        all_final.extend(final_records)
        del frame,train,test,predictions,model; gc.collect()
    if aggregate:
        pd.DataFrame(all_cv).to_csv(ROOT/'results/cross_validation.csv',index=False)
        pd.DataFrame(all_final).to_csv(ROOT/'results/test_metrics.csv',index=False)
    return pd.DataFrame(all_final)

if __name__=='__main__': train_all()
