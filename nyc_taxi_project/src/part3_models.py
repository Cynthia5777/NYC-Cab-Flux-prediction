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
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.base import BaseEstimator, RegressorMixin
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from part1_data import ROOT, REPO, FLEETS
import sys
sys.path.insert(0,str(REPO))
from nyc_flux import cv as team_cv
from nyc_flux.features import make_preprocessor

SEED=4525
TRAIN_CAP=None
TUNE_CAP=120_000
CAT=['hour_of_week','zone','borough','hour','dow','month','weather_type','green_pickup_eligibility','green_dispatch_eligibility']
BASE_XGB=dict(n_estimators=1000,learning_rate=.07,max_depth=6,min_child_weight=5,
              subsample=1.,colsample_bytree=1.,reg_alpha=0.,reg_lambda=1.)
VARIANTS={'base':{},'trees_250':{'n_estimators':250},'trees_2000':{'n_estimators':2000},'lr_003':{'learning_rate':.03},
          'lr_014':{'learning_rate':.14},'depth_4':{'max_depth':4},
          'depth_8':{'max_depth':8},'child_20':{'min_child_weight':20},
          'rows_07':{'subsample':.7},'cols_07':{'colsample_bytree':.7},
          'l1_1':{'reg_alpha':1.},'l2_10':{'reg_lambda':10.}}
MODEL_NAMES=['HistoricalMean','LinearRegression','Ridge','Lasso','RandomForest','XGBoost','GBT']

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

class GramRidge(RegressorMixin,BaseEstimator):
    """Centered sufficient statistics; intercept unpenalized. alpha=0 is OLS."""
    def __init__(self,alpha=1.):self.alpha=alpha
    def fit(self,X,y):
        X=X.astype('float64');y=np.asarray(y,dtype='float64');n,q=X.shape
        mean=np.asarray(X.mean(axis=0)).ravel();ym=y.mean()
        gram=X.T@X;gram=gram.toarray() if sparse.issparse(gram) else gram
        gram-=n*np.outer(mean,mean);rhs=np.asarray(X.T@y).ravel()-n*mean*ym
        if self.alpha>0:
            from scipy.linalg import cho_factor,cho_solve
            self.coef_=cho_solve(cho_factor(gram+self.alpha*np.eye(q)),rhs)
        else:self.coef_=np.linalg.pinv(gram,hermitian=True,rcond=1e-10)@rhs
        self.intercept_=ym-mean@self.coef_;self.n_features_in_=q
        return self
    def predict(self,X):return np.asarray(X@self.coef_).ravel()+self.intercept_


def sample_training(frame,cap=TRAIN_CAP):
    """Proportional month/borough/hour strata; same deterministic rows for every model."""
    if cap is None or len(frame)<=cap:return frame
    from sklearn.model_selection import StratifiedShuffleSplit
    labels=frame.time.dt.month.astype(str)+'_'+frame.borough.astype(str)+'_'+frame.hour.astype(str)
    counts=labels.value_counts();rare=labels.map(counts)<2
    if rare.any():
        labels=labels.where(~rare,'rare_strata')
        if rare.sum()==1:labels=labels.where(~rare,counts.index[0])
    idx,_=next(StratifiedShuffleSplit(n_splits=1,train_size=cap,random_state=SEED).split(np.zeros(len(frame)),labels))
    return frame.iloc[np.sort(idx)]


def make_model(name,columns,params=None):
    params={k:v for k,v in (params or {}).items() if not k.startswith('_')}
    if name in ['LinearRegression','Ridge','Lasso']:
        cats=[c for c in CAT if c in columns];numeric=[c for c in columns if c not in cats]
        transform=make_preprocessor(numeric,cats)
        estimator=GramLasso(alpha=params.get('alpha',.001)) if name=='Lasso' else GramRidge(alpha=0. if name=='LinearRegression' else params.get('alpha',1.))
        return Pipeline([('features',transform),('model',estimator)])
    if name=='RandomForest':
        # Same ordinal-ID convention as team tree baselines; explicitly documented.
        return Pipeline([('features',SimpleImputer(strategy='median')),
            ('model',RandomForestRegressor(**(dict(n_estimators=80,max_depth=16,min_samples_leaf=10,max_features=.8)|params),
                     n_jobs=3,random_state=SEED))])
    if name=='XGBoost':
        return XGBRegressor(**(BASE_XGB|params),objective='reg:squarederror',tree_method='hist',
            enable_categorical=True,max_bin=128,n_jobs=3,random_state=SEED)
    if name=='GBT':
        return HistGradientBoostingRegressor(**(dict(max_iter=2000,learning_rate=.07,max_leaf_nodes=31,
            max_depth=6,l2_regularization=1.,early_stopping=False,categorical_features=None)|params),random_state=SEED)
    raise ValueError(name)


def model_input(frame,columns,name):
    x=frame[columns].copy()
    if name=='XGBoost':
        domains={'zone':range(1,264),'borough':range(6),'hour':range(24),'hour_of_week':range(168),
            'dow':range(7),'month':range(1,13),'weather_type':range(5),'green_pickup_eligibility':[-1,0,1],'green_dispatch_eligibility':[-1,0,1]}
        for c in CAT:
            if c in columns:x[c]=pd.Categorical(x[c],categories=domains[c])
    return x


def fit_model(name,train,columns,params=None,cap=TRAIN_CAP):
    start=time.perf_counter();params=params or {}
    if name=='HistoricalMean':
        model=(train.groupby(['zone','dow','hour']).target_log.mean(),train.groupby('zone').target_log.mean(),float(train.target_log.mean()))
        return model,dict(train_seconds=time.perf_counter()-start,train_rows=len(train),peak_rss_mb=psutil.Process().memory_info().rss/1e6,fit_rss_increase_mb=0.)
    subset=sample_training(train,cap);x=model_input(subset,columns,name);model=make_model(name,columns,params)
    with MemoryMonitor() as memory,threadpool_limits(limits=3):model.fit(x,subset.target_log.to_numpy())
    info=dict(train_seconds=time.perf_counter()-start,train_rows=len(subset),peak_rss_mb=memory.peak/1e6,fit_rss_increase_mb=(memory.peak-memory.base)/1e6)
    if name=='Lasso':
        info.update(lasso_iterations=int(model['model'].n_iter_),lasso_dual_gap=float(model['model'].dual_gap_),lasso_converged=bool(model['model'].n_iter_<model['model'].max_iter))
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
    # Canonical team log-scale definitions; only count RMSE is added here.
    m=team_cv.point_metrics(np.log1p(y),np.log1p(p),mase_scale=scale)
    return {'MAE':m['mae_trips'],'RMSE':float(np.sqrt(np.mean((np.asarray(y)-p)**2))),
            'MAE_log':m['mae'],'MASE':m.get('mase',np.nan),'RMSLE':m['rmse']}


def scoped_metrics(frame,pred,scale,busy):
    return {f'{key}_{scope}':value for scope,mask in team_cv.scope_masks(frame.zone,busy).items()
        for key,value in metrics(frame.pickups.to_numpy()[mask],np.asarray(pred)[mask],scale).items()}


def canonical(frame):
    f=frame.copy();f['ts']=f.time;f['zone_id']=f.zone;f['y']=f.target_log
    return f


class StudyEstimator(RegressorMixin,BaseEstimator):
    """Adapter to the team's evaluate() driver; predictions are log1p counts."""
    def __init__(self,name,columns,params=None):self.name=name;self.columns=columns;self.params=params
    def fit(self,X,y):
        f=X.copy();f['target_log']=y
        self.fitted_,self.info_=fit_model(self.name,f,self.columns,self.params)
        return self
    def predict(self,X):return np.log1p(predict_model(self.fitted_,self.name,X,self.columns))


def read_frame(fleet):
    frame=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet')
    return frame[frame.eligible].reset_index(drop=True)


def columns_for(catalog,name,params):
    cols=list(catalog['main'])
    if params.get('_hour_of_week') and name in ['LinearRegression','Ridge','Lasso']:cols.append('hour_of_week')
    return cols


def convergence_params(name,train,cols,params):
    """Chronological early stopping wholly inside the fold's training period."""
    if name not in ['XGBoost','GBT']:return params,{}
    cutoff=train.time.max()-pd.Timedelta(days=21)
    inner=train[train.time<cutoff];stop=train[train.time>=cutoff]
    inner=sample_training(inner,80_000);stop=sample_training(stop,40_000)
    model=make_model(name,cols,params)
    with threadpool_limits(limits=3):
        if name=='XGBoost':
            model.set_params(early_stopping_rounds=40)
            model.fit(model_input(inner,cols,name),inner.target_log,eval_set=[(model_input(stop,cols,name),stop.target_log)],verbose=False)
            n=int(model.best_iteration)+1;limit=params.get('n_estimators',BASE_XGB['n_estimators']);result=params|{'n_estimators':n}
        else:
            model.set_params(early_stopping=True,n_iter_no_change=30,tol=1e-6)
            model.fit(model_input(inner,cols,name),inner.target_log,X_val=model_input(stop,cols,name),y_val=stop.target_log)
            n=int(model.n_iter_);limit=params.get('max_iter',2000);result=params|{'max_iter':n}
    return result,{'stopping_iterations':n,'stopping_limit':limit,'hit_iteration_limit':n>=limit,
        'early_stop_start':str(cutoff),'inner_last_train':str(inner.time.max())}


def tune_models(frame,catalog,fleet):
    out=ROOT/f'results/tuning_{fleet}.csv';rows=pd.read_csv(out).to_dict('records') if out.exists() else []
    done={(r['model'],r['variant'],int(r['fold'])) for r in rows}
    variants=[('LinearRegression',f'how_{how}',{'_hour_of_week':how}) for how in [False,True]]
    variants += [(name,f'alpha_{alpha}_how_{how}',{'alpha':alpha,'_hour_of_week':how}) for name,alphas in [('Ridge',[.1,10.,1000.]),('Lasso',[.0001,.001,.01,.1])] for alpha in alphas for how in [False,True]]
    variants += [('RandomForest',label,p) for label,p in {
        'base':{},'trees_160':{'n_estimators':160},'depth_10':{'max_depth':10},
        'leaf_30':{'min_samples_leaf':30},'features_05':{'max_features':.5}}.items()]
    variants += [('XGBoost',label,BASE_XGB|p) for label,p in VARIANTS.items()]
    variants += [('GBT','converged',{})]
    for k,fold in enumerate(team_cv.make_folds(),1):
        tr,va=team_cv.split_masks(canonical(frame[['time','zone','target_log']]),fold)
        train=frame[tr];valid=frame[va];sample=sample_training(train,TUNE_CAP)
        # Save each common sample's provenance without committing millions of indices.
        import hashlib
        sample_hash=hashlib.sha256(sample[['time','zone']].to_csv(index=False).encode()).hexdigest()
        busy=team_cv.busy_zones(canonical(frame));scale=mase_scale(train)
        for name,label,params in variants:
            if (name,label,k) in done:continue
            cols=columns_for(catalog,name,params)
            fitted_params,stop_info=convergence_params(name,train,cols,params)
            model,info=fit_model(name,sample,cols,fitted_params,cap=None)
            pred=predict_model(model,name,valid,cols)
            rows.append(dict(fleet=fleet,fold=k,model=name,variant=label,parameters=json.dumps(params),
                fitted_parameters=json.dumps(fitted_params),sample_sha256=sample_hash,
                validation_rows=len(valid),**metrics(valid.pickups,pred,scale),**scoped_metrics(valid,pred,scale,busy),**info,**stop_info))
            pd.DataFrame(rows).to_csv(out,index=False)
            print(f'TUNE {fleet} fold{k} {name} {label}: {rows[-1]["RMSLE_excl_empty"]:.5f}',flush=True)
            del model;gc.collect()
    table=pd.DataFrame(rows);chosen={}
    for name in MODEL_NAMES[1:]:
        sub=table[table.model==name]
        # Follow PR 10: hour-of-week is diagnostic only, not a default input.
        if name in ['LinearRegression','Ridge','Lasso']:
            sub=sub[~sub.parameters.map(lambda p:json.loads(p).get('_hour_of_week',False))]
        best=sub.groupby('variant').RMSLE_excl_empty.mean().idxmin();group=sub[sub.variant==best]
        params=json.loads(group.iloc[0].parameters)
        if name in ['XGBoost','GBT']:
            key='n_estimators' if name=='XGBoost' else 'max_iter';params[key]=int(np.median(group.stopping_iterations))
        chosen[name]=params
    (ROOT/f'results/params_{fleet}.json').write_text(json.dumps(chosen,indent=2))
    return chosen


def train_all(fleets=None,aggregate=True,phase='all'):
    catalogs=json.loads((ROOT/'results/feature_catalog.json').read_text())
    model_dir=ROOT/'results/models';model_dir.mkdir(exist_ok=True)
    for fleet in (FLEETS if fleets is None else fleets):
        frame=read_frame(fleet);catalog=catalogs[fleet];path=ROOT/f'results/params_{fleet}.json'
        if phase in ['all','tune'] and not path.exists():tune_models(frame[frame.time<'2024-01-01'],catalog,fleet)
        if phase=='tune':continue
        params=json.loads(path.read_text());data=canonical(frame)
        if phase in ['all','cv']:
            path=ROOT/f'results/cv_{fleet}.csv';rows=pd.read_csv(path).to_dict('records') if path.exists() else []
            done={(r['model'],int(r['fold'])) for r in rows}
            for name in MODEL_NAMES:
                cols=columns_for(catalog,name,params.get(name,{}));est=StudyEstimator(name,cols,params.get(name))
                for k,fold in enumerate(team_cv.make_folds(),1):
                    if (name,k) in done:continue
                    result=team_cv.evaluate(est,data,cols,folds=[fold],name=name,keep_models=True)
                    m=result.fitted[0];p=result.predictions;scale=mase_scale(frame[(frame.time>=fold.train_start)&(frame.time<fold.train_end)])
                    ff=p.rename(columns={'zone_id':'zone'});busy=team_cv.busy_zones(data)
                    rows.append(dict(fleet=fleet,fold=k,model=name,train_end=str(fold.train_end-pd.Timedelta(hours=1)),validation_start=str(fold.val_start),validation_rows=len(p),
                        **metrics(p.pickups,np.expm1(p.yhat),scale),**scoped_metrics(ff,np.expm1(p.yhat),scale,busy),**m.info_,prediction_seconds=result.folds.iloc[0].predict_s))
                    pd.DataFrame(rows).to_csv(path,index=False);del result,m;gc.collect()
        if phase not in ['all','final']:continue
        path=ROOT/f'results/test_{fleet}.csv'
        if path.exists():continue
        fold=team_cv.final_test_fold();tr,va=team_cv.split_masks(data,fold);train=frame[tr];test=frame[va]
        scale=mase_scale(train);busy=team_cv.busy_zones(data)
        predictions=test[['time','zone','borough','hour','pickups','lag_168','dropoffs_lag1']].copy()
        predictions['SeasonalNaive']=test.seasonal_count.to_numpy()
        rows=[dict(fleet=fleet,model='SeasonalNaive',test_rows=len(test),train_rows=0,mase_scale=scale,
            **metrics(test.pickups,test.seasonal_count,scale),**scoped_metrics(test,test.seasonal_count,scale,busy),train_seconds=0.,prediction_seconds=0.)]
        for label in MODEL_NAMES+['XGBoostCross','XGBoostEvents']:
            name='XGBoost' if label.startswith('XGBoost') else label
            cols=catalog['combined'] if label=='XGBoostCross' else catalog['event_augmented'] if label=='XGBoostEvents' else columns_for(catalog,name,params.get(name,{}))
            est=StudyEstimator(name,cols,params.get(name));result=team_cv.evaluate(est,data,cols,folds=[fold],name=label,keep_models=True)
            m=result.fitted[0];pred=np.expm1(result.predictions.yhat).to_numpy();predictions[label]=pred
            rows.append(dict(fleet=fleet,model=label,test_rows=len(test),mase_scale=scale,**metrics(test.pickups,pred,scale),
                **scoped_metrics(test,pred,scale,busy),**m.info_,prediction_seconds=result.folds.iloc[0].predict_s))
            with (model_dir/f'{fleet}_{label}.pkl').open('wb') as stream:pickle.dump(m.fitted_,stream)
            del m,result;gc.collect()
        pd.DataFrame(rows).to_csv(path,index=False);predictions.to_parquet(ROOT/f'results/predictions_{fleet}.parquet',index=False)
        del frame,data,train,test,predictions;gc.collect()
    if aggregate and phase in ['all','final','cv']:
        for stem,out in [('cv','cross_validation'),('test','test_metrics')]:
            paths=[ROOT/f'results/{stem}_{f}.csv' for f in FLEETS]
            if all(p.exists() for p in paths):pd.concat([pd.read_csv(p) for p in paths]).to_csv(ROOT/f'results/{out}.csv',index=False)

if __name__=='__main__':train_all()
