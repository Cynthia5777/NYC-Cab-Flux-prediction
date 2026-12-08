"""2023-only solver comparisons and feature-group ablations; no test-year decisions."""
import argparse,json,gc,time,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge,Lasso
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from part3_models import *
from nyc_flux.features import FEATURE_GROUPS


def solver_study(fleet):
    output=ROOT/f'results/solver_{fleet}.csv'
    if output.exists():return
    frame=read_frame(fleet);frame=frame[frame.time<'2023-12-01']
    fold=team_cv.make_folds()[-1];tr,va=team_cv.split_masks(canonical(frame),fold)
    train=sample_training(frame[tr],120_000);valid=frame[va]
    cat=json.loads((ROOT/'results/feature_catalog.json').read_text())[fleet]
    params=json.loads((ROOT/f'results/params_{fleet}.json').read_text())
    cols=columns_for(cat,'Lasso',params['Lasso']);pre=make_model('Lasso',cols,params['Lasso'])['features']
    x=pre.fit_transform(train[cols]);xv=pre.transform(valid[cols]);y=train.target_log.to_numpy();yv=valid.target_log.to_numpy()
    names=pre.get_feature_names_out();records=[];coeff=[]
    scale=mase_scale(frame[tr]);warm=Lasso(warm_start=True,max_iter=10000,tol=1e-5)
    import warnings
    for alpha in [.1,.01,.001,.0001]:
        for solver in ['direct_coordinate_descent','gram_coordinate_descent']:
            model=warm.set_params(alpha=alpha) if solver.startswith('direct') else GramLasso(alpha=alpha,tol=1e-5)
            tic=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=3):
                warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
            elapsed=time.perf_counter()-tic;pred=np.maximum(0,np.expm1(np.clip(model.predict(xv),-20,20)))
            records.append(dict(fleet=fleet,model='Lasso',solver=solver,alpha=alpha,fit_seconds=elapsed,rows=len(train),
                converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught),**metrics(valid.pickups,pred,scale)))
            if solver.startswith('gram'):
                coeff.extend(dict(fleet=fleet,alpha=alpha,feature=n,coefficient=float(c)) for n,c in zip(names,model.coef_))
    a=params['Ridge']['alpha']
    for label,model in [('gram_cholesky',GramRidge(alpha=a)),('lsqr',Ridge(alpha=a,solver='lsqr',tol=1e-6,max_iter=3000)),('sklearn_default',Ridge(alpha=a,tol=1e-6,max_iter=3000))]:
        tic=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=3):
            warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
        elapsed=time.perf_counter()-tic;pred=np.maximum(0,np.expm1(np.clip(model.predict(xv),-20,20)))
        records.append(dict(fleet=fleet,model='Ridge',solver=label,alpha=a,fit_seconds=elapsed,rows=len(train),
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught),**metrics(valid.pickups,pred,scale)))
    pd.DataFrame(records).to_csv(output,index=False);pd.DataFrame(coeff).to_csv(ROOT/f'results/lasso_path_{fleet}.csv',index=False)
    q=pd.DataFrame(coeff);top=q[q.alpha==q.alpha.min()].set_index('feature').coefficient.abs().nlargest(8).index
    plt.rcParams.update({'font.size':9})
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.5))
    for f in top:
        v=q[q.feature==f].sort_values('alpha');axes[0].plot(v.alpha,v.coefficient,label=f.replace('num__',''))
    axes[0].set(xscale='log',xlabel='alpha',ylabel='Lasso coefficient',title=fleet.upper());axes[0].legend(fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.3))
    tuning=pd.read_csv(ROOT/f'results/tuning_{fleet}.csv')
    for name in ['Lasso','Ridge']:
        t=tuning[tuning.model==name].copy();t['alpha']=t.parameters.map(lambda x:json.loads(x)['alpha']);t['how']=t.parameters.map(lambda x:json.loads(x)['_hour_of_week'])
        for how in [False,True]:
            v=t[t.how==how].groupby('alpha').RMSLE_excl_empty.mean();axes[1].plot(v.index,v,'o-',label=f'{name}, HOW={how}')
    axes[1].set(xscale='log',xlabel='Regularization alpha',ylabel='Five-fold log RMSE, excl. six');axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(ROOT/f'figures/regularization_{fleet}.png',dpi=200);plt.close(fig)
    print('Solver study',fleet,'complete',flush=True)


def ablations(fleet):
    out=ROOT/f'results/ablation_{fleet}.csv';rows=pd.read_csv(out).to_dict('records') if out.exists() else []
    done={(r['variant'],int(r['fold'])) for r in rows}
    frame=read_frame(fleet);frame=frame[frame.time<'2023-12-01'];data=canonical(frame)
    catalog=json.loads((ROOT/'results/feature_catalog.json').read_text())[fleet];cols=catalog['main'];params=json.loads((ROOT/f'results/params_{fleet}.json').read_text())['XGBoost']
    variants={'main':cols,'add_cross':catalog['combined'],'add_events':catalog['event_augmented']}
    for group in ['holidays','lags','rolling','neighbors','weather','dropoffs','congestion']:
        remove=set(FEATURE_GROUPS[group]);remove|={'own_zone_rel_speed'} if group=='congestion' else set()
        variants['without_'+group]=[c for c in cols if c not in remove]
    variants['without_neighbor_anomaly']=[c for c in cols if c!='nbr_anom_3h']
    busy=team_cv.busy_zones(data)
    for k,fold in enumerate(team_cv.make_folds(),1):
        tr,va=team_cv.split_masks(data,fold);train=frame[tr];valid=frame[va];sample=sample_training(train,120_000);scale=mase_scale(train)
        for label,features in variants.items():
            if (label,k) in done:continue
            model,info=fit_model('XGBoost',sample,features,params)
            pred=predict_model(model,'XGBoost',valid,features)
            rows.append(dict(fleet=fleet,fold=k,variant=label,**metrics(valid.pickups,pred,scale),**scoped_metrics(valid,pred,scale,busy),**info))
            pd.DataFrame(rows).to_csv(out,index=False);del model;gc.collect()
            print('Ablation',fleet,k,label,flush=True)
    # Ablations are explanatory CV comparisons, not another test-driven selection.

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fleet',required=True,choices=FLEETS);p.add_argument('--stage',choices=['solver','ablation'],required=True)
    a=p.parse_args();solver_study(a.fleet) if a.stage=='solver' else ablations(a.fleet)
