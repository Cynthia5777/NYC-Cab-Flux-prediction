"""Person 4: held-out evaluation, cross-fleet comparison and learning curves."""
from pathlib import Path
import json, gc, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from part1_data import ROOT,FLEETS
from part3_models import (MODEL_NAMES,fit_model,predict_model,metrics,mase_scale,sample_training)

COLORS=['#335c81','#d57a28','#3a8b75','#9c5087','#c34848','#6b7280','#786bc4']
plt.rcParams.update({'figure.dpi':120,'savefig.dpi':180,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def evaluate_all():
    summaries=[]; busy_records=[]; paired=[]; correlations=[]
    lookup=pd.read_csv(ROOT/'data/processed/zones.csv').set_index('LocationID').Borough
    rng=np.random.default_rng(4525)
    for fleet in FLEETS:
        p=pd.read_parquet(ROOT/f'results/predictions_{fleet}.parquet')
        train=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet',
            columns=['time','zone','pickups','lag_168','eligible'])
        train=train[(train.time<pd.Timestamp('2024-01-01')-pd.Timedelta(hours=168))&train.eligible]
        scale=mase_scale(train)
        threshold=train.groupby('time').pickups.sum().quantile(.95)
        actual_city=p.groupby('time').pickups.sum()
        busy_times=actual_city[actual_city>threshold].index
        p['Borough']=p.zone.map(lookup)
        if fleet=='green':
            eligibility=pd.read_csv(ROOT/'results/green_eligibility.csv').set_index('zone_id')
            p['pickup_eligibility']=p.zone.map(eligibility.green_pickup_eligibility).map({-1:'Unresolved',0:'Street-hail excluded airport',1:'Conservative eligible subset'})
        p['nonzero_diagnostic']=np.where(p.pickups>0,'Positive observed demand','Zero observed demand')
        p['demand_level']=pd.cut(p.pickups,[-1,0,9,49,np.inf],labels=['Zero','1-9','10-49','50+'])
        models=['SeasonalNaive']+MODEL_NAMES+['XGBoostOwn']
        for name in models:
            for dimension in ['Borough','hour','demand_level']+(['pickup_eligibility','nonzero_diagnostic'] if fleet=='green' else []):
                for group,sub in p.groupby(dimension,observed=True):
                    summaries.append(dict(fleet=fleet,model=name,dimension=dimension,group=str(group),rows=len(sub),
                                          **metrics(sub.pickups,sub[name],scale)))
            sub=p[p.time.isin(busy_times)]
            busy_records.append(dict(fleet=fleet,model=name,threshold_city_pickups=threshold,busy_hours=len(busy_times),
                                     rows=len(sub),**metrics(sub.pickups,sub[name],scale)))
        # Paired daily blocks preserve within-day dependence; fixed predictions, no retraining.
        delta=(np.abs(p.XGBoost-p.pickups)-np.abs(p.XGBoostOwn-p.pickups)).groupby(p.time.dt.normalize()).mean()
        boot=np.array([rng.choice(delta.to_numpy(),len(delta),replace=True).mean() for _ in range(1000)])
        paired.append(dict(fleet=fleet,combined_minus_own_MAE=delta.mean(),ci_low=np.quantile(boot,.025),
                           ci_high=np.quantile(boot,.975),days=len(delta)))
        fig,ax=plt.subplots(figsize=(9,3.4))
        daily=p.groupby(p.time.dt.normalize())[['pickups','XGBoost','HistoricalMean']].sum()
        daily.plot(ax=ax,color=['#1f2937','#c34848','#335c81'],linewidth=1)
        ax.set(title=f'{fleet.upper()}: daily totals, held-out 2024',ylabel='Pickups per day',xlabel='')
        fig.tight_layout(); fig.savefig(ROOT/f'figures/daily_{fleet}.png'); plt.close(fig)
        del p,train; gc.collect()
    pd.DataFrame(summaries).to_csv(ROOT/'results/group_errors.csv',index=False)
    pd.DataFrame(busy_records).to_csv(ROOT/'results/busy_periods.csv',index=False)
    pd.DataFrame(paired).to_csv(ROOT/'results/cross_fleet_bootstrap.csv',index=False)
    # Align before estimating zone/hour-of-week means: no outage rows in any series.
    series={}
    for fleet in FLEETS:
        df=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet',columns=['time','zone','pickups','eligible'])
        df=df[(df.time<'2024-01-01')&df.eligible]
        series[fleet]=df.set_index(['time','zone']).pickups
    common=pd.concat(series,axis=1).dropna()
    times=common.index.get_level_values('time')
    how=times.dayofweek*24+times.hour
    residual=common-common.groupby([common.index.get_level_values('zone'),how]).transform('mean')
    residual.corr().to_csv(ROOT/'results/cross_fleet_residual_correlation.csv')
    table=pd.read_csv(ROOT/'results/test_metrics.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4.1))
    for ax,fleet in zip(axes,FLEETS):
        sub=table[table.fleet==fleet].set_index('model').reindex(['SeasonalNaive']+MODEL_NAMES+['XGBoostOwn'])
        ax.barh(sub.index,sub.MAE,color=COLORS); ax.invert_yaxis(); ax.set(title=fleet.upper(),xlabel='MAE (pickups / zone-hour)')
    fig.tight_layout(); fig.savefig(ROOT/'figures/model_comparison.png'); plt.close(fig)
    errors=pd.DataFrame(summaries)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,fleet in zip(axes,FLEETS):
        s=errors[(errors.fleet==fleet)&(errors.dimension=='hour')].copy(); s['group']=s['group'].astype(int)
        for name in ['SeasonalNaive','HistoricalMean','XGBoost']:
            q=s[s.model==name].sort_values('group'); ax.plot(q['group'],q.MAE,label=name)
        ax.set(title=fleet.upper(),xlabel='Local hour',ylabel='MAE'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT/'figures/hour_errors.png'); plt.close(fig)
    return table

def special_event_ablation():
    """Exploratory add-on only: frozen main parameters, identical training rows."""
    catalog=json.loads((ROOT/'results/feature_catalog.json').read_text())
    records=[]
    for fleet in FLEETS:
        frame=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet')
        frame=frame[frame.eligible]
        train=frame[frame.time<pd.Timestamp('2024-01-01')-pd.Timedelta(hours=168)]
        test=frame[frame.time>='2024-01-01']
        cols=catalog[fleet]['event_augmented']
        params=json.loads((ROOT/f'results/params_{fleet}.json').read_text())['XGBoost']
        model,info=fit_model('XGBoost',train,cols,params)
        pred=predict_model(model,'XGBoost',test,cols)
        measured=metrics(test.pickups,pred,mase_scale(train))
        base=pd.read_csv(ROOT/f'results/test_{fleet}.csv').set_index('model').loc['XGBoost']
        records.append(dict(fleet=fleet,base_RMSLE=base.RMSLE,events_RMSLE=measured['RMSLE'],
            base_MAE=base.MAE,events_MAE=measured['MAE'],**info))
        del frame,train,test,model;gc.collect()
    pd.DataFrame(records).to_csv(ROOT/'results/special_event_ablation.csv',index=False)
    return pd.DataFrame(records)

def learning_curves(fleets=None, aggregate=True):
    catalogs=json.loads((ROOT/'data/processed/feature_catalog.json').read_text())
    output=ROOT/'results'/('learning_curves.csv' if aggregate else f'learning_{fleets[0]}.csv')
    records=pd.read_csv(output).to_dict('records') if output.exists() else []
    done={(r['fleet'],r['model'],int(r['requested_rows'])) for r in records}
    for fleet in (FLEETS if fleets is None else fleets):
        df=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet')
        df=df[df.eligible & (df.time<'2023-12-01')]
        train=df[df.time<pd.Timestamp('2023-11-01')-pd.Timedelta(hours=168)]; valid=df[df.time>='2023-11-01']
        cols=catalogs[fleet]['combined']; params=json.loads((ROOT/f'results/params_{fleet}.json').read_text())
        scale=mase_scale(train)
        for n in [25_000,75_000,250_000]:
            subset=sample_training(train,n)
            for name in MODEL_NAMES:
                if (fleet,name,n) in done: continue
                tic=time.perf_counter(); model,info=fit_model(name,subset,cols,params.get(name),cap=n)
                if name=='HistoricalMean': info['train_seconds']=time.perf_counter()-tic
                tic=time.perf_counter(); pred=predict_model(model,name,valid,cols)
                records.append(dict(fleet=fleet,model=name,requested_rows=n,validation_rows=len(valid),
                   prediction_seconds=time.perf_counter()-tic,**metrics(valid.pickups,pred,scale),**info))
                pd.DataFrame(records).to_csv(output,index=False)
                print(f'Learning curve {fleet} {name} n={n}: {records[-1]["MAE"]:.4f}',flush=True)
                del model; gc.collect()
        del df,train,valid; gc.collect()
    result=pd.DataFrame(records)
    if aggregate: plot_learning_curves(result)
    return result

def plot_learning_curves(result):
    fig,axes=plt.subplots(2,3,figsize=(12,6.2))
    for j,fleet in enumerate(FLEETS):
        for name,color in zip(MODEL_NAMES,COLORS):
            s=result[(result.fleet==fleet)&(result.model==name)].sort_values('requested_rows')
            axes[0,j].plot(s.requested_rows,s.MAE,'o-',label=name,color=color)
            axes[1,j].plot(s.requested_rows,s.train_seconds,'o-',label=name,color=color)
        axes[0,j].set(title=fleet.upper(),ylabel='November validation MAE',xscale='log')
        axes[1,j].set(xlabel='Training rows',ylabel='Training seconds',xscale='log',yscale='log')
    axes[0,0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT/'figures/learning_curves.png'); plt.close(fig)
    return result

if __name__=='__main__':
    evaluate_all(); learning_curves()
