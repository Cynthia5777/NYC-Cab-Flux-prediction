"""Person 5: sparse transportation LP and realized out-of-sample dispatch costs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from part1_data import ROOT,FLEETS
from part3_models import MODEL_NAMES

def transport_network(distance,max_km=30.,nearest=12,eligible=None,cost_per_km=2.,ewr_surcharge=10.,zones=None):
    n=len(distance); origins=[]; destinations=[]; costs=[]
    eligible=np.ones(n,dtype=bool) if eligible is None else np.asarray(eligible,dtype=bool)
    candidates=set()
    for i in range(n):
        for z in np.argsort(distance[i])[:nearest]:
            candidates.add((i,int(z)));candidates.add((int(z),i))
    for i,z in sorted(candidates):
            if distance[i,z]<=max_km and eligible[z]:
                extra=ewr_surcharge if zones is not None and i!=z and (zones[i]==1 or zones[z]==1) else 0.
                origins.append(i);destinations.append(z);costs.append(cost_per_km*distance[i,z]+extra)
    origins=np.array(origins,dtype=int);destinations=np.array(destinations,dtype=int);costs=np.array(costs)
    m=len(costs)
    # Supply: sum_z x_iz <= s_i. Demand: -sum_i x_iz - u_z <= -d_z.
    rows=np.r_[origins,n+destinations,n+np.arange(n)]
    cols=np.r_[np.arange(m),np.arange(m),m+np.arange(n)]
    values=np.r_[np.ones(m),-np.ones(m),-np.ones(n)]
    A=coo_matrix((values,(rows,cols)),shape=(2*n,m+n)).tocsr()
    return origins,destinations,costs,A

def allocate_supply(total,weights):
    expected=total*weights/weights.sum(); s=np.floor(expected).astype(int)
    residual=total-int(s.sum())
    s[np.argsort(-(expected-s))[:residual]]+=1
    return s

def solve_dispatch(demand,supply,network,rho):
    origins,destinations,costs,A=network; n=len(supply); m=len(costs)
    demand=np.ceil(np.maximum(0,demand)).astype(int)
    result=linprog(np.r_[costs,np.full(n,rho)],A_ub=A,b_ub=np.r_[supply,-demand],
                   bounds=(0,None),method='highs',options={'presolve':True})
    if not result.success: raise RuntimeError(result.message)
    x=np.rint(result.x[:m]).astype(int); u=np.rint(result.x[m:]).astype(int)
    assert np.max(np.abs(result.x-np.rint(result.x)))<1e-5, 'Network LP should be integral'
    departures=np.bincount(origins,weights=x,minlength=n)
    arrivals=np.bincount(destinations,weights=x,minlength=n)
    assert np.all(departures<=supply+1e-6) and np.all(arrivals+u>=demand-1e-6)
    # Unassigned vehicles remain at their origin and can serve realized local demand.
    available=arrivals+supply-departures
    return dict(available=available,move_cost=float(costs@x),planned_unmet=float(u.sum()),
                moved=int(x[origins!=destinations].sum()),flow=x,predicted_objective=float(result.fun))

def run_optimization():
    spatial=np.load(ROOT/'data/processed/spatial.npz'); zones=spatial['zones']; n=len(zones)
    # 48 calendar-selected hours, covering four times of day in every month.
    # Selection is fixed without consulting realized 2024 demand.
    hours=[pd.Timestamp(2024,m,15,h) for m in range(1,13) for h in [2,8,14,20]]
    scenarios=[('base',.8,20.,2.,.5),('low_supply',.6,20.,2.,.5),('high_supply',1.,20.,2.,.5),
        ('low_penalty',.8,5.,2.,.5),('low_move_cost',.8,20.,1.,.5),('high_move_cost',.8,20.,4.,.5),
        ('threshold_0',.8,20.,2.,0.),('threshold_1',.8,20.,2.,1.)]
    output=ROOT/'results/dispatch_detail.csv'
    records=pd.read_csv(output).to_dict('records') if output.exists() else []
    done={(r['fleet'],r['scenario'],str(r['time']),r['model']) for r in records}
    example_written=(ROOT/'results/example_dispatch_flows.csv').exists()
    for fleet in FLEETS:
        allowed=~np.isin(zones,[2,103,104,105,110,199])
        if fleet=='green':
            eligibility=pd.read_csv(ROOT/'results/green_eligibility.csv').set_index('zone_id')
            allowed=eligibility.loc[zones,'green_dispatch_subset'].to_numpy(dtype=bool)
        pred=pd.read_parquet(ROOT/f'results/predictions_{fleet}.parquet')
        pred=pred[pred.time.isin(hours)]
        for scenario,ratio,rho,cost_per_km,demand_threshold in scenarios:
            network=transport_network(spatial['distance'],eligible=allowed,cost_per_km=cost_per_km,zones=zones)
            for timestamp in hours:
                sub=pred[pred.time==timestamp].set_index('zone').reindex(zones)
                assert sub.pickups.notna().all()
                hist=sub.HistoricalMean.to_numpy()*allowed
                supply_total=max(1,int(round(ratio*hist.sum())))
                drops=sub.dropoffs_lag1.to_numpy()+1.
                weights=.7*drops/drops.sum()+.3*(hist+1)/(hist+1).sum()
                weights=weights*allowed
                supply=allocate_supply(supply_total,weights)
                actual=sub.pickups.to_numpy()*allowed
                for name in ['NoReposition','SeasonalNaive']+MODEL_NAMES+['XGBoostCross','Oracle']:
                    key=(fleet,scenario,str(timestamp),name)
                    if key in done: continue
                    if name=='NoReposition':
                        plan=dict(available=supply*allowed,move_cost=0.,planned_unmet=np.nan,moved=0,predicted_objective=np.nan)
                    else:
                        d=actual if name=='Oracle' else sub[name].to_numpy()*allowed
                        if name!='Oracle':d=np.where(d<demand_threshold,0.,d)
                        plan=solve_dispatch(d,supply,network,rho)
                        plan['available']=plan['available']*allowed
                    unmet=float(np.maximum(0,actual-plan['available']).sum())
                    record=dict(fleet=fleet,scenario=scenario,time=str(timestamp),model=name,rho=rho,cost_per_km=cost_per_km,demand_threshold=demand_threshold,
                        supply=supply_total,actual_demand=int(actual.sum()),unmet=unmet,
                        forecast_MAE=(np.nan if name=='NoReposition' else float(np.mean(np.abs(actual[allowed]-(actual if name=='Oracle' else sub[name].to_numpy())[allowed])))),
                        service_rate=1-unmet/max(1,actual.sum()),move_cost=plan['move_cost'],moved=plan['moved'],
                        realized_cost=plan['move_cost']+rho*unmet,planned_unmet=plan['planned_unmet'])
                    records.append(record)
                    if fleet=='yellow' and scenario=='base' and timestamp==pd.Timestamp('2024-01-15 08:00') and name=='XGBoost' and not example_written:
                        o,d,c,A=network; flow=plan['flow']; keep=flow>0
                        pd.DataFrame({'origin':zones[o[keep]],'destination':zones[d[keep]],
                           'vehicles':flow[keep],'cost_per_vehicle':c[keep]}).to_csv(ROOT/'results/example_dispatch_flows.csv',index=False)
                        example_written=True
                if timestamp.hour==20:
                    pd.DataFrame(records).to_csv(output,index=False)
                    print('Dispatch',fleet,scenario,timestamp.strftime('%Y-%m'),flush=True)
    detail=pd.DataFrame(records); detail.to_csv(output,index=False)
    # Validate the perfect-information lower bound using matched supply/cost scenarios.
    oracle=detail[detail.model=='Oracle'].set_index(['fleet','scenario','time']).realized_cost
    detail['oracle_cost']=[oracle.loc[(r.fleet,r.scenario,r.time)] for r in detail.itertuples()]
    assert (detail.realized_cost>=detail.oracle_cost-1e-5).all()
    detail['regret']=detail.realized_cost-detail.oracle_cost
    detail.to_csv(output,index=False)
    summary=detail.groupby(['fleet','scenario','model']).agg(hours=('time','size'),
        forecast_MAE=('forecast_MAE','mean'),
        realized_cost=('realized_cost','mean'),unmet=('unmet','mean'),service_rate=('service_rate','mean'),
        move_cost=('move_cost','mean'),moved=('moved','mean'),regret=('regret','mean')).reset_index()
    summary.to_csv(ROOT/'results/dispatch_summary.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    order=['NoReposition','SeasonalNaive']+MODEL_NAMES+['XGBoostCross','Oracle']
    for ax,fleet in zip(axes,FLEETS):
        s=summary[(summary.fleet==fleet)&(summary.scenario=='base')].set_index('model').reindex(order)
        ax.barh(s.index,s.realized_cost,color=['#c34848' if x=='XGBoost' else '#3a8b75' if x=='Oracle' else '#8995a1' for x in s.index])
        ax.invert_yaxis();ax.set(title=fleet.upper(),xlabel='Mean realized scenario cost ($ / hour)')
    fig.tight_layout();fig.savefig(ROOT/'figures/dispatch_costs.png');plt.close(fig)
    return summary

if __name__=='__main__': run_optimization()
