"""2023 Jan-Nov diagnostic figures supporting the team's modelling choices.

No 2024 outcome is read. Call from repository root after feature construction.
"""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import geopandas as gpd
REPO=Path(__file__).resolve().parents[1];ROOT=REPO/'nyc_taxi_project'
OUT=ROOT/'figures';RES=ROOT/'results';FLEETS=['yellow','fhvhv'];COLORS=['#d28d20','#365d85']
plt.rcParams.update({'font.size':12,'savefig.dpi':180,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):fig.tight_layout();fig.savefig(OUT/name);plt.close(fig)

def main():
    cols=['time','zone','pickups','eligible','hour','dow','temp_c','precip_mm','own_zone_rel_speed','holiday_federal','holiday_partial_closure','holiday_eve_period']
    panels={};summary=[];acfs=[];neighbor_rows=[];corr=[];quality=[]
    zones=pd.read_csv(REPO/'data/processed/zones.csv').set_index('zone_id')
    # Pure polygon contacts remain a descriptive geographic diagnostic.
    neighbor=pd.read_csv(REPO/'data/processed/zone_boundary_neighbors.csv')
    for fleet in FLEETS:
        d=pd.read_parquet(ROOT/f'data/processed/features_{fleet}.parquet',columns=cols)
        d=d[(d.time<'2023-12-01')&d.eligible].copy();d['weekend']=np.where(d.dow>=5,'Weekend','Weekday')
        panels[fleet]=d
        mean=d.groupby('zone').pickups.mean();tot=d.groupby('zone').pickups.sum().sort_values(ascending=False)
        summary.append(dict(fleet=fleet,rows=len(d),zero_fraction=(d.pickups==0).mean(),raw_skew=d.pickups.skew(),log_skew=np.log1p(d.pickups).skew(),top20_share=tot.head(20).sum()/tot.sum(),fraction_zones_below_half=(mean<.5).mean()))
        wide=d.pivot(index='time',columns='zone',values='pickups').sort_index();how=wide.index.dayofweek*24+wide.index.hour
        residual=wide-wide.groupby(how).transform('mean');busy=mean.index[mean>=1]
        for lag in [1,2,3,6,12,24,48,168,336,672,1344,2016]:
            # Reindex the complete clock grid before shifting; gaps must not compress time.
            w=wide.reindex(pd.date_range('2023-01-01','2023-11-30 23:00',freq='h'))
            rr=residual.reindex(w.index)
            acfs.append(dict(fleet=fleet,lag=lag,raw=w[busy].corrwith(w[busy].shift(lag)).mean(),residual=rr[busy].corrwith(rr[busy].shift(lag)).mean(),zones=len(busy)))
        c=residual.corr();adj=set(zip(neighbor.zone_id,neighbor.neighbor_id))
        for i,a in enumerate(c.columns):
            for b in c.columns[i+1:]:
                if np.isfinite(c.loc[a,b]):neighbor_rows.append(dict(fleet=fleet,zone=a,other=b,adjacent=(a,b) in adj,correlation=c.loc[a,b]))
        raw=pd.read_parquet(REPO/f'data/processed/hourly_{fleet}.parquet',columns=['pickups'])
        quality.append(dict(fleet=fleet,panel_rows=len(raw),zero_pickup_cells=int((raw.pickups==0).sum()),note='Dense zero cells: absent pickup groups, not proof of true zero demand during an outage'))
    raw=pd.read_parquet(REPO/'data/processed/hourly_green.parquet',columns=['pickups'])
    quality.append(dict(fleet='green',panel_rows=len(raw),zero_pickup_cells=int((raw.pickups==0).sum()),note='Dense zero cells include service restrictions; not evidence of zero citywide demand'))
    pd.DataFrame(summary).to_csv(RES/'eda_summary.csv',index=False);pd.DataFrame(acfs).to_csv(RES/'eda_acf.csv',index=False)
    pd.DataFrame(neighbor_rows).to_csv(RES/'eda_neighbor_correlations.csv',index=False);pd.DataFrame(quality).to_csv(RES/'panel_zero_audit.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for j,fleet in enumerate(FLEETS):
        x=panels[fleet].pickups
        axes[0,j].hist(x,bins=np.linspace(0,float(x.max())+1,61),color=COLORS[j]);axes[0,j].set_yscale('log');axes[0,j].set(title=('HVFHV' if fleet=='fhvhv' else fleet.upper()),xlabel='Pickups',ylabel='Zone-hours (log)')
        axes[1,j].hist(np.log1p(x),bins=35,color=COLORS[j]);axes[1,j].set(xlabel='log1p(pickups)',ylabel='Zone-hours')
    save(fig,'eda_distribution.png')
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for j,fleet in enumerate(FLEETS):
        d=panels[fleet];d.groupby(['hour','weekend']).pickups.mean().unstack().plot(ax=axes[0,j]);axes[0,j].set(title=('HVFHV' if fleet=='fhvhv' else fleet.upper()),ylabel='Mean pickups / zone-hour')
        d.groupby(d.time.dt.month).pickups.mean().plot(ax=axes[1,j],marker='o',color=COLORS[j]);axes[1,j].set(xlabel='2023 month',ylabel='Mean pickups / zone-hour')
    save(fig,'eda_temporal.png')
    shp=f'zip://{REPO}/data/external/taxi_zones.zip!taxi_zones/taxi_zones.shp'
    g=gpd.read_file(shp).dissolve(by='LocationID')
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for j,fleet in enumerate(FLEETS):
        v=panels[fleet].groupby('zone').pickups.mean();g['log_demand']=np.log1p(v.reindex(g.index));g.plot(column='log_demand',ax=axes[0,j],legend=True,cmap='YlOrRd');axes[0,j].set_title(('HVFHV' if fleet=='fhvhv' else fleet.upper())+':\nlog1p mean hourly pickups');axes[0,j].set_axis_off()
        y=np.sort(v);axes[1,j].plot(np.linspace(0,1,len(y)+1),np.r_[0,y.cumsum()/y.sum()],color=COLORS[j]);axes[1,j].plot([0,1],[0,1],ls='--',color='gray');axes[1,j].set(xlabel='Cumulative fraction of zones',ylabel='Cumulative fraction of pickups')
    save(fig,'eda_spatial.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5));a=pd.DataFrame(acfs)
    for fleet,color in zip(FLEETS,COLORS):
        q=a[a.fleet==fleet];axes[0].plot(q.lag,q.raw,'o-',label=fleet,color=color);axes[1].plot(q.lag,q.residual,'o-',label=fleet,color=color)
    for ax in axes:ax.set_xscale('log');ax.set_xlabel('Clock-hour lag');ax.set_ylabel('Mean within-zone correlation');ax.legend()
    axes[0].set_title('Raw demand');axes[1].set_title('After zone × hour-of-week centering');save(fig,'eda_acf.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,fleet in zip(axes,FLEETS):
        d=panels[fleet];flags=['holiday_federal','holiday_partial_closure','holiday_eve_period'];normal=d[~d[flags].any(axis=1)].groupby('hour').pickups.mean();ax.plot(normal.index,normal,label='Other days',color='black')
        for f in flags:d[d[f]==1].groupby('hour').pickups.mean().plot(ax=ax,label=f.replace('holiday_',''))
        ax.set(title=('HVFHV' if fleet=='fhvhv' else fleet.upper()),xlabel='Hour',ylabel='Mean pickups / zone-hour');ax.legend(fontsize=10)
    save(fig,'eda_holidays.png')
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    for j,fleet in enumerate(FLEETS):
        d=panels[fleet].copy();d['rain']=np.where(d.precip_mm>0,'Rain','Dry');d.groupby(['hour','rain']).pickups.mean().unstack().plot(ax=axes[j,0]);axes[j,0].set_title(('HVFHV' if fleet=='fhvhv' else fleet.upper()))
        for ax,c,label in [(axes[j,1],'temp_c','Temperature (C)'),(axes[j,2],'own_zone_rel_speed','Relative congestion')]:
            bins=pd.qcut(d[c],10,duplicates='drop');q=d.groupby(bins,observed=True).agg(x=(c,'mean'),y=('pickups','mean'));ax.plot(q.x,q.y,'o-');ax.set(xlabel=label,ylabel='Mean pickups')
    save(fig,'eda_weather_congestion.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6));n=pd.DataFrame(neighbor_rows)
    for ax,fleet in zip(axes,FLEETS):
        q=n[n.fleet==fleet];ax.boxplot([q[q.adjacent].correlation,q[~q.adjacent].correlation],tick_labels=['Touches','Does not touch'],showfliers=False);ax.set(title=('HVFHV' if fleet=='fhvhv' else fleet.upper()),ylabel='Residual demand correlation')
    save(fig,'eda_neighbors.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,fleet in zip(axes,FLEETS):
        v=panels[fleet].groupby('zone').pickups.mean().sort_values();ax.plot(np.arange(len(v)),v);ax.axhline(.5,color='red',ls='--',label='0.5 pickups/hour');ax.set_yscale('symlog',linthresh=.5);ax.set_ylim(0,float(v.max())*1.15);ax.set(title=('HVFHV' if fleet=='fhvhv' else fleet.upper()),xlabel='Zone rank',ylabel='Mean pickups/hour');ax.legend()
    save(fig,'eda_low_demand.png')
    a=panels['yellow'].set_index(['time','zone']).pickups;b=panels['fhvhv'].set_index(['time','zone']).pickups
    both=pd.concat([a.rename('yellow'),b.rename('fhvhv')],axis=1).dropna()
    by=both.groupby(level='zone').corr().loc[(slice(None),'yellow'),'fhvhv'];by.index=by.index.droplevel(1);by.rename('raw_cross_service_correlation').to_csv(RES/'eda_cross_service_by_zone.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for fleet,color in zip(FLEETS,COLORS):
        d=panels[fleet];v=d.groupby('hour').pickups.mean();axes[0].plot(v.index,v/v.mean(),label=fleet,color=color)
    axes[0].set(xlabel='Hour',ylabel='Hourly mean / overall mean');axes[0].legend();axes[1].hist(by.dropna(),bins=25);axes[1].set(xlabel='Within-zone Yellow/HVFHV correlation',ylabel='Zones');save(fig,'eda_cross_service.png')
    print('EDA complete: nine figures, 2023 Jan-Nov only')
if __name__=='__main__':main()
