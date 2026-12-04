"""Person 2: leakage-aware time, spatial, weather and cross-fleet features."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
import geopandas as gpd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.spatial.distance import cdist
from part1_data import ROOT, FLEETS, START, END, DST_DAYS

def spatial_features(zones):
    archive=ROOT/'data/external/taxi_zones.zip'
    with zipfile.ZipFile(archive) as z:
        shp=next(name for name in z.namelist() if name.endswith('.shp'))
    geo=gpd.read_file(f'zip://{archive}!{shp}').dissolve(by='LocationID')
    geo=geo.to_crs('EPSG:2263').reindex(zones)
    assert geo.geometry.notna().all(), 'Every modeled zone must have geometry'
    centroid=geo.geometry.centroid
    xy=np.column_stack([centroid.x,centroid.y]) * 0.0003048 # feet to km
    distance=cdist(xy,xy)
    neighbors=np.argsort(distance,axis=1)[:,1:5]
    weights=np.zeros_like(distance,dtype='float32')
    for i,row in enumerate(neighbors): weights[i,row]=.25
    np.savez(ROOT/'data/processed/spatial.npz',zones=zones,xy=xy,distance=distance,weights=weights)
    return xy,weights

def weather_features(times):
    weather=pd.concat([pd.read_csv(ROOT/f'data/external/weather_{y}.csv',low_memory=False) for y in (2023,2024)])
    # NOAA timestamps are UTC. Preserve observation time; convert to local civil bins.
    weather['time']=pd.to_datetime(weather.DATE,utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None).dt.floor('h')
    tmp=weather.TMP.astype(str).str.split(',',expand=True)
    temp=pd.to_numeric(tmp[0],errors='coerce')/10
    weather['temperature']=temp.where((temp<80)&(temp>-60)&tmp[1].isin(['0','1','4','5']))
    aa=weather.get('AA1',pd.Series('',index=weather.index)).fillna('').str.split(',',expand=True).reindex(columns=range(4))
    rain=pd.to_numeric(aa[1],errors='coerce')/10
    weather['precipitation']=rain.where(aa[0].eq('01')&aa[3].isin(['0','1','4','5'])&(rain<900))
    hourly=weather.groupby('time')[['temperature','precipitation']].mean().reindex(times)
    # At target hour t use measurements from t-2: an extra hour for reporting latency.
    hourly['temperature']=hourly.temperature.ffill(limit=6)
    hourly=hourly.shift(2)
    hourly['weather_missing']=hourly.isna().any(axis=1).astype('int8')
    hourly.columns=['temperature_lag2','precipitation_lag2','weather_missing']
    hourly.to_parquet(ROOT/'data/processed/weather_hourly.parquet')
    return hourly

def build_features():
    zones_df=pd.read_csv(ROOT/'data/processed/zones.csv').sort_values('LocationID')
    zones=zones_df.LocationID.to_numpy(); n=len(zones)
    # Infer the grid from the complete input panel (also supports a training-only run).
    times=pd.DatetimeIndex(pd.read_parquet(ROOT/'data/processed/hourly_yellow.parquet',columns=['time']).time.drop_duplicates())
    assert times.equals(pd.date_range(times[0],times[-1],freq='h'))
    h=len(times)
    xy,weights=spatial_features(zones)
    weather=weather_features(times)
    holidays=USFederalHolidayCalendar().holidays(START,END)
    counts={}
    for fleet in FLEETS:
        counts[fleet]=pd.read_parquet(ROOT/f'data/processed/hourly_{fleet}.parquet',columns=['pickups']).pickups.to_numpy().reshape(h,n)
    catalogs={}
    for fleet in FLEETS:
        frame=pd.read_parquet(ROOT/f'data/processed/hourly_{fleet}.parquet')
        assert len(frame)==h*n and np.array_equal(frame.zone.to_numpy()[:n],zones)
        y=pd.DataFrame(counts[fleet],index=times,columns=zones,dtype='float32')
        out=frame[['time','zone','pickups']].copy()
        out['borough']=np.tile(pd.Categorical(zones_df.Borough).codes,h).astype('int8')
        for name,values in [('hour',times.hour),('dow',times.dayofweek),('month',times.month),
                             ('holiday',times.normalize().isin(holidays).astype(int))]:
            out[name]=np.repeat(values,n).astype('int8')
        out['x_km']=np.tile(xy[:,0],h).astype('float32')
        out['y_km']=np.tile(xy[:,1],h).astype('float32')
        for lag in (1,2,3,24,168): out[f'lag_{lag}']=y.shift(lag).to_numpy().ravel()
        for window in (3,24,168):
            out[f'rolling_{window}']=y.shift(1).rolling(window,min_periods=window).mean().to_numpy().ravel()
        out['trend_3_24']=out.rolling_3-out.rolling_24
        out['trend_day']=out.lag_1-out.lag_24
        out['nearby_lag1']=(y.shift(1).to_numpy()@weights.T).ravel()
        drops=pd.DataFrame(frame.dropoffs.to_numpy().reshape(h,n),index=times)
        out['dropoffs_lag1']=drops.shift(1).to_numpy().ravel()
        out['dropoffs_3h']=drops.shift(1).rolling(3).sum().to_numpy().ravel()
        sums=pd.DataFrame(frame.duration_sum.to_numpy().reshape(h,n),index=times)
        nums=pd.DataFrame(frame.duration_n.to_numpy().reshape(h,n),index=times)
        out['duration_3h']=(sums.shift(1).rolling(3).sum()/nums.shift(1).rolling(3).sum().replace(0,np.nan)).to_numpy().ravel()
        for col in weather: out[col]=np.repeat(weather[col].to_numpy(),n)
        own=[c for c in out.columns if c not in ['time','pickups']]
        cross=[]
        for other in FLEETS:
            if other==fleet: continue
            other_y=pd.DataFrame(counts[other],index=times)
            for lag in (1,24,168):
                col=f'{other}_lag_{lag}'; out[col]=other_y.shift(lag).to_numpy().ravel(); cross.append(col)
        out['target_log']=np.log1p(out.pickups).astype('float32')
        out['eligible']=(out.time>=START+pd.Timedelta(hours=168)) & ~out.time.dt.normalize().isin(DST_DAYS)
        # Civil-hour bins are deliberate; exclude both DST transition dates each year.
        for c in out.select_dtypes(include='float64').columns: out[c]=out[c].astype('float32')
        out.to_parquet(ROOT/f'data/processed/features_{fleet}.parquet',index=False)
        catalogs[fleet]={'own':own,'combined':own+cross,'cross':cross}
        print(f'Features {fleet}: {len(out):,} rows, {len(own+cross)} predictors',flush=True)
    (ROOT/'data/processed/feature_catalog.json').write_text(json.dumps(catalogs,indent=2))
    return catalogs

if __name__=='__main__': build_features()
