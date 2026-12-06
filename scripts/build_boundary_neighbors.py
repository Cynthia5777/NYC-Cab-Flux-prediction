"""Strict polygon-contact neighbors; no nearest-centroid supplementation."""
from pathlib import Path
import argparse
import geopandas as gpd
import numpy as np
import pandas as pd

def build(shapes,out):
    if str(shapes).endswith('.zip'):shapes=f'zip://{shapes}!taxi_zones/taxi_zones.shp'
    g=gpd.read_file(shapes).to_crs(2263).dissolve(by='LocationID').sort_index()
    geom=g.geometry;cent=geom.centroid;rows=[]
    for zone,shape in geom.items():
        for other in geom.index[geom.touches(shape)]:
            rows.append({'zone_id':zone,'neighbor_id':other,'shared_border':1,
                'dist_km':cent.loc[zone].distance(cent.loc[other])*.0003048})
    pd.DataFrame(rows).to_csv(out,index=False)
    print(len(rows),'directed polygon-contact pairs; point contacts included, no buffer or KNN')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shapes',default='data/external/taxi_zones.zip');p.add_argument('--out',default='data/processed/zone_boundary_neighbors.csv')
    a=p.parse_args();build(a.shapes,a.out)
