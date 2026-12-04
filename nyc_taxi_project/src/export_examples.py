"""Export teaching excerpts; --raw optionally rebuilds the raw trip sample."""
import argparse
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from part1_data import ROOT,REPO

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--raw',type=Path,default=REPO/'data/raw')
    args=parser.parse_args()
    hourly=pd.read_parquet(ROOT/'data/processed/hourly_yellow.parquet',
        filters=[('zone','=',161),('time','<',pd.Timestamp('2023-01-11'))])
    hourly.to_csv(ROOT/'data/examples/hourly_yellow_zone161.csv',index=False)
    p=pd.read_parquet(ROOT/'results/predictions_yellow.parquet',filters=[('time','=',pd.Timestamp('2024-01-15 08:00'))])
    p.to_csv(ROOT/'data/examples/predictions_yellow_2024-01-15_08.csv',index=False)
    source=args.raw/'green_tripdata_2023-01.parquet'
    if not source.exists():source=args.raw/'green'/source.name
    if source.exists():
        cols=['lpep_pickup_datetime','lpep_dropoff_datetime','PULocationID','DOLocationID','trip_type']
        sample=next(pq.ParquetFile(source).iter_batches(batch_size=2000,columns=cols)).to_pandas()
        sample=sample[(sample.lpep_pickup_datetime>='2023-01-01')&(sample.lpep_pickup_datetime<'2023-02-01')&sample.PULocationID.between(1,263)].head(1000)
        sample.rename(columns={'lpep_pickup_datetime':'pickup_datetime','lpep_dropoff_datetime':'dropoff_datetime',
            'PULocationID':'pickup_zone','DOLocationID':'dropoff_zone'}).to_csv(ROOT/'data/examples/raw_green_sample.csv',index=False)
    assert (ROOT/'data/examples/raw_green_sample.csv').exists(),'Retain the committed sample or pass --raw.'
    print('Exported unified hourly/features/prediction teaching examples')
if __name__=='__main__':main()
