"""Sequential mutually exclusive cleaning counts, using canonical cleaning SQL."""
import sys,argparse
from pathlib import Path
import duckdb,pandas as pd
from tlc_clean import clean_trips_sql
REPO=Path(__file__).resolve().parents[1];OUT=REPO/'nyc_taxi_project/results/raw_quality_monthly.csv'
TIME={'yellow':'tpep_pickup_datetime','green':'lpep_pickup_datetime','fhvhv':'pickup_datetime'}

def main(raw):
    con=duckdb.connect();con.execute("SET threads=1");con.execute("SET memory_limit='3GB'")
    con.execute('SET preserve_insertion_order=false')
    temp=REPO/'nyc_taxi_project/tmp/duckdb_audit';temp.mkdir(exist_ok=True)
    con.execute("SET temp_directory=?",[str(temp)])
    rows=pd.read_csv(OUT).to_dict('records') if OUT.exists() else [];done={x['filename'] for x in rows}
    for svc in TIME:
        files=sorted(raw.glob(f'{svc}_tripdata_*.parquet')) or sorted((raw/svc).glob('*.parquet'))
        assert len(files)==24,(svc,len(files))
        for path in files:
            if path.name in done:continue
            safe=str(path).replace("'","''");start=pd.Timestamp(path.stem[-7:]+'-01');end=start+pd.offsets.MonthBegin(1)
            n=con.execute('SELECT count(*) FROM read_parquet(?)',[str(path)]).fetchone()[0]
            d=con.execute('SELECT count(*) FROM (SELECT DISTINCT * FROM read_parquet(?))',[str(path)]).fetchone()[0]
            con.execute(f'CREATE OR REPLACE TEMP TABLE cleaned AS {clean_trips_sql(svc,safe)}')
            c=con.execute('SELECT count(*) FROM cleaned').fetchone()[0]
            nominal=con.execute(f'SELECT count(*) FROM cleaned WHERE {TIME[svc]}>=? AND {TIME[svc]}<?',[start,end]).fetchone()[0]
            valid=con.execute(f'SELECT count(*) FROM cleaned WHERE {TIME[svc]}>=? AND {TIME[svc]}<? AND PULocationID BETWEEN 1 AND 263',[start,end]).fetchone()[0]
            rows.append(dict(fleet=svc,filename=path.name,raw_rows=n,exact_duplicates_removed=n-d,matched_reversals_removed=d-c,
                outside_nominal_month_or_missing_time=c-nominal,invalid_pickup_zone=nominal-valid,retained_pickups=valid))
            pd.DataFrame(rows).to_csv(OUT,index=False);print(svc,path.name,valid,flush=True)
            con.execute('DROP TABLE cleaned')
    pd.DataFrame(rows).groupby('fleet').sum(numeric_only=True).to_csv(OUT.with_name('raw_quality_summary.csv'))
    print('Completed 72-file quality audit')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);main(p.parse_args().raw)
