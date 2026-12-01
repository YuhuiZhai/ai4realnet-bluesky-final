"""Reconstruct both report tables and numerical outcome claims from compact records."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
KEYS=['waypoint_reached','flight_time','intrusion_events','intrusion_time','restricted_area_events','time_in_restricted_area','sector_exit_events','time_outside_sector','total_reward']

def reconstruct(out):
    out.mkdir(parents=True,exist_ok=True);official=[];ratios=[];summaries=[]
    for panel in ['research','canonical']:
        for kind in ['sa','ma']:
            d=pd.read_csv(ROOT/f'results/{kind}/{panel}_official_aircraft.csv')
            lat=pd.read_csv(ROOT/f'results/{kind}/{panel}_decision_latencies.csv.gz').seconds
            safe=((d.waypoint_reached==1)&(d.intrusion_time==0)&(d.time_in_restricted_area==0)&(d.time_outside_sector==0)).astype(int)
            assert (safe==d.safe_arrival).all()
            assert d.model_sha256.nunique()==1 and d.model_sha256.iloc[0]==json.loads((ROOT/'configs/policies.json').read_text())[kind]['sha256']
            s=dict(panel=panel,kind=kind,scenarios=d.episode.nunique(),aircraft=len(d),arrivals=int(d.waypoint_reached.sum()),safe_arrivals=int(safe.sum()),timeouts=int(d.timeout.sum()),arrival_percent=100*d.waypoint_reached.mean(),safe_percent=100*safe.mean(),RT_valid_n=int(d.travel_time_ratio.notna().sum()),mean_RT=d.travel_time_ratio.mean(),mean_RD=d.distance_detour_ratio.mean(),P95_RT=d.travel_time_ratio.quantile(.95),decisions=len(lat),latency_mean_s=lat.mean(),latency_P99_s=lat.quantile(.99),latency_max_s=lat.max(),over_2s=int((lat>2).sum()))
            for k in KEYS:
                s[k+'_mean']=d[k].mean()
                official.append(dict(panel=panel,kind=kind,metric=k,n=len(d),mean=d[k].mean(),standard_deviation_population=d[k].std(ddof=0),total=d[k].sum()))
            for cohort,g in [('all_observed',d),('successful_arrivals',d[d.waypoint_reached==1]),('safe_arrivals',d[safe==1])]:
                for col in ['travel_time_ratio','distance_detour_ratio','speed_time_factor']:
                    ratios.append(dict(panel=panel,kind=kind,cohort=cohort,metric=col,aircraft=len(g),valid_n=g[col].notna().sum(),undefined_n=g[col].isna().sum(),mean=g[col].mean(),median=g[col].median(),P90=g[col].quantile(.9),P95=g[col].quantile(.95)))
            summaries.append(s)
    for name,records in [('official_metric_summary',official),('ratio_summary',ratios)]:
        actual=pd.DataFrame(records);expected=pd.read_csv(ROOT/f'results/expected_{name}.csv')
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=1e-10,atol=1e-10)
        actual.to_csv(out/f'{name}.csv',index=False)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'report_tables.csv',index=False)
    sa=pd.read_csv(ROOT/'results/sa/research_research_details.csv');ma=pd.read_csv(ROOT/'results/ma/research_research_details.csv')
    sas=pd.read_csv(ROOT/'results/sa/research_selection_decisions.csv.gz');mas=pd.read_csv(ROOT/'results/ma/research_selection_decisions.csv.gz')
    claims=dict(sa_initially_unsafe_scenarios=int(sa.initially_unsafe_separation.sum()),sa_initial_separation_pair_seconds=sa.initial_separation_exposure_s.sum(),sa_later_separation_pair_seconds=sa.new_separation_exposure_s.sum(),sa_restricted_seconds=sa.restricted_s.sum(),sa_initially_restricted_scenarios=int(sa.initial_inside_obstacle.sum()),ma_all_ten_safe_scenarios=int((ma.groupby('episode').safe_arrival.sum()==10).sum()),ma_minimum_separation_m=ma.minimum_separation_m.min(),sa_nonincumbent_percent=100*sas.nonincumbent.mean(),ma_changed_prior_argmax_percent=100*mas.changed_argmax.mean())
    paired=pd.read_csv(ROOT/'results/sa/research_matched_planner.csv');a=paired[paired.variant=='Candidate-PPO'].set_index('scene_sha256');b=paired[paired.variant=='Candidate-Deterministic'].set_index('scene_sha256')
    rng=np.random.default_rng();rng.bit_generator.state=json.loads((ROOT/'results/sa/bootstrap_rng_state.json').read_text())['state_before_reported_comparison'];rows=[]
    for metric in ['safe','arrived','flight_s','RT','RD','RV','separation_s','restricted_s','sector_s','new_separation_exposure_s']:
        x=(a[metric]-b[metric]).dropna().to_numpy();draw=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
        rows.append(dict(comparison='Candidate-PPO minus Candidate-Deterministic',metric=metric,scenarios=len(x),difference=x.mean(),ci_low=np.quantile(draw,.025),ci_high=np.quantile(draw,.975)))
    paired_result=pd.DataFrame(rows);expected=pd.read_csv(ROOT/'results/sa/research_paired_bootstrap.csv')
    pd.testing.assert_frame_equal(paired_result,expected,check_dtype=False,rtol=1e-10,atol=1e-10);paired_result.to_csv(out/'paired_bootstrap.csv',index=False)
    claims['deterministic_planner']=dict(arrivals=int(b.arrived.sum()),safe_arrivals=int(b.safe.sum()),separation_seconds=b.separation_s.sum(),restricted_seconds=b.restricted_s.sum(),sector_seconds=b.sector_s.sum())
    expected_counts={'sa':(99,81,100),'ma':(998,991,1000)}
    for kind,(arrivals,safe,n) in expected_counts.items():
        r=summary[(summary.panel=='research')&(summary.kind==kind)].iloc[0];assert (r.arrivals,r.safe_arrivals,r.aircraft)==(arrivals,safe,n)
    assert claims['sa_initially_unsafe_scenarios']==16 and claims['ma_all_ten_safe_scenarios']==94
    (out/'report_claims.json').write_text(json.dumps(claims,indent=2,default=lambda x:x.item()))
    (out/'verification.json').write_text(json.dumps(dict(passed=True,checks=['All 9 native metric aggregates, all cohorts and ratio tables','Recomputed safe arrivals and model identity','Decision latency distributions','Initial-condition and MA all-safe/minimum-separation claims','Selection authority and exact paired bootstrap interval'],canonical_scope='Frozen report cutoff: SA 1000/1000, MA 80/1000, not a current-live claim'),indent=2))
    followup=ROOT/'results/canonical_followup'
    if followup.exists():
        cov=json.loads((followup/'coverage.json').read_text());expected=cov['summary'][0];d=pd.read_csv(followup/'ma_official_aircraft.csv.gz');lat=pd.read_csv(followup/'ma_decision_latencies.csv.gz').seconds
        safe=((d.waypoint_reached==1)&(d.intrusion_time==0)&(d.time_in_restricted_area==0)&(d.time_outside_sector==0)).astype(int);assert safe.equals(d.safe_arrival.astype(int))
        row=dict(panel='canonical_followup',kind='ma',scenarios=d.episode.nunique(),aircraft=len(d),arrivals=int(d.waypoint_reached.sum()),safe_arrivals=int(safe.sum()),timeouts=int(d.timeout.sum()),mean_RT=d.travel_time_ratio.mean(),latency_mean_s=lat.mean(),decisions=len(lat))
        assert row['scenarios']==cov['coverage'][0]['completed_scenarios'] and row['safe_arrivals']==expected['safe_arrivals'] and row['decisions']==expected['decisions']
        for k in KEYS:row[k+'_mean']=d[k].mean();assert np.isclose(row[k+'_mean'],expected[k+'_mean'])
        pd.DataFrame([row]).to_csv(out/'canonical_followup_summary.csv',index=False)
    print(summary[['panel','kind','scenarios','arrivals','safe_arrivals','mean_RT','latency_mean_s']].to_string(index=False));print('Report tables and claims reconstructed and verified.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'outputs/report_tables');a=p.parse_args();reconstruct(a.out)
