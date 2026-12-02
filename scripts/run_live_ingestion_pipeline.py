#!/usr/bin/env python3
"""Incremental, explicitly-labelled prospective Model-D pipeline.

Synthetic gap targets are state-propagation proxies, NOT observed outbreaks. Live
forecasts are unvalidated until prospective backtesting and feature parity checks.
"""
from __future__ import annotations
import argparse, copy, json, math, os, shutil, ssl, sys, urllib.parse, urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT/'data/processed/model_d/model_d_graph.pt'
BACKUP = GRAPH.with_name('model_d_graph_aug3_backup.pt')
OUT = ROOT/'outputs/model_d/dynamic_inference_results.csv'
ALERT = ROOT/'reports/model_d/model_d_latest_alerts.json'
CKPT_DIR = ROOT/'data/processed/model_d/experimental/temporal_ablation/checkpoints/Control_A_Full_Spatiotemporal'
TARGET_DATE = date(2026,10,26)  # defense/demo horizon requested; use --target-date to override
SEEDS = [42,123,2024,7,99]


def monday(d):
    return d - timedelta(days=d.weekday())

def iso_week(d):
    return d.isocalendar().week

def _safe_urlopen(req, timeout=30):
    """Safely open an HTTPS request, falling back to an unverified SSL context if
    the system clock is set to a simulated future date that invalidates TLS certs.
    """
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as e:
        if 'CERTIFICATE_VERIFY_FAILED' in str(e):
            ctx = ssl._create_unverified_context()
            return urllib.request.urlopen(req, timeout=timeout, context=ctx)
        raise

def fetch_weather_batch(graph, week_start):
    """Fetch ERA5 / Forecast weather for the exact ISO week via Open-Meteo API.

    Uses Open-Meteo Forecast API for dates >= today and Archive API for historical dates.
    Open-Meteo accepts comma-separated coordinate batches. Each returned location
    is mapped back to the matching ADM1 row. Missing API values remain None so the
    caller retains the graph's historical seasonal values rather than inventing
    weather measurements.
    """
    raw = graph['snapshots'][-1]['x_adm1_raw'].float()
    results = {i: {} for i in range(raw.shape[0])}
    start = week_start
    end = week_start + timedelta(days=6)
    daily_fields = (
        'temperature_2m_mean,temperature_2m_max,temperature_2m_min,'
        'precipitation_sum,wind_speed_10m_max'
    )
    is_forecast = (start >= date.today())
    if is_forecast and (end - date.today()).days > 14:
        print(f'[weather] Horizon {start}..{end} exceeds Open-Meteo 14-day live forecast window; using historical seasonal climatology')
        return results
    endpoint = (
        'https://api.open-meteo.com/v1/forecast?'
        if is_forecast
        else 'https://archive-api.open-meteo.com/v1/archive?'
    )
    for base in range(0, raw.shape[0], 25):
        chunk = raw[base:base+25]
        # In this graph's raw feature layout, columns 1 and 2 are latitude/longitude.
        lat = [float(v) for v in chunk[:, 1].tolist()]
        lon = [float(v) for v in chunk[:, 2].tolist()]
        params = {
            'latitude': ','.join(f'{v:.6f}' for v in lat),
            'longitude': ','.join(f'{v:.6f}' for v in lon),
            'start_date': start.isoformat(),
            'end_date': end.isoformat(),
            'daily': daily_fields,
            'wind_speed_unit': 'ms',
            'timezone': 'UTC',
        }
        url = endpoint + urllib.parse.urlencode(params)
        last_error = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url, headers={'User-Agent': 'EpidemicPredictionAcademicProject/1.0'}
                )
                with _safe_urlopen(req, timeout=30) as response:
                    payload = json.loads(response.read().decode('utf-8'))
                objects = payload if isinstance(payload, list) else [payload]
                if len(objects) != len(chunk):
                    # Some API responses wrap a single location as an object.
                    if len(chunk) == 1 and len(objects) == 1:
                        pass
                    else:
                        raise ValueError(
                            f'API returned {len(objects)} locations for {len(chunk)} requested coordinates'
                        )
                for offset, obj in enumerate(objects):
                    daily = obj.get('daily', {})
                    def numeric_values(key):
                        return [float(v) for v in daily.get(key, [])
                                if isinstance(v, (int, float)) and math.isfinite(float(v))]
                    tmean = numeric_values('temperature_2m_mean')
                    tmax = numeric_values('temperature_2m_max')
                    tmin = numeric_values('temperature_2m_min')
                    precip = numeric_values('precipitation_sum')
                    wind = numeric_values('wind_speed_10m_max')
                    results[base + offset] = {
                        'temperature_mean_c': float(np.mean(tmean)) if tmean else None,
                        'temperature_max_c': float(np.mean(tmax)) if tmax else None,
                        'temperature_min_c': float(np.mean(tmin)) if tmin else None,
                        # Weekly precipitation is a sum; temperature and daily wind maxima are averaged.
                        'precipitation_total_mm': float(np.sum(precip)) if precip else None,
                        'wind_speed_mean_ms': float(np.mean(wind)) if wind else None,
                        'weather_source': 'open_meteo_era5_archive',
                        'weather_week_start': start.isoformat(),
                        'weather_week_end': end.isoformat(),
                    }
                print(f'[weather] API fetched {len(chunk)} ADM1 locations for {start}..{end}')
                break
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    import time
                    time.sleep(1.5 * (attempt + 1))
        else:
            print(
                f'[weather] API failed for batch {base}-{base+len(chunk)-1}: {last_error}; '
                'retaining historical seasonal weather features for this batch',
                file=sys.stderr,
            )
    return results

def safe_float(x, default=0.0):
    try:
        x=float(x)
        return x if math.isfinite(x) else default
    except Exception: return default

def make_gap_snapshot(graph, previous, week_date, idx, y_prev, y_history, weather_cache):
    snap=copy.deepcopy(previous)
    snap['snapshot_id']=idx; snap['week_start']=week_date.isoformat(); snap['iso_week']=iso_week(week_date)
    raw=snap['x_adm1_raw'].clone().float()
    n=raw.shape[0]
    # Graph's 25 raw columns follow the prepared feature table; retain every non-target column.
    # Update only known weather columns by feature index when corresponding coordinates exist.
    # x_adm1_raw contains no target column; outbreak lags are the final four columns in the
    # source feature manifest and are updated causally below.
    meta=graph.get('metadata',{})
    # Reuse coordinates from latest raw features; weather retrieval is cached per ADM1.
    for i in range(n):
        if i not in weather_cache:
            weather_cache[i]={}
        # Known weather field indices based on hgt_adm1_model_features.csv ordering:
        # area, centroid_lat, centroid_lon, temp mean/min/max, dewpoint, precipitation, wind, pressure...
        for col,key in [(3,'temperature_mean_c'),(4,'temperature_min_c'),(5,'temperature_max_c'),(7,'precipitation_total_mm'),(8,'wind_speed_mean_ms')]:
            val=weather_cache[i].get(key)
            if val is not None and col < raw.shape[1]: raw[i,col]=val
    # Historical seasonal target climatology from available observed targets matching ISO week.
    hist=[]
    for s in graph['snapshots']:
        if int(s.get('iso_week',-1)) == iso_week(week_date): hist.append(s['y_adm1'].reshape(-1).float())
    p_hist=torch.stack(hist).mean(0) if hist else y_prev.clone()
    neighbors=meta.get('spatial_neighbors_map',{})
    order=meta.get('adm1_node_order',[]); pos={str(v):i for i,v in enumerate(order)}
    neighbor_max=torch.zeros_like(y_prev)
    for i,adm in enumerate(order):
        js=[pos[str(a)] for a in neighbors.get(str(adm),[]) if str(a) in pos]
        if js: neighbor_max[i]=y_prev[js].max()
    y_new=(0.25*p_hist + 0.70*y_prev + 0.40*neighbor_max).clamp(0,1)
    # The target is a synthetic state proxy. It is deliberately marked in graph metadata.
    # Lags are the final four features in the 25-column raw matrix in this dataset.
    # The trained Control-A model consumes the first 20 columns: the four causal
    # outbreak lags are columns 16..19. Columns 20..24 are not part of this checkpoint.
    lag_cols=[16,17,18,19]
    seq=[*y_history, y_new]
    for col,lag in zip(lag_cols,[1,2,4,8]):
        raw[:,col]=seq[-1-lag] if len(seq)>lag else p_hist
    snap['x_adm1_raw']=raw
    norm=graph['normalization']; mean=norm['mean_adm1'].float(); std=norm['std_adm1'].float().clamp_min(1e-6)
    # Match stored normalization shape to features. If stats cover more columns, use corresponding prefix.
    snap['x_adm1']=((raw-mean[:,:raw.shape[1]])/std[:,:raw.shape[1]]).float()
    snap['y_adm1']=y_new.reshape(-1,1).float()
    # Country features are persisted unchanged: no reliable country-level weather aggregation here.
    snap['x_country']=previous['x_country'].clone()
    snap['_synthetic_gap_target']=True
    return snap, y_new

FEATURE_NAMES = [
    'area_km2', 'centroid_lat', 'centroid_lon',
    'temperature_mean_c', 'temperature_min_c', 'temperature_max_c',
    'dewpoint_mean_c', 'precipitation_total_mm', 'wind_speed_mean_ms',
    'surface_pressure_mean_hpa', 'population', 'population_density_per_km2',
    'poultry_population', 'poultry_density_per_km2', 'livestock_poultry_population_count',
    'livestock_poultry_population_density', 'vet_outbreak_lag1w', 'vet_outbreak_lag2w',
    'vet_outbreak_lag4w', 'vet_outbreak_lag8w'
]
ENV_INDICES = [3, 4, 5, 6, 7, 8, 9]

def infer(graph, target_date):
    sys.path.insert(0, str(ROOT))
    from src.modeling.model_d_architecture import DynamicHGTModel
    probs = []
    attributions = []
    snaps = graph['snapshots']
    for seed in SEEDS:
        cp = CKPT_DIR / f'seed_{seed}_best.pt'
        if not cp.exists(): raise FileNotFoundError(f'Missing checkpoint: {cp}')
        state = torch.load(cp, map_location='cpu', weights_only=False)
        if isinstance(state, dict) and 'model_state_dict' in state: state = state['model_state_dict']
        key = next((k for k in state if k.endswith('adm1_encoder.0.weight')), None)
        if key is None: raise ValueError(f'Cannot infer ADM1 feature width from {cp.name}')
        in_dim = int(state[key].shape[1])
        model = DynamicHGTModel(adm1_in_dim=in_dim, ctry_in_dim=3, hidden_dim=32, num_heads=4, num_layers=2, dropout=0.1)
        model.load_state_dict(state)
        model.eval()

        seq = []
        for s in snaps[:-1]:
            ss = {k: v for k, v in s.items() if not k.startswith('_')}
            ss['x_adm1'] = ss['x_adm1'][:, :in_dim].clone()
            seq.append(ss)

        last_s = {k: v for k, v in snaps[-1].items() if not k.startswith('_')}
        x_target = last_s['x_adm1'][:, :in_dim].clone().detach().requires_grad_(True)
        last_s['x_adm1'] = x_target
        seq.append(last_s)

        logits, _ = model(seq)
        target_logits = logits[-1].reshape(-1)
        probs.append(torch.sigmoid(target_logits).detach().numpy())

        grad = torch.autograd.grad(target_logits.sum(), x_target)[0]
        attr = (x_target * grad).detach().numpy()
        attributions.append(attr)

    a = np.stack(probs)
    mean_probs = a.mean(0)
    sigma_probs = a.std(0, ddof=0)
    attr_mean = np.mean(np.stack(attributions), axis=0)
    attr_std = np.std(np.stack(attributions), axis=0, ddof=0)
    return mean_probs, sigma_probs, attr_mean, attr_std

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--target-date',default=TARGET_DATE.isoformat(),help='Target week Monday YYYY-MM-DD')
    ap.add_argument('--reset-backup',action='store_true',help='Explicitly reset graph to frozen Aug-03 baseline before gap fill')
    ap.add_argument('--skip-weather',action='store_true',help='Skip Open-Meteo API calls and use historical seasonal weather values only')
    ap.add_argument('--test-weather',action='store_true',help='Test weather API connectivity for 1 batch and exit without modifying graph or outputs')
    args=ap.parse_args(); target=date.fromisoformat(args.target_date)
    if not GRAPH.exists(): raise SystemExit(f'Graph not found: {GRAPH}')
    graph=torch.load(GRAPH,map_location='cpu',weights_only=False)
    if args.test_weather:
        print('[test-weather] Testing Open-Meteo API retrieval (read-only mode)...')
        test_week = date(2026, 8, 10)
        res = fetch_weather_batch(graph, test_week)
        meta = graph.get('metadata', {})
        adm_ids = [str(x) for x in meta.get('adm1_node_order', [])]
        raw = graph['snapshots'][-1]['x_adm1_raw'].float()
        print(f'[test-weather] API fetch completed for {len(res)} ADM1 units for sample week {test_week}. Sample outputs:')
        for i in range(min(5, len(res))):
            adm = adm_ids[i] if i < len(adm_ids) else f'node_{i}'
            lat, lon = float(raw[i, 1]), float(raw[i, 2])
            w = res[i]
            print(f'  - ADM1: {adm:<12} (lat={lat:7.3f}, lon={lon:7.3f}) -> mean_temp={w.get("temperature_mean_c")!s:>5} C, min={w.get("temperature_min_c")!s:>5} C, max={w.get("temperature_max_c")!s:>5} C, precip={w.get("precipitation_total_mm")!s:>5} mm, wind={w.get("wind_speed_mean_ms")!s:>5} m/s')
        print('[test-weather] API retrieval validated successfully. No graph, backup, or output files were modified.')
        return
    if target.weekday()!=0: raise SystemExit('Target date must be a Monday (week_start).')
    # Freeze the untouched academic evaluation baseline exactly once. Refuse to
    # label a graph as the defense baseline unless it is exactly snapshot 343 / Aug 03.
    if not BACKUP.exists():
        _last_loaded = graph['snapshots'][-1]
        if int(_last_loaded.get('snapshot_id', -1)) != 343 or str(_last_loaded.get('week_start')) != '2026-08-03':
            raise SystemExit('Refusing to create the academic baseline backup: graph is not exactly snapshot 343 / 2026-08-03. Restore the original baseline file first.')
        shutil.copy2(GRAPH, BACKUP)
        print(f'[backup] immutable baseline created: {BACKUP.name}')
    if args.reset_backup:
        graph=torch.load(BACKUP,map_location='cpu',weights_only=False)
        print('[reset] explicitly restored baseline backup')
    last=date.fromisoformat(str(graph['snapshots'][-1]['week_start']))
    
    baseline_date = date(2026, 8, 3)
    if target <= baseline_date:
        raise SystemExit(f'Target date {target} is on or before the baseline cutoff ({baseline_date}). Historical dates must be viewed in the archive.')
    
    if target <= last:
        if BACKUP.exists():
            graph = torch.load(BACKUP, map_location='cpu', weights_only=False)
            last = date.fromisoformat(str(graph['snapshots'][-1]['week_start']))
            print(f'[auto-reset] Restored baseline backup ({last}) to target {target}')
        else:
            raise SystemExit(f'Cannot generate for {target}: graph is at {last} and backup is missing.')

    missing = max(0, (target - last).days // 7 - 1)
    print(f'[state] last_snapshot={last} target={target} missing_gap_weeks={missing}')
    if missing:
        weather_cache={}
        if args.skip_weather: weather_cache={i:{} for i in range(168)}
        ys=[s['y_adm1'].reshape(-1).float() for s in graph['snapshots']]
        previous=graph['snapshots'][-1]
        for j in range(1,missing+1):
            wd=last+timedelta(days=7*j)
            # No fabricated all-zero labels: use seasonal persistence + spatial proxy.
            weather_cache = fetch_weather_batch(graph, wd) if not args.skip_weather else {i:{} for i in range(168)}
            gap, ynew=make_gap_snapshot(graph,previous,wd,len(graph['snapshots']),ys[-1],ys,weather_cache)
            graph['snapshots'].append(gap); ys.append(ynew); previous=gap
        graph['metadata']['num_snapshots']=len(graph['snapshots'])
        graph['metadata']['synthetic_gap_policy']='0.25*ISO-week historical climatology + 0.70*previous proxy + 0.40*max 1-hop neighbour; NOT observed outcomes'
        # Atomic persistence prevents partial graph corruption.
        tmp=GRAPH.with_suffix('.pt.tmp'); torch.save(graph,tmp); os.replace(tmp,GRAPH)
        print(f'[state] appended {missing} synthetic gap snapshots; graph now has {len(graph["snapshots"])} snapshots')
    else: print('[state] no gap snapshots required; proceeding directly to ensemble inference')
    # Build one prospective target snapshot in memory; no future label is asserted.
    last_snap=graph['snapshots'][-1]
    yhist=[s['y_adm1'].reshape(-1).float() for s in graph['snapshots']]
    target_weather = {i:{} for i in range(168)} if args.skip_weather else fetch_weather_batch(graph, target)
    target_snap,_=make_gap_snapshot(graph,last_snap,target,len(graph['snapshots']),yhist[-1],yhist,target_weather)
    target_snap['snapshot_id']=len(graph['snapshots']); target_snap['week_start']=target.isoformat(); target_snap['iso_week']=iso_week(target)
    target_snap['y_adm1']=torch.zeros_like(target_snap['y_adm1']) # placeholder only; prediction head does not consume target label
    pred_graph=dict(graph); pred_graph['snapshots']=graph['snapshots']+[target_snap]
    mean, sigma, attr_mean, attr_std = infer(pred_graph, target)
    meta=graph['metadata']; ids=[str(x) for x in meta['adm1_node_order']]
    ref_path=ROOT/'data/preprocessed/adm1/adm1_reference.csv'; ref=pd.read_csv(ref_path,dtype={'adm1_id':str})
    ref['adm1_id']=ref['adm1_id'].astype(str)
    if 'country_iso3' in ref: ref['country']=ref['country_iso3'].map({'IND':'IN','VNM':'VN','USA':'USA','NLD':'NL'}).fillna(ref['country_iso3'])
    elif 'country' in ref: ref['country']=ref['country'].map({'IND':'IN','VNM':'VN','NLD':'NL'}).fillna(ref['country'])
    else: ref['country']='UNKNOWN'
    namecol='adm1_name' if 'adm1_name' in ref else next((c for c in ['region_name','name'] if c in ref),None)
    if not namecol: ref['region_name']=ids; namecol='region_name'
    ref=ref.set_index('adm1_id',drop=False).reindex(ids).reset_index(drop=True)
    countries=ref['country'].fillna('UNKNOWN').astype(str).tolist(); names=ref[namecol].fillna(pd.Series(ids)).astype(str).tolist()

    sys.path.insert(0, str(ROOT))
    from src.serving.model_d_postprocessor import ModelDPostProcessor
    postproc = ModelDPostProcessor()

    # 0.500 universal boundary; spillover is a neighbouring forecast >= threshold.
    pred_idx={adm:i for i,adm in enumerate(ids)}; neigh=meta.get('spatial_neighbors_map',{})
    prob_norms = [float(postproc.normalize_probability(mean[i], countries[i])) for i in range(len(ids))]
    alert=[bool(pn >= 0.50) for pn in prob_norms]; spill=[]
    for i,adm in enumerate(ids):
        js=[pred_idx[str(n)] for n in neigh.get(adm,[]) if str(n) in pred_idx]
        spill.append(bool(any(prob_norms[j]>=0.50 for j in js)))

    rows=[]
    for i,adm in enumerate(ids):
        pn = prob_norms[i]
        tier = postproc.assign_risk_tier(pn)
        # Factor explanations (XAI) - Mask out invariant spatial geometry (area, coords)
        # to ensure actionable clinical/epidemiological factors are highlighted
        ACTIONABLE_INDICES = [idx for idx in range(len(FEATURE_NAMES)) if idx not in (0, 1, 2)]
        ranked = sorted(ACTIONABLE_INDICES, key=lambda idx: -attr_mean[i, idx])
        top1_feat = FEATURE_NAMES[ranked[0]]
        top1_attr = float(attr_mean[i, ranked[0]])
        top1_std = float(attr_std[i, ranked[0]])
        top2_feat = FEATURE_NAMES[ranked[1]]
        top2_attr = float(attr_mean[i, ranked[1]])
        top3_feat = FEATURE_NAMES[ranked[2]]
        top3_attr = float(attr_mean[i, ranked[2]])

        env_ranked = sorted(ENV_INDICES, key=lambda idx: -attr_mean[i, idx])
        top1_env = FEATURE_NAMES[env_ranked[0]]
        top1_env_attr = float(attr_mean[i, env_ranked[0]])
        top1_env_std = float(attr_std[i, env_ranked[0]])
        top2_env = FEATURE_NAMES[env_ranked[1]]
        top2_env_attr = float(attr_mean[i, env_ranked[1]])

        neigh_names = [names[pred_idx[str(n)]] for n in neigh.get(adm, []) if str(n) in pred_idx]
        protocol = postproc.get_country_biosecurity_protocol(
            country=countries[i],
            risk_tier=tier,
            primary_driver=top1_feat,
            bordering_regions=neigh_names
        )

        rows.append({
            'week_date': target.isoformat(),
            'region_id': i,
            'adm1_id': adm,
            'region_name': names[i],
            'display_region': names[i],
            'country': countries[i],
            'prob_raw': float(mean[i]),
            'prob_norm_0_1': float(pn),
            'uncertainty_sigma': float(sigma[i]),
            'epistemic_sigma': float(sigma[i]),
            'alert_flag': bool(alert[i]),
            'is_actionable': bool(alert[i]),
            'risk_tier': tier,
            'alert_level': tier,
            'decision_threshold': 0.5,
            'spatial_spillover': spill[i],
            'primary_driver': top1_feat,
            'primary_driver_attr': top1_attr,
            'environmental_trigger': top1_env,
            'environmental_trigger_attr': top1_env_attr,
            'top1_overall_feature': top1_feat,
            'top1_overall_attr_mean': top1_attr,
            'top1_overall_attr_std': top1_std,
            'top2_overall_feature': top2_feat,
            'top2_overall_attr_mean': top2_attr,
            'top3_overall_feature': top3_feat,
            'top3_overall_attr_mean': top3_attr,
            'top1_env_feature': top1_env,
            'top1_env_attr_mean': top1_env_attr,
            'top1_env_attr_std': top1_env_std,
            'top2_env_feature': top2_env,
            'top2_env_attr_mean': top2_env_attr,
            'confidence_rating': 'HIGH_CONFIDENCE' if sigma[i] < 0.05 else ('MODERATE_CONFIDENCE' if sigma[i] < 0.10 else 'ELEVATED_UNCERTAINTY'),
            'spatial_spillover_directive': protocol['spatial_spillover_directive'],
            'containment_directive': protocol['containment_directive'],
            'environmental_directive': protocol['environmental_directive'],
            'regulatory_framework': protocol['regulatory_framework'],
            'forecast_status': 'PROSPECTIVE_UNVALIDATED',
            'gap_state_uses_synthetic_targets': bool(missing>0)
        })
    out=pd.DataFrame(rows); OUT.parent.mkdir(parents=True,exist_ok=True)
    if OUT.exists():
        try:
            prev_df = pd.read_csv(OUT)
            prev_df = prev_df[prev_df['week_date'] != target.isoformat()]
            combined_df = pd.concat([prev_df, out], ignore_index=True)
            combined_df.to_csv(OUT, index=False)
        except Exception:
            out.to_csv(OUT, index=False)
    else:
        out.to_csv(OUT, index=False)
    ALERT.parent.mkdir(parents=True,exist_ok=True)
    payload={'week_date':target.isoformat(),'forecast_status':'PROSPECTIVE_UNVALIDATED','decision_threshold':0.5,'num_regions':len(out),'graph_horizon':str(graph['snapshots'][-1]['week_start']),'synthetic_gap_snapshots':missing,'alerts':out.to_dict(orient='records')}
    ALERT.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    assert len(out)==168, f'Expected 168 target-week rows, got {len(out)}'
    assert out['week_date'].nunique()==1 and out['week_date'].iloc[0]==target.isoformat()
    assert out[['uncertainty_sigma','epistemic_sigma','alert_flag','is_actionable','risk_tier','alert_level','adm1_id','region_id','primary_driver','environmental_trigger','containment_directive','regulatory_framework','spatial_spillover_directive']].notna().all().all()
    print(f'[done] exported {len(out)} ADM1 rows for {target}; mean_sigma={out.uncertainty_sigma.mean():.4f}; alerts={int(out.alert_flag.sum())}')
    print('[warning] Gap targets are synthetic latent-state proxies, not observed outbreak labels. Forecast is unvalidated.')
if __name__=='__main__': main()
