"""Turn hourly means of UK-DALE, REDD and REFIT (made by convert.py) into one format.

Each home becomes a dict of arrays (hourly, complete local days only):
  load    whole-home load, kW
  defer   measured load of washing, dishwashing and drying, kW, shape (H, 3)
  status  on/off of the two appliances that used most energy in the first 70% of the record, shape (H, 2)
  tout    outdoor temperature, deg C (Open-Meteo reanalysis; not part of the datasets)
  t       hours since 1970 (UTC), used to drop windows that span a gap
"""
import json, sys
import numpy as np, pandas as pd

SITES = dict(ukdale=("Europe/London", "london", "UK-DALE"), redd=("America/New_York", "boston", "REDD"), refit=("Europe/London", "loughborough", "REFIT"))
# Appliance order in the REFIT files, checked against the power signature of each channel.
# Houses 3 and 11 are left out: solar panels distort their whole-home reading (Murray et al., 2017).
REFIT = {1: "fridge,chest freezer,upright freezer,tumble dryer,washing machine,dishwasher,computer,television,electric heater",
         2: "fridge-freezer,washing machine,dishwasher,television,microwave,toaster,hi-fi,kettle,fan",
         4: "fridge,freezer,fridge-freezer,washing machine 1,washing machine 2,computer,television,microwave,kettle",
         5: "fridge-freezer,tumble dryer,washing machine,dishwasher,computer,television,microwave,kettle,toaster"}
DEFER = [("washing", "washer dryer", "washer_dryer", "washer/dryer"), ("dish",), ("tumble", "immersion", "water heater")]
MAX_DAYS = 730

def weather(folder, site):
    h = json.load(open(f"{folder}/{site}.json"))["hourly"]
    return pd.Series(np.array(h["temperature_2m"], "f8"), pd.to_datetime(h["time"], utc=True)).interpolate()

def home(df, site_cols, names, tz, tout):
    df = df.interpolate(limit=2, limit_area="inside")
    out = pd.DataFrame({"load": df[site_cols].sum(axis=1, min_count=len(site_cols)) / 1000})
    apps = df.drop(columns=site_cols); used = set()
    for j, keys in enumerate(DEFER):
        c = [a for a in apps if a not in used and any(k in names[a].lower() for k in keys)]; used |= set(c)
        out[f"d{j}"] = apps[c].sum(axis=1) / 1000 if c else 0.0
    out["tout"] = tout.reindex(out.index)
    out = out.join(apps); loc = out.index.tz_convert(tz)
    bad = out.load.isna() | out.tout.isna() | (out.load < 0)
    n = (~bad).groupby(loc.date).transform("sum"); size = bad.groupby(loc.date).transform("size")
    keep = (n == 24) & (size == 24); out = out[keep].iloc[: MAX_DAYS * 24]
    if not len(out): return None
    early = out.iloc[: int(len(out) * .7)][list(apps)]
    early = early.loc[:, early.notna().mean() > .5]          # skip meters that report only while the appliance is on
    first = early.fillna(0).sum().sort_values(ascending=False).index[:2]
    status = np.zeros((len(out), 2), "f4")
    for j, a in enumerate(first): status[:, j] = out[a].fillna(0) > 20
    d = np.minimum(out[["d0", "d1", "d2"]].fillna(0).clip(lower=0).values, 6)
    # a channel can read slightly above the whole-home meter; never let deferrable load exceed it
    s = np.maximum(d.sum(1) / np.maximum(out.load.values, 1e-6), 1); d = d / s[:, None]
    wk = (out.index.tz_convert(tz).dayofweek >= 5).astype("f4")
    return dict(weekend=np.asarray(wk), load=out.load.values.astype("f4"), defer=d.astype("f4"), status=status, tout=out.tout.values.astype("f4"),
                t=(out.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1h"), start=str(out.index[0])[:10], end=str(out.index[-1])[:10],
                top=[names[a] for a in first], deferrable=[a for a in used])

def load_all(hourly, wx, min_days=21):
    homes = {}
    for ds, (tz, site, label) in SITES.items():
        T = weather(wx, site)
        for k in ([1, 2, 3, 4, 5, 6] if ds != "refit" else list(REFIT)):
            try: df = pd.read_pickle(f"{hourly}/{ds}_{k if ds == 'refit' else f'building{k}'}.pkl")
            except FileNotFoundError: continue
            if ds == "refit":
                s = ["Aggregate"]; nm = dict(zip([f"Appliance{i}" for i in range(1, 10)], REFIT[k].split(",")))
            else:
                s = [c for c in df if c.startswith("SITE")]
                if ds == "ukdale": df = df.drop(columns=s[1:]); s = s[:1]      # homes 1 and 2 have a second meter on the same supply
                nm = {c: c.split(":")[1].replace("_", " ") for c in df}
            h = home(df, s, nm, tz, T)
            if h and len(h["load"]) >= min_days * 24: homes[f"{label} {k}"] = h
            else: print("left out", label, k, "complete days:", 0 if h is None else len(h["load"]) // 24)
    return homes

if __name__ == "__main__":
    for n, h in load_all(*sys.argv[1:3]).items():
        g = int((np.diff(h["t"]) != 1).sum())
        print(f"{n}: {len(h['load'])//24} days {h['start']}..{h['end']} gaps {g} mean {h['load'].mean():.3f} kW max {h['load'].max():.2f} "
              f"deferrable kWh/day {h['defer'].sum(0)/(len(h['load'])/24)} top {h['top']} T {h['tout'].mean():.1f} | {h['deferrable']}")
