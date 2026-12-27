"""Read the NILMTK .h5 archives of REDD and UK-DALE and the REFIT csv files; save hourly means.
Metadata pickles are opened with an unpickler that refuses every class, so no code in the file can run."""
import hdf5plugin, h5py, io, os, pickle, sys
import numpy as np, pandas as pd

class Plain(pickle.Unpickler):
    def find_class(self, m, n): raise pickle.UnpicklingError(f"refused {m}.{n}")
def meta(a):
    b = a if isinstance(a, bytes) else bytes(a) if not isinstance(a, str) else a.encode("latin1")
    return Plain(io.BytesIO(b), encoding="latin1").load()

def hourly(t_ns, w):
    s = pd.Series(w, pd.to_datetime(t_ns, utc=True))
    s = s[~s.index.duplicated()].sort_index()
    g = s.resample("1h"); m = g.mean(); m[g.count() == 0] = np.nan
    return m

def h5(path, out, tag):
    f = h5py.File(path, "r")
    for b in f:
        if "elec" not in f[b]: continue
        md = meta(f[b].attrs["metadata"]); names = {}
        for a in md["appliances"]:
            for m in a.get("meters", []): names[m] = names.get(m, "") + "/" + str(a.get("original_name") or a["type"]) + "|" + str(a["type"])
        cols, site = {}, []
        for m, info in md["elec_meters"].items():
            k = f"meter{m}"
            if k not in f[b]["elec"]: continue
            t = f[b]["elec"][k]["table"][()] if "table" in f[b]["elec"][k] else None
            if t is None or len(t) == 0: continue
            v = [n for n in t.dtype.names if n != "index"]
            lab = [(n, meta(f[b]["elec"][k]["table"].attrs[n + "_kind"])) for n in v]
            pick = None
            for want in ("active", "apparent"):
                for n, L in lab:
                    for j, q in enumerate(L):
                        q = q if isinstance(q, (tuple, list)) else ("power", q)
                        if q[-1] == want and pick is None: pick = (n, j, want)
            x = t[pick[0]]; x = x[:, pick[1]] if x.ndim > 1 else x
            c = ("SITE" if info.get("site_meter") else "") + f"{m}:{names.get(m,'?')}:{pick[2]}"
            cols[c] = hourly(t["index"], x.astype("f8")); site.append(bool(info.get("site_meter")))
        df = pd.DataFrame(cols); df.to_pickle(f"{out}/{tag}_{b}.pkl"); print(tag, b, df.shape, df.index[0], df.index[-1], list(df.columns), flush=True)

def refit(path, out):
    d = pd.read_csv(path); n = os.path.basename(path)[11:-4]
    frac = (d.Issues == 1).mean(); d = d[d.Issues == 0]; t = d.Unix.values * 10 ** 9
    df = pd.DataFrame({c: hourly(t, d[c].values.astype("f8")) for c in d if c.startswith(("Agg", "Appl"))})
    df.to_pickle(f"{out}/refit_{n}.pkl"); print("refit", n, df.shape, df.index[0], df.index[-1], "issue rows", round(frac, 4), flush=True)

if __name__ == "__main__":
    kind, path, out = sys.argv[1:4]
    refit(path, out) if kind == "refit" else h5(path, out, kind)
