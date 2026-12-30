"""Parametric wind field and country-event exposure.

Rotational wind: Holland (2008) profile scaled to best-track maximum wind net of
translation; translation added as a vector and damped by min(1, Rmax/r).
Half-hourly steps, points within 5 degrees of the centre.  For each storm and
economy the script stores population-weighted exposure and the time of peak
exposure in UTC and in local solar time (UTC + longitude/15 h).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402

OUT = RAW / "derived"
KT = 0.514444
VT, VH = 25.7, 74.7          # damage threshold and half-damage wind, m/s
REACH = 5.0                  # degrees
G = {}


def init():
    P = pd.read_pickle(OUT / "points.pkl")
    P = P[P.lat.abs() < 60].reset_index(drop=True)
    iso = np.array(sorted(P.iso3.unique()))
    G["iso"] = iso
    G["lat"] = P.lat.to_numpy("f4"); G["lon"] = P.lon.to_numpy("f4"); G["w"] = P.w.to_numpy("f8")
    G["ci"] = np.searchsorted(iso, P.iso3.to_numpy())
    b = (np.floor(P.lat).astype(int) + 90) * 360 + (np.floor(P.lon).astype(int) + 180) % 360
    o = np.argsort(b.to_numpy(), kind="stable"); G["order"] = o
    ub, st = np.unique(b.to_numpy()[o], return_index=True)
    G["bins"] = dict(zip(ub.tolist(), zip(st.tolist(), np.append(st[1:], len(o)).tolist())))


def candidates(lat, lon):
    r = int(REACH) + 1; keys = set()
    for a, o in {(int(np.floor(x)), int(np.floor(y))) for x, y in zip(lat, lon)}:
        ro = int(np.ceil(REACH / max(np.cos(np.radians(min(abs(a) + 1, 75))), .2))) + 1
        for i in range(a - r, a + r + 1):
            if -90 <= i < 90:
                for j in range(o - ro, o + ro + 1):
                    keys.add((i + 90) * 360 + (j + 180) % 360)
    b = G["bins"]
    ix = [np.arange(*b[k]) for k in keys if k in b]
    return G["order"][np.concatenate(ix)] if ix else np.empty(0, int)


def storm(args):
    sid, name, season, basin, nat, T, lat, lon, v, p, rmw = args
    if np.nanmax(v) < 34 or len(T) < 2:
        return []
    lon = np.degrees(np.unwrap(np.radians(lon)))
    c = candidates(lat, (lon + 180) % 360 - 180)
    if not len(c):
        return []
    h = (T - T[0]) / 3600.0
    s = np.arange(0, h[-1] + 1e-9, 0.5)
    f = lambda x: np.interp(s, h, x)
    la, lo, V, P, R = f(lat), f(lon), f(v) * KT, f(p), f(rmw) * 1.852
    dt = np.gradient(s) * 3600
    ux = np.gradient(lo) * 111.32e3 * np.cos(np.radians(la)) / dt; uy = np.gradient(la) * 111.32e3 / dt
    k = np.ones(7) / 7                       # smooth reported positions over 3 hours
    if len(s) > 9:
        ux = np.convolve(np.pad(ux, 3, "edge"), k, "valid"); uy = np.convolve(np.pad(uy, 3, "edge"), k, "valid")
    vt = np.hypot(ux, uy); sc = np.minimum(1, np.minimum(25, .8 * V) / np.maximum(vt, .1)); ux, uy, vt = ux * sc, uy * sc, vt * sc
    dp = np.clip(1012 - P, 5, 140); dpdt = np.gradient(P) / .5
    x = .6 * (1 - dp / 215)
    B = np.clip(-4.4e-5 * dp ** 2 + .01 * dp + .03 * np.clip(dpdt, -10, 10) - .014 * np.abs(la) + .15 * vt ** x + 1, 1, 2.5)
    c = c[np.argsort(G["lat"][c], kind="stable")]     # latitude order allows slicing
    clat, clon = G["lat"][c], G["lon"][c]
    vmax = np.zeros(len(c), "f4"); ncy = len(G["iso"]); inst = np.zeros((len(s), ncy)); w, ci = G["w"][c], G["ci"][c]
    # radius beyond which the profile cannot reach 34 kt, by step
    rg = np.arange(5, REACH * 111.32 + 5, 5.0)
    qg = (R[:, None] / rg) ** B[:, None]
    vg = np.maximum(V - vt, 0)[:, None] * np.sqrt(qg * np.exp(1 - qg)) + np.minimum(1, R[:, None] / rg) * vt[:, None]
    ok = vg >= 34 * KT
    rad = np.where(ok.any(1), rg[len(rg) - 1 - np.argmax(ok[:, ::-1], 1)] + 5, 0)
    tropical = np.interp(s, h, (np.asarray(nat) != "ET").astype(float)) > .5
    keep = (V >= 34 * KT) & (rad > 0) & tropical
    for i in np.flatnonzero(keep):
        a0, a1 = np.searchsorted(clat, [la[i] - rad[i] / 111.32, la[i] + rad[i] / 111.32])
        if a1 <= a0:
            continue
        dl = (clon[a0:a1] - lo[i] + 180) % 360 - 180
        dy = (clat[a0:a1] - la[i]) * 111.32
        dx = dl * 111.32 * np.cos(np.radians((clat[a0:a1] + la[i]) / 2))
        jj = np.flatnonzero(np.abs(dx) < rad[i])
        if not len(jj):
            continue
        X, Y = dx[jj], dy[jj]; j = jj + a0
        r = np.maximum(np.hypot(X, Y), .5); q = (R[i] / r) ** B[i]
        vr = max(V[i] - vt[i], 0) * np.sqrt(q * np.exp(1 - q)); a = np.minimum(1, R[i] / r); sg = 1 if la[i] >= 0 else -1
        W = np.hypot(vr * -sg * Y / r + a * ux[i], vr * sg * X / r + a * uy[i])
        W[W < 34 * KT] = 0
        vmax[j] = np.maximum(vmax[j], W)
        inst[i] = np.bincount(ci[j], w[j] * W ** 3, ncy)
    hit = vmax > 0
    if not hit.any():
        return []
    u = np.maximum(vmax - VT, 0) / (VH - VT); D = u ** 3 / (1 + u ** 3)
    out = []
    for q in np.unique(ci[hit]):
        z = ci == q; zz = z & hit; ip = int(np.argmax(inst[:, q])); wz, vz = w[zz], vmax[zz]
        sh = inst[:, q].sum()
        clo = float(np.average(clon[zz], weights=wz + 1e-12)) if wz.sum() > 0 else float(clon[zz].mean())
        out.append((sid, name, season, basin, G["iso"][q], T[0] + s[ip] * 3600, clo, float((wz * D[zz]).sum()), float(wz.sum()),
                    float(wz[vz >= 64 * KT].sum()), float(wz[vz >= 96 * KT].sum()), float((wz * vz).sum()), float(vz.max() / KT), int(zz.sum()),
                    T[0] + s[np.flatnonzero(inst[:, q])[0]] * 3600 if sh > 0 else np.nan, T[0] + s[np.flatnonzero(inst[:, q])[-1]] * 3600 if sh > 0 else np.nan))
    return out


COLS = "sid name season basin iso3 t_peak lon_exp D P34 P64 P96 Vbar vmax_kt cells t_first t_last".split()


def main():
    t0 = time.time(); t = pd.read_pickle(OUT / "tracks.pkl")
    t["ts"] = (t.time - pd.Timestamp("1970-01-01")).dt.total_seconds()
    if not (t.v > 0).all():
        raise ValueError("non-positive wind in tracks")
    jobs = [(s, d["name"].iloc[0], int(d.season.iloc[0]), d.basin.iloc[0], d.nature.to_numpy(str), *(d[c].to_numpy(float) for c in ("ts", "lat", "lon", "v", "p", "rmw")))
            for s, d in t.groupby("sid", sort=False)]
    n = max(2, min(12, (os.cpu_count() or 4) - 2)); print("storms", len(jobs), "workers", n, f"load {time.time()-t0:.0f}s", flush=True)
    with ProcessPoolExecutor(n, initializer=init) as ex:
        ev = pd.DataFrame([r for x in ex.map(storm, jobs, chunksize=12) for r in x], columns=COLS)
    for c in ("t_peak", "t_first", "t_last"):
        ev[c] = pd.to_datetime(ev[c], unit="s")
    ev["t_local"] = ev.t_peak + pd.to_timedelta(ev.lon_exp / 15, unit="h")
    ev = ev.sort_values(["t_peak", "iso3"], ignore_index=True); ev.to_pickle(OUT / "events.pkl")
    print("country-events", len(ev), "economies", ev.iso3.nunique(), "with P64>0:", int((ev.P64 > 0).sum()), f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
