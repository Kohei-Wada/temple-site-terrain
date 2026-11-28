import warnings

import elapid
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .features import FEATS, is_major_road, place_points, ways

SETS = {
    "elev_only": ["elev"],
    "terrain": FEATS,
    "relative": ["slope", "tpi200", "tpi1000", "d_river"],
}


def maxent():
    return elapid.MaxentModel(feature_types=["linear", "quadratic", "hinge"], beta_multiplier=2.0, random_state=0)


def cols(fs):
    return [FEATS.index(f) for f in fs]


def boyce(pred_pres, pred_bg, nwin=100, width=0.1):
    """Continuous Boyce index (Hirzel et al. 2006)."""
    lo, hi = pred_bg.min(), pred_bg.max()
    w = (hi - lo) * width
    mids, fs = [], []
    for s in np.linspace(lo, hi - w, nwin):
        p = ((pred_pres >= s) & (pred_pres <= s + w)).mean()
        e = ((pred_bg >= s) & (pred_bg <= s + w)).mean()
        if e > 0:
            mids.append(s + w / 2)
            fs.append(p / e)
    fs = np.array(fs)
    keep = np.r_[True, np.diff(fs) != 0]
    return spearmanr(np.array(mids)[keep], fs[keep]).statistic


def samples(G, pres, nbg=10000, seed=42):
    """One presence per domain cell; random background cells from the domain."""
    rng = np.random.default_rng(seed)
    pr = np.array([G.ll2rc(p["lat"], p["lon"]) for p in pres]).reshape(-1, 2)
    ok = (pr[:, 0] >= 0) & (pr[:, 0] < G.shape[0]) & (pr[:, 1] >= 0) & (pr[:, 1] < G.shape[1])
    ok[ok] = G.domain[pr[ok, 0], pr[ok, 1]]
    pres = [p for p, o in zip(pres, ok) if o]
    pr = pr[ok]
    _, ui = np.unique(pr[:, 0] * G.shape[1] + pr[:, 1], return_index=True)
    ui = np.sort(ui)
    pres = [pres[i] for i in ui]
    pr = pr[ui]
    dr, dc = np.nonzero(G.domain)
    j = rng.choice(len(dr), min(nbg, len(dr)), replace=False)
    return pres, pr, np.c_[dr[j], dc[j]]


def block_cv(G, X, y, RC, blocks_km=(2, 5), repeats=3, k=5):
    """Spatial block CV: square blocks assigned at random to k folds, `repeats` different assignments."""
    rows = []
    for km in blocks_km:
        bs = km * 1000 / G.cell
        bid = (RC[:, 0] // bs).astype(int) * 100000 + (RC[:, 1] // bs).astype(int)
        ub = np.unique(bid)
        for rep in range(repeats):
            fo = dict(zip(ub, np.random.default_rng(100 + rep).integers(0, k, len(ub))))
            f = np.array([fo[b] for b in bid])
            for fi in range(k):
                te = f == fi
                if y[te].sum() < 5 or (y[~te] == 1).sum() < 5 or (y[te] == 0).sum() < 5:
                    continue
                for s, fs in SETS.items():
                    m = maxent()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m.fit(X[~te][:, cols(fs)], y[~te])
                        p = m.predict(X[te][:, cols(fs)])
                    rows.append(dict(block_km=km, rep=rep, fold=fi, set=s, n_pres_test=int(y[te].sum()),
                                     auc=roc_auc_score(y[te], p), boyce=boyce(p[y[te] == 1], p[y[te] == 0])))
            print(f"cv {km} km blocks, repeat {rep + 1}/{repeats}", flush=True)
    return pd.DataFrame(rows)


def score_domain(G, m, chunk=200000):
    """cloglog score for display; ranks from the raw output, which does not saturate near 1."""
    rr, cc = np.nonzero(G.domain)
    Xd = G.stack(np.c_[rr, cc])
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in ["cloglog", "raw"]:
            m.transform = t
            out[t] = np.concatenate([m.predict(Xd[i:i + chunk]) for i in range(0, len(Xd), chunk)])
    m.transform = "cloglog"
    score = np.full(G.shape, np.nan)
    raw = np.full(G.shape, np.nan)
    pct = np.full(G.shape, np.nan)
    score[rr, cc] = out["cloglog"]
    raw[rr, cc] = out["raw"]
    pct[rr, cc] = pd.Series(out["raw"]).rank(pct=True).to_numpy()
    return score, raw, pct


def candidates(G, osm, score, raw, pct, n, min_dist, sep, road_buffer):
    """Top-scoring domain cells with no place of worship (any religion) within min_dist m,
    not within road_buffer m of a major road/rail (embankments inflate TPI), at least sep m apart."""
    allpow = [G.ll2rc(lat, lon) for _, _, lat, lon in place_points(osm)]
    powt = cKDTree(np.array(allpow, float).reshape(-1, 2) * G.cell) if allpow else None
    road = G.rasterize(ways(osm, is_major_road))
    it = max(1, round(road_buffer / G.cell))
    road = ndi.binary_dilation(road, iterations=it) if road.any() else road
    rr, cc = np.nonzero(G.domain & ~road)
    order = np.argsort(-raw[rr, cc], kind="stable")
    picked, rows = [], []
    for i in order:
        p = np.array([rr[i], cc[i]]) * G.cell
        d_pow = powt.query(p)[0] if powt is not None else np.inf
        if d_pow < min_dist:
            continue
        if picked and np.min(np.hypot(*(np.array(picked) - p).T)) < sep:
            continue
        picked.append(p)
        r, c = rr[i], cc[i]
        lat, lon = G.rc2ll(r, c)
        rows.append(dict(rank=len(rows) + 1, lat=round(float(lat), 5), lon=round(float(lon), 5),
                         score=round(float(score[r, c]), 4), raw=float(f"{raw[r, c]:.4g}"), pct=round(float(pct[r, c]), 5),
                         d_pow_m=int(d_pow) if np.isfinite(d_pow) else None,
                         **{f: round(float(G[f][r, c]), 2) for f in FEATS}))
        if len(rows) == n:
            break
    return pd.DataFrame(rows)
