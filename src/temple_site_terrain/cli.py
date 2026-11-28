import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch
from .features import FEATS, build, presence
from .model import SETS, block_cv, candidates, cols, maxent, samples, score_domain
from .tiles import PRESETS, tiles


def parse_bbox(s):
    v = [float(x) for x in s.split(",")]
    if len(v) != 4 or not (v[0] < v[2] and v[1] < v[3]):
        raise argparse.ArgumentTypeError("bbox must be S,W,N,E with S<N and W<E")
    return tuple(v)


def plot(G, pct, pr, cand, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    hs = LightSource(315, 45).hillshade(np.nan_to_num(G["elev"], nan=0), vert_exag=3, dx=G.cell, dy=G.cell)
    h, w = G.shape
    fig, ax = plt.subplots(figsize=(11, max(4, 11 * h / w)))
    ax.imshow(hs, cmap="gray", alpha=0.6)
    im = ax.imshow(pct, cmap="viridis", alpha=0.65, vmin=0, vmax=1)
    ax.scatter(pr[:, 1], pr[:, 0], s=6, c="red", label=f"OSM shrine/temple used (n={len(pr)})")
    if len(cand):
        rc = np.array([G.ll2rc(a, b) for a, b in zip(cand.lat, cand.lon)])
        ax.scatter(rc[:, 1], rc[:, 0], s=80, facecolors="none", edgecolors="white", linewidths=1.5, label="candidate")
        for (r, c), k in zip(rc, cand["rank"]):
            ax.annotate(str(k), (c, r), color="white", fontsize=7, xytext=(4, 4), textcoords="offset points")
    plt.colorbar(im, ax=ax, shrink=0.6, label="terrain score (percentile within domain)")
    yt = np.linspace(0, h - 1, 7).astype(int)
    xt = np.linspace(0, w - 1, 7).astype(int)
    ax.set_yticks(yt, [f"{v:.3f}" for v in G.rc2ll(yt, 0 * yt)[0]])
    ax.set_xticks(xt, [f"{v:.3f}" for v in G.rc2ll(0 * xt, xt)[1]])
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="temple-site-terrain",
                                 description="Fit a terrain-only MaxEnt model of shrine/temple locations for a bbox in Japan.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preset", choices=sorted(PRESETS), help="named study region")
    g.add_argument("--bbox", type=parse_bbox, help="S,W,N,E in degrees (WGS84)")
    ap.add_argument("--name", help="output name (default: preset name or 'custom')")
    ap.add_argument("--cache-dir", default="cache", help="tile and OSM cache (default: ./cache)")
    ap.add_argument("--out-dir", default="out", help="outputs go to <out-dir>/<name>/ (default: ./out)")
    ap.add_argument("--rate", type=float, default=3.0, help="max GSI tile requests per second (default 3, max 3)")
    ap.add_argument("--max-tiles", type=int, default=4000, help="refuse bboxes with more z15 tiles than this")
    ap.add_argument("--elev-max", type=float, default=150.0, help="drop cells above this elevation in m")
    ap.add_argument("--background", type=int, default=10000, help="number of random background cells")
    ap.add_argument("--candidates", type=int, default=30, help="number of candidates to list")
    ap.add_argument("--min-dist", type=float, default=300.0, help="candidate must be this far (m) from any OSM place of worship")
    ap.add_argument("--separation", type=float, default=1500.0, help="minimum distance (m) between candidates")
    ap.add_argument("--road-buffer", type=float, default=60.0, help="skip cells this close (m) to major roads/rail")
    ap.add_argument("--no-cv", action="store_true", help="skip spatial block cross-validation")
    a = ap.parse_args(argv)

    bbox = PRESETS[a.preset] if a.preset else a.bbox
    name = a.name or a.preset or "custom"
    rate = min(a.rate, 3.0)
    nt = len(tiles(bbox))
    if nt > a.max_tiles:
        sys.exit(f"bbox covers {nt} z15 tiles (> --max-tiles {a.max_tiles}); "
                 f"that is up to ~{2 * nt / rate / 3600:.1f} h of GSI requests. Raise --max-tiles if you mean it.")
    out = Path(a.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"{name}: bbox {bbox}, {nt} z15 tiles", flush=True)

    osm = fetch.fetch_osm(bbox, a.cache_dir)
    dem = fetch.fetch_dem(bbox, a.cache_dir, rate)
    G = build(bbox, osm, a.cache_dir, a.elev_max)
    pres_all, n_drop = presence(osm, bbox)
    pres, pr, br = samples(G, pres_all, a.background)
    if len(pr) < 20:
        sys.exit(f"only {len(pr)} usable shrines/temples in the domain; pick a larger bbox")
    Xp, Xb = G.stack(pr), G.stack(br)
    X = np.vstack([Xp, Xb])
    y = np.r_[np.ones(len(Xp)), np.zeros(len(Xb))]
    dom_km2 = float(G.domain.sum() * G.cell**2 / 1e6)
    print(f"domain {dom_km2:.1f} km2, cell {G.cell:.1f} m, presences {len(pr)} "
          f"(shinto {sum(p['religion'] == 'shinto' for p in pres)}, buddhist {sum(p['religion'] == 'buddhist' for p in pres)}), "
          f"dropped {n_drop} other religions", flush=True)

    summary = dict(name=name, bbox=bbox, z15_tiles=nt, dem=dem, cell_m=round(G.cell, 2), domain_km2=round(dom_km2, 1),
                   n_presence=len(pr), n_dropped_religion=n_drop, n_background=len(br),
                   dem_source_frac={k: round(float((G["src"][G.domain] == c).mean()), 3)
                                    for k, c in [("5a", 1), ("5b", 2), ("10m", 3)]})
    if not a.no_cv:
        cv = block_cv(G, X, y, np.vstack([pr, br]))
        cv.to_csv(out / "cv_folds.csv", index=False)
        s = cv.groupby(["block_km", "set"]).agg(auc=("auc", "mean"), auc_sd=("auc", "std"), boyce=("boyce", "mean"),
                                                folds=("auc", "size")).round(3)
        s.to_csv(out / "cv_summary.csv")
        print(s.to_string(), flush=True)
        summary["cv"] = {f"{km}km": {st: dict(auc=r.auc, auc_sd=r.auc_sd, boyce=r.boyce, folds=int(r.folds))
                                     for (k2, st), r in s.iterrows() if k2 == km} for km in s.index.levels[0]}

    m = maxent()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X[:, cols(SETS["terrain"])], y)
    score, raw, pct = score_domain(G, m)
    P = pd.DataFrame(pres)
    for j, f in enumerate(FEATS):
        P[f] = Xp[:, j].round(2)
    P["pct"] = pct[pr[:, 0], pr[:, 1]].round(4)
    P.sort_values("pct").to_csv(out / "presence.csv", index=False)
    cand = candidates(G, osm, score, raw, pct, a.candidates, a.min_dist, a.separation, a.road_buffer)
    cand.to_csv(out / "candidates.csv", index=False)
    plot(G, pct, pr, cand, out / "score_map.png", f"{name}: terrain score (MaxEnt), OSM shrines/temples, candidates")
    summary["presence_pct_median"] = round(float(np.median(P["pct"])), 3)
    summary["wall_s"] = round(time.monotonic() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(cand.head(10).to_string(index=False))
    print(f"wrote {out}/ in {summary['wall_s']} s")


if __name__ == "__main__":
    main()
