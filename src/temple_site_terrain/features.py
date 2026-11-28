import math
import re
import warnings

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .fetch import tile_path
from .tiles import B, Z, Frame, tiles, tx, ty

FEATS = ["elev", "slope", "tpi200", "tpi1000", "d_river", "d_coast"]
SRC_5A, SRC_5B, SRC_10, SRC_WATER = 1, 2, 3, 4


def decode(p):
    a = np.asarray(Image.open(p).convert("RGBA")).astype(np.int64)
    h = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
    h = np.where(h >= 2**23, h - 2**24, h).astype(np.float32) * 0.01
    return np.where((h == -83886.08) | (a[..., 3] == 0), np.nan, h)


def mosaic(bbox, cache):
    T = tiles(bbox)
    xs = sorted({x for x, _ in T})
    ys = sorted({y for _, y in T})
    X0, Y0 = xs[0], ys[0]
    out = np.full((len(ys) * 256, len(xs) * 256), np.nan, np.float32)
    src = np.zeros(out.shape, np.uint8)
    for x, y in T:
        sl = np.s_[(y - Y0) * 256:(y - Y0 + 1) * 256, (x - X0) * 256:(x - X0 + 1) * 256]
        have_5m = False
        for code, p in [
            (SRC_5A, tile_path(cache, "dem5a_png", Z, x, y)),
            (SRC_5B, tile_path(cache, "dem5b_png", Z, x, y)),
            (SRC_10, tile_path(cache, "dem_png", Z - 1, x // 2, y // 2)),
        ]:
            if not p.exists():
                continue
            h = decode(p)
            have_5m |= code != SRC_10
            if code == SRC_10:
                # 10 m fill inside a 5 m tile's nodata is mostly water surface
                code = SRC_WATER if have_5m else SRC_10
                h = h[(y % 2) * 128:(y % 2 + 1) * 128, (x % 2) * 128:(x % 2 + 1) * 128].repeat(2, 0).repeat(2, 1)
            o, s = out[sl], src[sl]
            m = np.isnan(o) & np.isfinite(h)
            o[m] = h[m]
            s[m] = code
    return out, src, X0, Y0


def block(a, how):
    ny, nx = a.shape[0] // B, a.shape[1] // B
    a = a[:ny * B, :nx * B].reshape(ny, B, nx, B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=(1, 3)) if how == "mean" else np.nanmax(a, axis=(1, 3))


def nanmean_filter(a, size):
    v = np.isfinite(a)
    s = ndi.uniform_filter(np.where(v, a, 0).astype(np.float64), size, mode="constant")
    n = ndi.uniform_filter(v.astype(np.float64), size, mode="constant")
    with np.errstate(all="ignore"):
        return (s / n).astype(np.float32)


def odd(n):
    return int(2 * round((n - 1) / 2) + 1)


def ways(osm, pred):
    return [e for e in osm["elements"] if e.get("type") == "way" and "geometry" in e and pred(e.get("tags", {}))]


def is_river(t):
    return t.get("waterway") == "river"


def is_coast(t):
    return t.get("natural") == "coastline"


def is_major_road(t):
    return "highway" in t or "railway" in t


def line_points(ws, lat0, step=10.0):
    """Densify way geometries to <= step m, in local metres (x east, y north)."""
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110574
    pts = []
    for e in ws:
        g = np.array([(q["lon"] * kx, q["lat"] * ky) for q in e["geometry"] if q])
        if len(g) < 2:
            continue
        for a, b in zip(g[:-1], g[1:]):
            n = max(1, int(np.hypot(*(b - a)) // step) + 1)
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts.append(a + t * (b - a))
        pts.append(g[-1:])
    return np.vstack(pts) if pts else np.empty((0, 2))


def place_points(osm):
    for e in osm["elements"]:
        t = e.get("tags", {})
        if t.get("amenity") != "place_of_worship":
            continue
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is not None:
            yield e, t, lat, lon


def presence(osm, bbox):
    """Shinto/Buddhist places of worship inside bbox; new religions with 教会/宗 in the name are dropped."""
    S, W, N, E = bbox
    out, n_drop = [], 0
    for e, t, lat, lon in place_points(osm):
        if not (S <= lat <= N and W <= lon <= E):
            continue
        name = t.get("name", "")
        if t.get("religion") not in ("shinto", "buddhist") or re.search("教会|宗", name):
            n_drop += 1
            continue
        out.append(dict(name=name, religion=t["religion"], lat=lat, lon=lon, osm=f"{e['type']}/{e['id']}"))
    return out, n_drop


class Grid(Frame):
    def __init__(self, X0, Y0, cell, layers, elev_max):
        super().__init__(X0, Y0, cell)
        self.layers = layers
        self.shape = layers["elev"].shape
        self.domain = layers["land"] & (layers["elev"] <= elev_max) & np.isfinite(layers["tpi1000"]) & ~layers["water"]

    def __getitem__(self, k):
        return self.layers[k]

    def stack(self, rc):
        return np.column_stack([self.layers[f][rc[:, 0], rc[:, 1]] for f in FEATS]).astype(float)

    def rasterize(self, ws):
        im = Image.new("L", (self.shape[1], self.shape[0]), 0)
        dr = ImageDraw.Draw(im)
        for e in ws:
            pts = [((tx(g["lon"]) - self.X0) * 256 / B, (ty(g["lat"]) - self.Y0) * 256 / B) for g in e["geometry"] if g]
            if len(pts) > 1:
                dr.line(pts, fill=1, width=1)
        return np.asarray(im) > 0


def build(bbox, osm, cache, elev_max):
    S, W, N, E = bbox
    raw, src, X0, Y0 = mosaic(bbox, cache)
    dem = block(raw, "mean")
    water = block((src == SRC_WATER).astype(np.float32), "mean") > 0.5
    src[src == SRC_WATER] = SRC_10
    srcb = block(src.astype(np.float32), "max").astype(np.uint8)
    lat0 = (S + N) / 2
    cell = 40075016.686 / 2**Z / 256 * math.cos(math.radians(lat0)) * B
    land = np.isfinite(dem)
    idx = ndi.distance_transform_edt(~land, return_distances=False, return_indices=True)
    gy, gx = np.gradient(dem[tuple(idx)], cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    # partial 5A/5B coverage (common in Hokkaido) also yields 10 m fill on hills: keep only flat patches as water
    lab, n = ndi.label(water)
    if n:
        med = ndi.median(slope, lab, np.arange(1, n + 1))
        water = np.r_[False, np.asarray(med) < 1.0][lab]
    w200, w1000 = odd(200 / cell), odd(1000 / cell)
    layers = dict(elev=dem, slope=slope, tpi200=dem - nanmean_filter(dem, w200),
                  tpi1000=dem - nanmean_filter(dem, w1000), water=water, src=srcb)
    fr = Frame(X0, Y0, cell)
    rr, cc = np.mgrid[0:dem.shape[0], 0:dem.shape[1]]
    lat, lon = fr.rc2ll(rr.ravel(), cc.ravel())
    P = np.c_[lon * 111320 * math.cos(math.radians(lat0)), lat * 110574]
    for name, pred in [("river", is_river), ("coast", is_coast)]:
        L = line_points(ways(osm, pred), lat0)
        d = cKDTree(L).query(P, workers=-1)[0] if len(L) else np.full(len(P), np.inf)
        layers["d_" + name] = d.reshape(dem.shape).astype(np.float32)
    if not np.isfinite(layers["d_coast"]).all():
        layers["d_coast"] = np.full(dem.shape, 1e6, np.float32)  # no coastline within the margin: constant
    inb = np.zeros(dem.shape, bool)
    r0, c0 = fr.ll2rc(N, W)
    r1, c1 = fr.ll2rc(S, E)
    inb[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1] = True
    layers["land"] = land & inb
    return Grid(X0, Y0, cell, layers, elev_max)
