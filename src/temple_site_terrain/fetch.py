import json
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from .tiles import Z, tiles

UA = {"User-Agent": "temple-site-terrain/0.1 (+https://github.com/Kohei-Wada/temple-site-terrain)"}
OVERPASS = "https://overpass-api.de/api/interpreter"
GSI = "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.png"
COAST_MARGIN = 0.6


class Throttle:
    def __init__(self, rate):
        self.interval = 1.0 / rate
        self.last = 0.0
        self.count = 0

    def wait(self):
        dt = self.last + self.interval - time.monotonic()
        if dt > 0:
            time.sleep(dt)
        self.last = time.monotonic()
        self.count += 1


def bbox_key(bbox):
    return "_".join(f"{v:.4f}" for v in bbox)


def fetch_osm(bbox, cache):
    """One Overpass query: places of worship, rivers and major roads/rail in bbox; coastline in a wider box."""
    path = Path(cache) / "osm" / f"{bbox_key(bbox)}.json"
    if path.exists():
        return json.loads(path.read_text())
    S, W, N, E = bbox
    b = f"{S},{W},{N},{E}"
    m = COAST_MARGIN
    bb = f"{S - m},{W - m},{N + m},{E + m}"
    q = (
        f'[out:json][timeout:600];nwr["amenity"="place_of_worship"]({b});out center tags;'
        f'way["waterway"="river"]({b});out geom tags;'
        f'(way["highway"~"^(motorway|trunk|primary|secondary|motorway_link|trunk_link)$"]({b});'
        f'way["railway"~"^(rail|light_rail)$"]({b}););out geom tags;'
        f'way["natural"="coastline"]({bb});out geom tags;'
    )
    for attempt in range(4):
        r = requests.post(OVERPASS, data={"data": q}, headers=UA, timeout=700)
        if r.status_code in (429, 502, 503, 504) and attempt < 3:
            print(f"overpass {r.status_code}, retrying in {60 * (attempt + 1)} s", flush=True)
            time.sleep(60 * (attempt + 1))
            continue
        r.raise_for_status()
        break
    d = r.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))
    return d


def tile_path(cache, layer, z, x, y):
    return Path(cache) / "gsi" / layer / str(z) / str(x) / f"{y}.png"


def has_nodata(p):
    a = np.asarray(Image.open(p).convert("RGBA"))
    return bool((((a[..., 0] == 128) & (a[..., 1] == 0) & (a[..., 2] == 0)) | (a[..., 3] == 0)).any())


def fetch_dem(bbox, cache, rate):
    """Per z15 tile: DEM5A, then DEM5B where 5A is missing or has nodata, then the DEM10B z14 parent."""
    sess = requests.Session()
    th = Throttle(rate)
    errors = 0

    def get(layer, z, x, y):
        nonlocal errors
        p = tile_path(cache, layer, z, x, y)
        miss = p.with_suffix(".404")
        if p.exists():
            return p
        if miss.exists():
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(5):
            th.wait()
            try:
                r = sess.get(GSI.format(layer=layer, z=z, x=x, y=y), headers=UA, timeout=30)
            except requests.RequestException:
                time.sleep(10)
                continue
            if r.status_code == 200:
                p.write_bytes(r.content)
                return p
            if r.status_code == 404:
                miss.touch()
                return None
            time.sleep(10)
        errors += 1
        print("tile error", layer, z, x, y, flush=True)
        return None

    T = tiles(bbox)
    t0 = time.monotonic()
    for i, (x, y) in enumerate(T):
        p = get("dem5a_png", Z, x, y)
        if p is None or has_nodata(p):
            q = get("dem5b_png", Z, x, y)
            if q is None or has_nodata(q):
                get("dem_png", Z - 1, x // 2, y // 2)
        if i % 200 == 0 or i == len(T) - 1:
            el = time.monotonic() - t0
            print(f"dem tiles {i + 1}/{len(T)}  requests {th.count}  {th.count / max(el, 1e-9):.2f} req/s", flush=True)
    return dict(tiles=len(T), requests=th.count, errors=errors)
