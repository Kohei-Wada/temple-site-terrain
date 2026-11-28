# temple-site-terrain

Learns where Shinto shrines and Buddhist temples sit from terrain alone, for any bounding box in Japan,
and lists high-scoring places that have no shrine or temple today.

For a bbox it:

1. fetches places of worship, rivers, major roads/rail and coastline from OpenStreetMap (one Overpass query),
2. fetches GSI elevation tiles (DEM5A, falling back to DEM5B, then DEM10B) at z15,
3. builds a ~20 m grid of terrain features,
4. fits a MaxEnt model (presence vs. random background) and scores it with spatial block cross-validation,
5. scores every cell and picks candidate sites: high score, no place of worship nearby.

## Run

Needs [uv](https://docs.astral.sh/uv/). Python and dependencies are installed on first run.

```sh
git clone https://github.com/Kohei-Wada/temple-site-terrain
cd temple-site-terrain
uv run temple-site-terrain --preset hokusei
uv run temple-site-terrain --bbox 34.70,136.40,35.00,136.70 --name my-area   # S,W,N,E
```

Presets (the regions studied so far):

| preset | bbox (S, W, N, E) | area |
|---|---|---|
| `hokusei` | 34.70, 136.40, 35.00, 136.70 | coastal plain and terraces of northern Mie (Yokkaichi–Suzuka–Tsu) |
| `kanto` | 35.76, 139.62, 35.84, 139.84 | northern edge of the Musashino upland and the Arakawa lowland |
| `nara` | 34.50, 135.72, 34.70, 135.86 | floor of the Nara basin |
| `echigo` | 37.55, 138.80, 37.85, 139.10 | natural-levee belt of the Echigo plain |
| `ishikari` | 42.95, 141.25, 43.35, 141.90 | Sapporo–Ebetsu–Iwamizawa (settled from the 1870s) |

The first run of `hokusei` from an empty cache took 13 minutes (about 2,000 tile requests at 3/s, then 1.5 minutes
of modelling). Later runs reuse the cache.

Options worth knowing (`--help` lists all):

- `--cache-dir` (default `./cache`): downloaded tiles and OSM data. Safe to delete.
- `--out-dir` (default `./out`): results go to `<out-dir>/<name>/`.
- `--rate` (default and maximum 3): GSI tile requests per second. Please don't patch it higher.
- `--max-tiles` (default 4000): bboxes needing more z15 tiles are refused. A tile takes up to 3 requests.
- `--elev-max` (default 150 m): cells above this are left out, so mountains don't make the lowland trivially "good".
- `--candidates`, `--min-dist`, `--separation`, `--road-buffer`: candidate selection (below).
- `--no-cv`: skip cross-validation when you only want the map and candidates.

### NixOS

`elapid` depends on `rasterio`, whose wheel expects `libexpat.so.1` from the system. Ordinary Linux,
macOS and Windows have it. On NixOS, add `expat` to `programs.nix-ld.libraries`, or for one shell:

```sh
export LD_LIBRARY_PATH=$(nix build --no-link --print-out-paths nixpkgs#expat.out)/lib
```

## Outputs

In `out/<name>/`:

| file | contents |
|---|---|
| `cv_summary.csv` | mean AUC, its SD and mean continuous Boyce index per block size and feature set |
| `cv_folds.csv` | the same per fold |
| `score_map.png` | score percentile over hillshade, OSM shrines/temples (red), numbered candidates (white) |
| `candidates.csv` | candidate cells, best first |
| `presence.csv` | the shrines/temples used for training, with their features and score percentile |
| `summary.json` | counts, DEM sources, CV results, wall time |

**Domain.** Cells inside the bbox, on land, at or below `--elev-max`, and not water surface.
**Presence.** OSM `amenity=place_of_worship` with `religion=shinto` or `buddhist` (names containing 教会 or 宗 are
dropped as new religions), at most one per cell. **Background.** 10,000 random domain cells.

**Features** (cell = 5×5 z15 pixels, 17–20 m):

| feature | meaning |
|---|---|
| `elev` | elevation (m) |
| `slope` | slope (degrees) |
| `tpi200` | elevation minus the mean over a ~200 m window: is this spot a little higher than its surroundings? |
| `tpi1000` | the same over ~1 km: on a terrace or in a valley? |
| `d_river` | distance to the nearest OSM `waterway=river` (m) |
| `d_coast` | distance to the nearest OSM coastline (m) |

**Cross-validation.** The domain is cut into square blocks (2 km and 5 km), blocks are assigned at random to 5 folds,
and this is repeated with 3 assignments (15 folds). Blocks keep neighbouring shrines out of each other's test sets.
Three feature sets are compared: `elev_only` (baseline), `terrain` (all six) and `relative` (`slope`, `tpi200`,
`tpi1000`, `d_river`: no absolute elevation or coast distance, which mostly encode "where in this bbox").
AUC 0.5 is chance. The Boyce index is near 1 when higher scores really hold more shrines/temples.

**Score and candidates.** The `terrain` model is refit on all data. `score` is MaxEnt's cloglog output, which
saturates near 1 at the top, so ranking uses the `raw` output; `pct` is the cell's percentile within the domain.
Candidates are the best cells that are at least `--min-dist` (300 m) from any OSM place of worship of any religion,
more than `--road-buffer` (60 m) from motorway–secondary roads and railways (embankments look like small rises),
and at least `--separation` (1.5 km) from each other. `d_pow_m` is the distance to the nearest place of worship.

A candidate is a place whose terrain looks like where shrines and temples stand in this bbox.
It is not evidence that one stood there. Many are shrines that OSM simply hasn't mapped.

## Results so far

From exploratory runs over the five presets with the same pipeline.

**Hokusei.** Terrain beats elevation alone clearly: AUC 0.79 vs 0.70 with 2 km blocks (0.80 vs 0.69 with 5 km).
Shrines and temples favour spots a few metres above their surroundings, at 5–25 m elevation, a few hundred metres
from a river: terrace shoulders and beach ridges. Of the top 20 candidates in the exploratory run, 7 had a
shrine/temple symbol within 300 m on a late-Meiji 1:20,000 map, against 1 of 20 random controls (Fisher p = 0.044);
11 of 20 have a shrine or temple on the current GSI map that OSM lacks.

**Five regions** (5 km blocks):

| region | `terrain` AUC | `elev_only` AUC |
|---|---|---|
| hokusei | 0.80 | 0.69 |
| kanto | 0.61 | 0.49 |
| nara | 0.58 | 0.56 |
| echigo | 0.64 | 0.59 |
| ishikari | 0.67 | 0.60 |

- A strong rule shows up only in Hokusei. Elsewhere the model is weak.
- A small bias toward slightly raised ground exists everywhere: `tpi200` alone gives AUC 0.58–0.70, with
  shrine/temple medians only 0.1–0.4 m above their surroundings.
- The bias is as strong in Ishikari, settled from the Meiji era, as in old regions. So it can't be read as a trace
  of early settlers choosing safe ground; precinct earthworks or buildings in general may explain it.
- Models transfer poorly between regions (mean cross-region AUC 0.56–0.58), and a pooled model with region
  indicators was no better than per-region models. Fit each bbox on its own.

## Limitations

- OSM coverage of shrines and temples is uneven. The model partly learns where mappers have been.
- The 5 m DEM is a ground surface, but road, rail and levee embankments and reclaimed land remain in it. Road and
  rail are excluded from candidates only; reclaimed port land can score high.
- At ~20 m cells a raised spot may be the precinct's own fill or a burial mound, not the land it was built on.
- Shrines and temples of all ages are mixed. Nothing here dates a site.
- Where only DEM10B exists (parts of Hokkaido, some hills), `tpi200` is smoother.
- Small bboxes have too few shrines/temples for block CV; the tool refuses fewer than 20.

## Data and attribution

- Places of worship, rivers, roads, railways and coastline: © OpenStreetMap contributors, available under the
  [Open Database License](https://www.openstreetmap.org/copyright), fetched from the Overpass API
  (overpass-api.de). Candidate and presence tables derived from it fall under the ODbL.
- Elevation: 国土地理院 標高タイル (DEM5A, DEM5B, DEM10B), <https://maps.gsi.go.jp/development/ichiran.html>.
  Outputs of this tool are made by processing them: 「国土地理院の標高タイルを加工して作成」.
  Use follows the [国土地理院コンテンツ利用規約](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html).

GSI tile requests are rate-limited to 3/s, and each bbox needs one Overpass query; both are cached.

## License

MIT for the code. Downloaded data stays under its own terms above.
