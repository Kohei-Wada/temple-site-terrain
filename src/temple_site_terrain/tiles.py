import math

import numpy as np

Z = 15
B = 5  # z15 pixels aggregated BxB into one cell (~17-20 m)

PRESETS = {
    "hokusei": (34.70, 136.40, 35.00, 136.70),
    "kanto": (35.76, 139.62, 35.84, 139.84),
    "nara": (34.50, 135.72, 34.70, 135.86),
    "echigo": (37.55, 138.80, 37.85, 139.10),
    "ishikari": (42.95, 141.25, 43.35, 141.90),
}


def tx(lon, z=Z):
    return (lon + 180) / 360 * 2**z


def ty(lat, z=Z):
    return (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2**z


def tiles(bbox):
    S, W, N, E = bbox
    return [(x, y) for x in range(int(tx(W)), int(tx(E)) + 1) for y in range(int(ty(N)), int(ty(S)) + 1)]


class Frame:
    """Cell grid anchored at the NW corner of z15 tile (X0, Y0)."""

    def __init__(self, X0, Y0, cell):
        self.X0, self.Y0, self.cell = X0, Y0, cell

    def ll2rc(self, lat, lon):
        return int((ty(lat) - self.Y0) * 256 / B), int((tx(lon) - self.X0) * 256 / B)

    def rc2ll(self, r, c):
        gx = self.X0 + (np.asarray(c) + 0.5) * B / 256
        gy = self.Y0 + (np.asarray(r) + 0.5) * B / 256
        return np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * gy / 2**Z)))), gx / 2**Z * 360 - 180
