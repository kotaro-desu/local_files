#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XRAIN グリッドのジオマッピング（暫定）

前提:
- composite_cx の1フレームは (H=3712, W=4757) の格子。
- 暫定として全国の経緯度範囲を [lon_min, lon_max]=[122, 154], [lat_min, lat_max]=[20, 48] と仮定。
- y軸は画像座標と同じで上が北（lat_max）で下が南（lat_min）。

注意: 正式な投影・解像度が判明したら置き換えること。
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Iterable, Optional
import numpy as np


@dataclass
class GeoBounds:
    lon_min: float = 122.0
    lon_max: float = 154.0
    lat_min: float = 20.0
    lat_max: float = 48.0

    def clamp(self, lon: float, lat: float) -> Tuple[float, float]:
        return (min(max(lon, self.lon_min), self.lon_max), min(max(lat, self.lat_min), self.lat_max))


def latlon_to_xy(lon: float, lat: float, width: int, height: int, bounds: GeoBounds = GeoBounds()) -> Tuple[int, int]:
    """緯度経度→画素座標 (x:0..W-1, y:0..H-1)。範囲外は端にクランプ。
    yは上が北。"""
    lon, lat = bounds.clamp(lon, lat)
    x = (lon - bounds.lon_min) / (bounds.lon_max - bounds.lon_min) * (width - 1)
    y = (bounds.lat_max - lat) / (bounds.lat_max - bounds.lat_min) * (height - 1)
    return int(round(x)), int(round(y))


def neighborhood_values(img: np.ndarray, x: int, y: int, mode: str = "n4corners", nodata: Optional[int] = 128) -> float:
    """近傍平均を返す。
    - n4corners: 中心の対角4近傍の平均（左上/右上/左下/右下）。
      座標の周囲4グリッド（最も近い4セル）の平均を採用。
    nodata が指定されれば該当値を平均から除外（全てnodataならNaN）。"""
    H, W = img.shape[:2]
    
    # n4corners: 対角4近傍（左上、右上、左下、右下）
    xs = [x-1, x+1, x-1, x+1]
    ys = [y-1, y-1, y+1, y+1]
    
    vals = []
    for xi, yi in zip(xs, ys):
        if 0 <= xi < W and 0 <= yi < H:
            v = img[yi, xi]
            # NaN は無条件に除外
            try:
                vf = float(v)
            except Exception:
                continue
            if np.isnan(vf):
                continue
            if nodata is not None and vf == float(nodata):
                continue
            vals.append(vf)
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def pixel_from_latlon(img: np.ndarray, lon: float, lat: float, bounds: GeoBounds = GeoBounds()) -> Tuple[int, int]:
    H, W = img.shape[:2]
    return latlon_to_xy(lon, lat, W, H, bounds)
