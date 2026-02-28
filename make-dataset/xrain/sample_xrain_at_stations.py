#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AMeDAS観測所の緯度経度でXRAIN格子をサンプリングし、1/4/8近傍の平均値を出力する簡易スクリプト。

前提:
- XRAIN: composite_cx の .tar アーカイブ群。
- AMeDAS: 既存の10分CSV (station_name,prec_no,block_no,date,time,datetime,...) を読み、日時に基づき最も近いXRAINフレームを選択する。

注意:
- 投影は暫定の経緯度線形マッピング（geo.py）を使用。
- XRAINの値→mm/h変換は未実装（uint8のまま）。
"""
from __future__ import annotations
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .reader import iter_tar_frames
from .geo import pixel_from_latlon, neighborhood_values


@dataclass
class Station:
    name: str
    prec_no: int
    block_no: int
    lat_deg: int
    lat_min: float
    lon_deg: int
    lon_min: float

    @property
    def lat(self) -> float: return self.lat_deg + self.lat_min / 60.0
    @property
    def lon(self) -> float: return self.lon_deg + self.lon_min / 60.0


def load_stations_from_json(path: Path) -> Dict[Tuple[int,int], Station]:
    import json
    data = json.loads(Path(path).read_text(encoding='utf-8'))['data']
    out: Dict[Tuple[int,int], Station] = {}
    for r in data:
        st = Station(
            name=r['name'], prec_no=int(r['prec_no']), block_no=int(r['block_no']),
            lat_deg=int(r['lat_deg']), lat_min=float(r['lat_min']),
            lon_deg=int(r['lon_deg']), lon_min=float(r['lon_min'])
        )
        out[(st.prec_no, st.block_no)] = st
    return out


def choose_nearest_timestamp(target: datetime, candidates: List[datetime]) -> Optional[datetime]:
    if not candidates:
        return None
    return min(candidates, key=lambda t: abs((t - target).total_seconds()))


def sample_one_tar_for_stations(
    tar_path: Path,
    station_map: Dict[Tuple[int,int], Station],
    neighbors: str = "n1",
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for meta, frame in iter_tar_frames(tar_path, max_samples=200):
        for (pk, st) in station_map.items():
            x, y = pixel_from_latlon(frame, st.lon, st.lat)
            val = neighborhood_values(frame, x, y, mode=neighbors, nodata=128)
            rows.append({
                'timestamp': meta.timestamp.isoformat(),
                'region': meta.region,
                'height': meta.height,
                'width': meta.width,
                'prec_no': st.prec_no,
                'block_no': st.block_no,
                'station_name': st.name,
                'lon': st.lon,
                'lat': st.lat,
                f'xrain_{neighbors}': val,
            })
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Sample XRAIN at AMeDAS station locations')
    ap.add_argument('--stations-json', type=Path, required=True)
    ap.add_argument('--tar', type=Path, required=True, help='XRAIN composite_cx .tar path')
    ap.add_argument('--only-prec', type=int, nargs='*', default=None)
    ap.add_argument('--only-block', type=int, nargs='*', default=None)
    ap.add_argument('--neighbors', choices=['n1','n4','n8'], default='n1')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    stations = load_stations_from_json(args.stations_json)
    if args.only_prec:
        stations = {k:v for k,v in stations.items() if k[0] in set(args.only_prec)}
    if args.only_block:
        stations = {k:v for k,v in stations.items() if k[1] in set(args.only_block)}

    rows = sample_one_tar_for_stations(args.tar, stations, neighbors=args.neighbors)

    # 書き出し
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            'timestamp','region','height','width','prec_no','block_no','station_name','lon','lat',f'xrain_{args.neighbors}'
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == '__main__':
    raise SystemExit(main())
