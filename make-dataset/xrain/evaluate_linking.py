#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AMeDAS(10分)とXRAIN(1分)を最近傍時刻で同期させ、観測所座標でXRAINをn1/n4/n8サンプリングして
誤差(MAE/RMSE)を出力する簡易評価スクリプト（暫定ジオ参照/値変換）。

制約:
- 画素値→mm/h変換は scale/offset の線形で暫定対応（既定は恒等）。
- ジオリファレンスも暫定の経緯度線形マッピング（geo.py）。
"""
from __future__ import annotations
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .geo import pixel_from_latlon, neighborhood_values
from .sample_xrain_at_stations import load_stations_from_json, Station
from .reader import infer_header_and_shape


def list_tar_paths(region_dir: Path) -> List[Path]:
    return sorted(region_dir.glob('data_part_*.tar'))


def list_members_with_ts(tar_path: Path) -> List[Tuple[str, datetime]]:
    import os, re, tarfile
    rx = re.compile(r'-([0-9]{8})-([0-9]{4})-G[0-9]{3}-EL[0-9]{6}\.gz$')
    out: List[Tuple[str, datetime]] = []
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            if not m.name.endswith('.gz'):
                continue
            name = os.path.basename(m.name)
            mo = rx.search(name)
            if not mo:
                continue
            ts = datetime.strptime(mo.group(1) + mo.group(2), '%Y%m%d%H%M')
            out.append((m.name, ts))
    return out


def find_nearest_member(tar_index: Dict[datetime, str], target: datetime) -> Optional[Tuple[datetime, str]]:
    if not tar_index:
        return None
    # 1分刻み想定なので近傍探索は線形でもよいが、ここでは最小差分をとる
    best = None
    best_abs = 10**9
    for ts, name in tar_index.items():
        d = abs(int((ts - target).total_seconds()))
        if d < best_abs:
            best_abs = d
            best = (ts, name)
    return best


def infer_shape_for_tar(tar_path: Path) -> Optional[Tuple[int,int,int]]:
    import tarfile, gzip
    samples: List[bytes] = []
    with tarfile.open(tar_path, 'r') as tf:
        cnt = 0
        for m in tf:
            if not m.name.endswith('.gz'):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            raw = gzip.decompress(f.read())
            samples.append(raw)
            cnt += 1
            if cnt >= 16:
                break
    if not samples:
        return None
    try:
        k, h, w = infer_header_and_shape(samples)
        return (k, h, w)
    except Exception:
        return None


def read_member_frame_with_shape(tar_path: Path, member_name: str, header_len: int, h: int, w: int) -> Optional[np.ndarray]:
    import tarfile, gzip
    with tarfile.open(tar_path, 'r') as tf:
        m = tf.getmember(member_name)
        f = tf.extractfile(m)
        if f is None:
            return None
        raw = gzip.decompress(f.read())
    expected = header_len + (h * w)
    if len(raw) == expected:
        body = raw[header_len:]
    elif len(raw) == (h * w):
        # ヘッダ0仮説
        body = raw
    else:
        return None
    arr = np.frombuffer(body, dtype=np.uint8).reshape((h, w))
    return arr


def find_station_csv(tenmin_dir: Path, st: Station) -> Optional[Path]:
    p = tenmin_dir / f"10min_prec{st.prec_no}_block{st.block_no:04d}.csv"
    return p if p.exists() else None


def parse_amedas_rows(csv_path: Path, start: datetime, end: datetime) -> List[Tuple[datetime, float]]:
    rows: List[Tuple[datetime, float]] = []
    with csv_path.open('r', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            ts = datetime.fromisoformat(row['datetime'])
            if ts < start or ts > end:
                continue
            v = row.get('降水量(mm)')
            try:
                rain = float(v) if v not in (None, '', 'NaN') else float('nan')
            except Exception:
                rain = float('nan')
            rows.append((ts, rain))
    return rows


def evaluate_for_station(
    st: Station,
    tenmin_dir: Path,
    region_dir: Path,
    neighbors: str,
    start: datetime,
    end: datetime,
    nodata: int,
    scale: float,
    offset: float,
) -> Optional[Dict[str, float]]:
    # AMeDAS 10分
    csv_path = find_station_csv(tenmin_dir, st)
    if not csv_path:
        return None
    am_rows = parse_amedas_rows(csv_path, start, end)
    if not am_rows:
        return None

    # regionのtar → index(ts->member_name)
    tar_paths = list_tar_paths(region_dir)
    tar_indices: List[Tuple[Path, Dict[datetime, str]]] = []
    tar_shapes: Dict[Path, Tuple[int,int,int]] = {}
    for t in tar_paths:
        idx = {ts: name for name, ts in list_members_with_ts(t)}
        if not idx:
            continue
        tar_indices.append((t, idx))
        shp = infer_shape_for_tar(t)
        if shp:
            tar_shapes[t] = shp

    errs = []
    n = 0
    last_tar: Optional[Path] = None
    cache_frame: Optional[np.ndarray] = None
    cache_ts: Optional[datetime] = None

    for ts, rain in am_rows:
        if np.isnan(rain):
            continue
        # 最近傍フレームを全tarから探索
        best = None
        best_dt = 10**9
        best_tar = None
        best_name = None
        for t, idx in tar_indices:
            pair = find_nearest_member(idx, ts)
            if not pair:
                continue
            fts, name = pair
            dt = abs(int((fts - ts).total_seconds()))
            if dt < best_dt:
                best_dt = dt
                best = fts
                best_tar = t
                best_name = name
        if best is None or best_tar is None or best_name is None:
            continue

        # フレーム取得（簡易キャッシュ）
        if not (cache_ts == best and last_tar == best_tar):
            shp = tar_shapes.get(best_tar)
            if not shp:
                continue
            k, H, W = shp
            frame = read_member_frame_with_shape(best_tar, best_name, k, H, W)
            if frame is None:
                continue
            cache_frame = frame
            cache_ts = best
            last_tar = best_tar
        img = cache_frame
        if img is None:
            continue

        x, y = pixel_from_latlon(img, st.lon, st.lat)
        val = neighborhood_values(img, x, y, mode=neighbors, nodata=nodata)
        if np.isnan(val):
            continue
        mmh = val * scale + offset
        err = abs(mmh - rain)
        errs.append(err)
        n += 1

    if not errs:
        return None
    errs = np.array(errs, dtype=np.float64)
    mae = float(np.mean(errs))
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    return {'prec_no': st.prec_no, 'block_no': st.block_no, 'station_name': st.name, 'count': n, 'MAE': mae, 'RMSE': rmse}


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Evaluate AMeDAS vs XRAIN linking (MAE/RMSE)')
    ap.add_argument('--stations-json', type=Path, required=True)
    ap.add_argument('--tenmin-dir', type=Path, default=Path('JMA/tenmin_all'))
    ap.add_argument('--region-dir', type=Path, required=True, help='e.g., xrain_data/composite_cx_HOKAIDO')
    ap.add_argument('--only-prec', type=int, nargs='*', default=None)
    ap.add_argument('--only-block', type=int, nargs='*', default=None)
    ap.add_argument('--neighbors', choices=['n1','n4','n8'], default='n1')
    ap.add_argument('--start', type=str, required=True, help='YYYY-MM-DD')
    ap.add_argument('--end', type=str, required=True, help='YYYY-MM-DD')
    ap.add_argument('--nodata', type=int, default=128)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--offset', type=float, default=0.0)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    stations = load_stations_from_json(args.stations_json)
    if args.only_prec:
        stations = {k:v for k,v in stations.items() if k[0] in set(args.only_prec)}
    if args.only_block:
        stations = {k:v for k,v in stations.items() if k[1] in set(args.only_block)}

    start = datetime.strptime(args.start, '%Y-%m-%d')
    end = datetime.strptime(args.end, '%Y-%m-%d') + timedelta(days=1) - timedelta(seconds=1)

    results: List[Dict[str, object]] = []
    for st in stations.values():
        r = evaluate_for_station(st, args.tenmin_dir, args.region_dir, args.neighbors, start, end, args.nodata, args.scale, args.offset)
        if r:
            results.append(r)

    # 書き出し
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['prec_no','block_no','station_name','count','MAE','RMSE'])
        w.writeheader()
        for r in sorted(results, key=lambda x: (x['prec_no'], x['block_no'])):
            w.writerow(r)
    print(f"wrote {len(results)} rows -> {args.out}")


if __name__ == '__main__':
    raise SystemExit(main())
