#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
全国の全観測所に対して、AMeDAS(10分)とXRAIN(1分)を同期し、n1/n4/n8を同時評価して
観測所ごとの最良戦略（MAE/RMSE）を出力する簡易オーケストレータ。

注意:
- ジオ参照は暫定（xrain.geo）。画素→mm/h変換も暫定（scale/offset）。
- I/Oと展開が支配的なため、GPU/CUDAではなくCPUマルチプロセスで並列化。
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .sample_xrain_at_stations import load_stations_from_json, Station
from .geo import pixel_from_latlon, neighborhood_values
import re, tarfile, gzip

def list_tar_paths(region_dir: Path) -> List[Path]:
    return sorted(Path(region_dir).glob('data_part_*.tar'))

def list_members_with_ts(tar_path: Path) -> List[Tuple[str, datetime]]:
    rx = re.compile(r'-([0-9]{8})-([0-9]{4})-G[0-9]{3}-EL[0-9]{6}\.gz$')
    out: List[Tuple[str, datetime]] = []
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            if not m.name.endswith('.gz'):
                continue
            name = Path(m.name).name
            mo = rx.search(name)
            if not mo:
                continue
            ts = datetime.strptime(mo.group(1) + mo.group(2), '%Y%m%d%H%M')
            out.append((m.name, ts))
    return out

def read_member_frame(tar_path: Path, member_name: str) -> Optional[np.ndarray]:
    # 既知の代表形状にバイアス（3712x4757, header≈4）。ヘッダ0フォールバック。
    H, W, K = 3712, 4757, 4
    with tarfile.open(tar_path, 'r') as tf:
        m = tf.getmember(member_name)
        f = tf.extractfile(m)
        if f is None:
            return None
        raw = gzip.decompress(f.read())
    body = raw[K:]
    if len(body) != H * W:
        if len(raw) == H * W:
            body = raw
        else:
            return None
    return np.frombuffer(body, dtype=np.uint8).reshape((H, W))


def _list_members_sorted(tar_path: Path) -> Tuple[np.ndarray, List[str]]:
    """
    tar内の.gzメンバーを(昇順)時系列で整列して返す。
    戻り値: (ts_epoch_sec:int64配列, member_names:同長リスト)
    """
    pairs = list_members_with_ts(tar_path)
    if not pairs:
        return np.empty((0,), dtype=np.int64), []
    pairs.sort(key=lambda x: x[1])
    ts_arr = np.fromiter((int(ts.timestamp()) for _, ts in pairs), dtype=np.int64, count=len(pairs))
    names = [name for name, _ in pairs]
    return ts_arr, names


# プロセス内キャッシュ: 重い索引構築を各プロセス1回だけにする
_TAR_CACHE: Optional[Dict[str, object]] = None

def _build_tar_cache(region_dirs: List[Path]) -> Dict[str, object]:
    """
    すべてのregion_dirs配下の data_part_*.tar について、
    各tarの(最小ts, 最大ts)と時系列配列(ts_arr, names)を構築。
    戻り値: {
      'entries': [ { 'tar': Path, 'min': int, 'max': int, 'ts': np.ndarray[int64], 'names': List[str] }, ... ] (min昇順),
      'mins': np.ndarray[int64]  # 各entryのminの配列（同順）
    }
    """
    entries: List[Dict[str, object]] = []
    for region_dir in region_dirs:
        for tp in list_tar_paths(Path(region_dir)):
            ts_arr, names = _list_members_sorted(tp)
            if ts_arr.size == 0:
                continue
            entries.append({
                'tar': tp,
                'min': int(ts_arr[0]),
                'max': int(ts_arr[-1]),
                'ts': ts_arr,
                'names': names,
            })
    # minで整列
    entries.sort(key=lambda e: e['min'])
    mins = np.fromiter((e['min'] for e in entries), dtype=np.int64, count=len(entries)) if entries else np.empty((0,), dtype=np.int64)
    return {'entries': entries, 'mins': mins}


def _get_tar_cache(region_dirs: List[Path]) -> Dict[str, object]:
    global _TAR_CACHE
    if _TAR_CACHE is None:
        _TAR_CACHE = _build_tar_cache(region_dirs)
    return _TAR_CACHE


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


def find_station_csv(tenmin_dir: Path, st: Station) -> Optional[Path]:
    p = Path(tenmin_dir) / f"10min_prec{st.prec_no}_block{st.block_no:04d}.csv"
    return p if p.exists() else None


def evaluate_station_multi(
    st: Station,
    tenmin_dir: Path,
    region_dirs: List[Path],
    start: datetime,
    end: datetime,
    neighbors_list: List[str],
    nodata: int,
    scale: float,
    offset: float,
) -> Optional[Dict[str, object]]:
    csv_path = find_station_csv(tenmin_dir, st)
    if not csv_path:
        return None
    am_rows = parse_amedas_rows(csv_path, start, end)
    if not am_rows:
        return None
    # tarインデックス（各プロセスでキャッシュ済みを使う）
    tar_cache = _get_tar_cache(region_dirs)
    entries = tar_cache['entries']  # List[dict]
    mins = tar_cache['mins']        # np.ndarray[int64]
    if len(entries) == 0:
        return None

    # まず、このステーションに必要なフレームを全て特定し、tarごとにグルーピング
    needs: List[Tuple[Path, str, datetime, float]] = []  # (tar, member, ts, rain)
    for ts, rain in am_rows:
        if np.isnan(rain):
            continue
        # 10分境界だけに限定（XRAINは毎分だが、AMeDASは10分間隔）
        if ts.minute % 10 != 0:
            continue
        tsec = int(ts.timestamp())
        pos = bisect_left(mins, tsec)
        cand_idx = []
        for j in (pos-1, pos, pos+1):
            if 0 <= j < len(entries):
                cand_idx.append(j)
        best_dt = 10**12
        best_name = None
        best_tar = None
        for j in cand_idx:
            e = entries[j]
            if tsec < e['min'] and j == pos+1:
                break
            ts_arr: np.ndarray = e['ts']
            names: List[str] = e['names']
            k = bisect_left(ts_arr, tsec)
            for kk in (k-1, k):
                if 0 <= kk < ts_arr.size:
                    dt = abs(int(ts_arr[kk] - tsec))
                    if dt < best_dt:
                        best_dt = dt
                        best_name = names[kk]
                        best_tar = e['tar']
        if best_tar is None or best_name is None:
            continue
        needs.append((best_tar, best_name, ts, rain))

    # tar単位にまとめる
    from collections import defaultdict
    needs_by_tar: Dict[Path, List[Tuple[str, datetime, float]]] = defaultdict(list)
    for t, name, ts, rain in needs:
        needs_by_tar[t].append((name, ts, rain))
    # メトリクス初期化
    metrics = {nb: [0, 0.0, 0.0] for nb in neighbors_list}  # count, sum_abs, sum_sq
    # ステーションのピクセルは一定なので最初のフレームで求めてキャッシュ
    xy_cached: Optional[Tuple[int, int]] = None
    for t, items in needs_by_tar.items():
        # 同一tar内でメンバー名をキーにキャッシュ
        frame_cache: Dict[str, np.ndarray] = {}
        with tarfile.open(t, 'r') as tf:
            for name, ts, rain in items:
                if name not in frame_cache:
                    m = tf.getmember(name)
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    raw = gzip.decompress(fobj.read())
                    H, W, K = 3712, 4757, 4
                    body = raw[K:]
                    if len(body) != H*W:
                        if len(raw) == H*W:
                            body = raw
                        else:
                            continue
                    frame = np.frombuffer(body, dtype=np.uint8).reshape((H, W))
                    frame_cache[name] = frame
                img = frame_cache[name]
                if xy_cached is None:
                    x, y = pixel_from_latlon(img, st.lon, st.lat)
                    xy_cached = (x, y)
                else:
                    x, y = xy_cached
                for nb in neighbors_list:
                    val = neighborhood_values(img, x, y, mode=nb, nodata=nodata)
                    if np.isnan(val):
                        continue
                    mmh = val * scale + offset
                    err = abs(mmh - rain)
                    metrics[nb][0] += 1
                    metrics[nb][1] += err
                    metrics[nb][2] += err*err

    # 近傍ごとにMAE/RMSEへ変換
    metrics_out: Dict[str, Tuple[int, float, float]] = {}
    for nb, (cnt, s_abs, s_sq) in metrics.items():
        if cnt > 0:
            mae = s_abs / cnt
            rmse = (s_sq / cnt) ** 0.5
            metrics_out[nb] = (cnt, float(mae), float(rmse))
        else:
            metrics_out[nb] = (0, float('nan'), float('nan'))

    out = {
        'prec_no': st.prec_no,
        'block_no': st.block_no,
        'station_name': st.name,
    }
    for neighbors in neighbors_list:
        n, mae, rmse = metrics[neighbors]
        out[f'count_{neighbors}'] = n
        out[f'MAE_{neighbors}'] = mae
        out[f'RMSE_{neighbors}'] = rmse
    # best（MAE→RMSEでタイ）
    pick = [(neighbors, metrics[neighbors][1], metrics[neighbors][2]) for neighbors in neighbors_list]
    pick = [p for p in pick if not (np.isnan(p[1]) or np.isnan(p[2]))]
    if pick:
        best_mae = min(pick, key=lambda t: (t[1], t[2]))[0]
        best_rmse = min(pick, key=lambda t: t[2])[0]
        out['best_by_MAE'] = best_mae
        out['best_by_RMSE'] = best_rmse
    else:
        out['best_by_MAE'] = ''
        out['best_by_RMSE'] = ''
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Evaluate best neighbor strategy for all stations (nationwide)')
    ap.add_argument('--stations-json', type=Path, required=True)
    ap.add_argument('--tenmin-dir', type=Path, default=Path('JMA/tenmin_all'))
    ap.add_argument('--region-dirs', type=Path, nargs='+', required=True, help='one or more composite_cx_* dirs')
    ap.add_argument('--start', type=str, required=True)
    ap.add_argument('--end', type=str, required=True)
    ap.add_argument('--neighbors', nargs='+', choices=['n1','n4','n8'], default=['n1','n4','n8'])
    ap.add_argument('--only-prec', type=int, nargs='*', default=None)
    ap.add_argument('--only-block', type=int, nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument('--nodata', type=int, default=128)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--offset', type=float, default=0.0)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    stations_map = load_stations_from_json(args.stations_json)
    if args.only_prec:
        stations_map = {k:v for k,v in stations_map.items() if k[0] in set(args.only_prec)}
    if args.only_block:
        stations_map = {k:v for k,v in stations_map.items() if k[1] in set(args.only_block)}
    stations = list(stations_map.values())

    start = datetime.strptime(args.start, '%Y-%m-%d')
    end = datetime.strptime(args.end, '%Y-%m-%d') + timedelta(days=1) - timedelta(seconds=1)

    # 進捗ヘッダ
    total = len(stations)
    print(f"[setup] stations={total} workers={args.workers} neighbors={','.join(args.neighbors)} period={args.start}..{args.end}", flush=True)
    print(f"[setup] regions: {', '.join(map(str, args.region_dirs))}", flush=True)

    # 並列実行 with 進捗
    import time
    t0 = time.time()
    results: List[Dict[str, object]] = []
    done = 0
    ok = 0
    skipped = 0
    # 5%ごとの報告間隔（最小1）
    interval = max(1, total // 20) if total > 0 else 1
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                evaluate_station_multi,
                st,
                args.tenmin_dir,
                list(args.region_dirs),
                start,
                end,
                list(args.neighbors),
                args.nodata,
                args.scale,
                args.offset,
            )
            for st in stations
        ]
        print(f"[submit] queued {len(futs)} station jobs", flush=True)
        for f in as_completed(futs):
            r = f.result()
            done += 1
            if r:
                results.append(r)
                ok += 1
            else:
                skipped += 1
            if (done % interval == 0) or (done == total):
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (total - done) / rate if rate > 0 else float('inf')
                eta_s = f"{int(eta//3600):02d}:{int((eta%3600)//60):02d}:{int(eta%60):02d}" if eta < 1e8 else "--:--:--"
                print(f"[progress] {done}/{total} done | ok={ok} skip={skipped} | {rate:.2f} st/s | ETA {eta_s}", flush=True)

    # 書き出し
    cols = ['prec_no','block_no','station_name']
    for nb in args.neighbors:
        cols += [f'count_{nb}', f'MAE_{nb}', f'RMSE_{nb}']
    cols += ['best_by_MAE','best_by_RMSE']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(results, key=lambda x: (int(x['prec_no']), int(x['block_no']))):
            w.writerow({c: r.get(c, '') for c in cols})
    print(f"wrote {len(results)} rows -> {args.out}")


if __name__ == '__main__':
    raise SystemExit(main())
