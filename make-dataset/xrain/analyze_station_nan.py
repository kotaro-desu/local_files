#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特定観測所(prec, block)の評価が NaN になる原因をスキャンして特定するツール。

やること:
- 期間内の10分スロットを生成
- 地域ごとに最近傍フレームを割当
- 各スロットについて、AMeDASの有無→XRAINの16-bitデコード(QFマスク)→近傍抽出
- NaNになった理由を分類: amedas_nan / frame_missing / qf_reject / raw_nan / neighbors_nan / ok

出力:
- 集計サマリと、代表的な例(最初の数件)を標準出力に表示
"""
from __future__ import annotations
import argparse
import csv
import gzip
import re
import tarfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .sample_xrain_at_stations import load_stations_from_json
from .geo import latlon_to_xy, neighborhood_values


H, W = 3712, 4757


def gen_slots(start: datetime, end: datetime) -> Tuple[List[datetime], np.ndarray]:
    slots: List[datetime] = []
    cur = start
    while cur <= end:
        slots.append(cur)
        cur += timedelta(minutes=10)
    epochs = np.fromiter((int(dt.timestamp()) for dt in slots), dtype=np.int64, count=len(slots))
    return slots, epochs


def list_tar_paths(region_dir: Path) -> List[Path]:
    d = Path(region_dir)
    tars: List[Path] = []
    for pat in ('cx_*.tar', 'data_part_*.tar'):
        tars.extend(d.glob(pat))
    return sorted(set(tars), key=lambda p: p.name)


def list_members_with_ts(tar_path: Path) -> List[Tuple[str, int]]:
    rx = re.compile(r'-([0-9]{8})-([0-9]{4})-G[0-9]{3}-EL[0-9]{6}\.gz$')
    out: List[Tuple[str, int]] = []
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            if not m.name.endswith('.gz'):
                continue
            name = Path(m.name).name
            mo = rx.search(name)
            if not mo:
                continue
            ts = datetime.strptime(mo.group(1) + mo.group(2), '%Y%m%d%H%M')
            out.append((m.name, int(ts.timestamp())))
    return out


@dataclass
class RegionIndex:
    region: str
    epochs: np.ndarray
    tars: List[Path]
    names: List[str]


def build_region_index(region_dir: Path) -> RegionIndex:
    region = Path(region_dir).name
    epochs: List[int] = []
    tars: List[Path] = []
    names: List[str] = []
    for tp in list_tar_paths(region_dir):
        pairs = list_members_with_ts(tp)
        if not pairs:
            continue
        pairs.sort(key=lambda x: x[1])
        for name, ep in pairs:
            epochs.append(ep); tars.append(tp); names.append(name)
    if not epochs:
        return RegionIndex(region, np.empty((0,), dtype=np.int64), [], [])
    order = np.argsort(np.array(epochs, dtype=np.int64))
    return RegionIndex(
        region,
        np.array(epochs, dtype=np.int64)[order],
        [tars[i] for i in order],
        [names[i] for i in order],
    )


def assign_per_region(region_indices: List[RegionIndex], slot_epochs: np.ndarray) -> List[List[Tuple[int,int]]]:
    per_region: List[List[Tuple[int,int]]] = []
    for ri, R in enumerate(region_indices):
        assigns_R: List[Tuple[int,int]] = [(-1,-1)] * slot_epochs.size
        if R.epochs.size == 0:
            per_region.append(assigns_R)
            continue
        for si, tsec in enumerate(slot_epochs):
            k = int(np.searchsorted(R.epochs, tsec, side='left'))
            best_dt = 1 << 60
            best_fi = -1
            for kk in (k-1, k):
                if 0 <= kk < R.epochs.size:
                    dt = abs(int(R.epochs[kk] - tsec))
                    if dt < best_dt:
                        best_dt = dt; best_fi = kk
            if best_fi >= 0:
                assigns_R[si] = (ri, best_fi)
        per_region.append(assigns_R)
    return per_region


def _factor_shape(n: int, h_range=(200, 6000), w_range=(200, 6000)) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for w in range(max(200, w_range[0]), min(6000, w_range[1]) + 1):
        if n % w == 0:
            h = n // w
            if h_range[0] <= h <= h_range[1]:
                out.append((h, w))
                if len(out) > 64: break
    return out


def infer_header_shape_u16(raw_samples: List[bytes]) -> Tuple[int, int, int]:
    if not raw_samples:
        raise ValueError('no samples')
    from collections import Counter
    prefer_hw = (3712, 4757)
    all_len = {len(s) for s in raw_samples}
    if len(all_len) == 1:
        L = next(iter(all_len))
        k = L - (prefer_hw[0]*prefer_hw[1]*2)
        if 0 <= k <= 4096 and (L - k) == prefer_hw[0]*prefer_hw[1]*2:
            return k, prefer_hw[0], prefer_hw[1]
    best=None; best_score=(-10**9,-10**9,-10**9)
    for k in range(0, 4097, 4):
        dim_counts=Counter(); ok=0
        for s in raw_samples:
            n=len(s)-k
            if n<=0 or (n%2)!=0:
                break
            cells=n//2
            dims=_factor_shape(cells)
            if not dims:
                continue
            dims_sorted=sorted(dims,key=lambda hw: abs(hw[0]-prefer_hw[0])+abs(hw[1]-prefer_hw[1]))
            dim_counts[dims_sorted[0]]+=1
            ok+=1
        if ok!=len(raw_samples):
            continue
        (h,w),cnt=dim_counts.most_common(1)[0]
        prox=-(abs(h-prefer_hw[0])+abs(w-prefer_hw[1]))
        score=(ok,cnt,prox)
        if score>best_score:
            best_score=score; best=(k,h,w)
    if best is None:
        raise RuntimeError('failed to infer u16 header/shape')
    return best


def read_member_frame_u16(tf: tarfile.TarFile, member_name: str, header_len: int, shape_hw: Tuple[int,int], qf_mask: int) -> Tuple[np.ndarray, np.ndarray]:
    m = tf.getmember(member_name)
    f = tf.extractfile(m)
    if f is None:
        raise FileNotFoundError(member_name)
    raw = gzip.decompress(f.read())
    h,w = shape_hw
    body = raw[header_len:]
    if len(body) != h*w*2:
        raise RuntimeError(f'body mismatch: {len(body)} != {h*w*2}')
    u16 = np.frombuffer(body, dtype='>u2').reshape(h, w)
    qf = ((u16 >> 12) & 0xF).astype(np.uint8)
    raw12 = (u16 & 0x0FFF).astype(np.int32)
    rain = (raw12.astype(np.float32) * 0.1)
    rain[raw12 == 0xFFA] = 409.0
    mask_nan = (raw12 == 0xFFB) | (raw12 == 0xFFC)
    rain[mask_nan] = np.nan
    if qf_mask:
        rain[(qf & qf_mask) == 0] = np.nan
    return qf, rain


def load_amedas_series(tenmin_dir: Path, prec: int, block: int, slot_map: Dict[int,int], start: datetime, end: datetime) -> np.ndarray:
    S = len(slot_map)
    arr = np.full((S,), np.nan, dtype=np.float32)
    csv_path = Path(tenmin_dir) / f"10min_prec{prec}_block{block:04d}.csv"
    if not csv_path.exists():
        return arr
    with csv_path.open('r', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            dt = row.get('datetime')
            if not dt:
                continue
            try:
                ts = datetime.fromisoformat(dt)
            except Exception:
                continue
            if ts < start or ts > end or ts.minute % 10 != 0:
                continue
            ep = int(ts.timestamp())
            idx = slot_map.get(ep)
            if idx is None:
                continue
            v = row.get('降水量(mm)')
            try:
                rain = float(v) if v not in (None, '', 'NaN') else np.nan
            except Exception:
                rain = np.nan
            arr[idx] = rain
    return arr


def main():
    ap = argparse.ArgumentParser(description='Analyze why a station becomes NaN in evaluation')
    ap.add_argument('--stations-json', type=Path, required=True)
    ap.add_argument('--tenmin-dir', type=Path, default=Path('JMA/tenmin_all'))
    ap.add_argument('--region-dirs', type=Path, nargs='+', required=True)
    ap.add_argument('--prec', type=int, required=True)
    ap.add_argument('--block', type=int, required=True)
    ap.add_argument('--start', type=str, required=True)
    ap.add_argument('--end', type=str, required=True)
    ap.add_argument('--neighbor', type=str, default='n4ring', choices=['n1','n4','n8','n4ring','n4corners'])
    ap.add_argument('--qf-mask', type=int, default=8)
    ap.add_argument('--max-slots', dest='max_slots', type=int, default=0, help='0=all; >0なら先頭から制限')
    args = ap.parse_args()

    stations = load_stations_from_json(args.stations_json)
    st = stations.get((args.prec, args.block))
    if st is None:
        raise SystemExit(f'station not found: prec={args.prec} block={args.block}')
    x, y = latlon_to_xy(st.lon, st.lat, W, H)

    start = datetime.strptime(args.start, '%Y-%m-%d')
    end = datetime.strptime(args.end, '%Y-%m-%d') + timedelta(days=1) - timedelta(seconds=1)
    slots, slot_epochs = gen_slots(start, end)
    slot_map = {int(dt.timestamp()): i for i, dt in enumerate(slots)}
    if args.max_slots and args.max_slots < len(slots):
        slots = slots[:args.max_slots]
        slot_epochs = slot_epochs[:args.max_slots]

    # 地域インデックス
    reg_indices = [build_region_index(d) for d in args.region_dirs]
    per_region_assigns = assign_per_region(reg_indices, slot_epochs)

    # AMeDAS
    am_series = load_amedas_series(args.tenmin_dir, args.prec, args.block, slot_map, start, end)
    if args.max_slots:
        am_series = am_series[:args.max_slots]

    # 解析
    from collections import Counter, defaultdict
    reason_counts = Counter()
    reason_examples = defaultdict(list)

    # tarごとの形状推定キャッシュ
    shape_cache: Dict[Path, Tuple[int,int,int]] = {}

    for si, dt in enumerate(slots):
        rain_amedas = am_series[si]
        if np.isnan(rain_amedas):
            reason_counts['amedas_nan'] += 1
            if len(reason_examples['amedas_nan']) < 3:
                reason_examples['amedas_nan'].append(str(dt))
            continue
        got_ok = False
        all_regions_nan = True
        for ri, R in enumerate(reg_indices):
            ari, fi = per_region_assigns[ri][si]
            if fi < 0:
                reason_counts['frame_missing'] += 1
                if len(reason_examples['frame_missing']) < 3:
                    reason_examples['frame_missing'].append(str(dt))
                continue
            tp = R.tars[fi]; name = R.names[fi]
            # 形状推定
            try:
                shp = shape_cache.get(tp)
                if shp is None:
                    with tarfile.open(tp, 'r') as tf:
                        # 代表サンプルをいくつか
                        names = [name]
                        k=0
                        for m in tf:
                            if m.name.endswith('.gz'):
                                names.append(m.name); k+=1
                                if k>=8: break
                    raw_samples: List[bytes] = []
                    with tarfile.open(tp, 'r') as tf2:
                        for nm in names[:10]:
                            try:
                                ef = tf2.getmember(nm)
                            except KeyError:
                                continue
                            f = tf2.extractfile(ef)
                            if f is None: continue
                            raw_samples.append(gzip.decompress(f.read()))
                    klen, hh, ww = infer_header_shape_u16(raw_samples)
                    shp = (klen, hh, ww)
                    shape_cache[tp] = shp
                header_len, hh, ww = shp
                with tarfile.open(tp, 'r') as tf:
                    qf, rain = read_member_frame_u16(tf, name, header_len, (hh, ww), args.qf_mask)
            except Exception as e:
                reason_counts['decode_error'] += 1
                if len(reason_examples['decode_error']) < 3:
                    reason_examples['decode_error'].append(f"{dt}: {e}")
                continue
            # 近傍
            val = neighborhood_values(rain, x, y, mode=args.neighbor, nodata=None)
            if np.isnan(val):
                # 詳細な分類
                # 中心のQF/生値を見てみる
                xi, yi = x, y
                if 0 <= xi < rain.shape[1] and 0 <= yi < rain.shape[0]:
                    center_raw_nan = np.isnan(float((rain[yi, xi])))
                    if center_raw_nan:
                        # QFまたは生のNaN（FFB/FFC）
                        # QFマスクが効いているかは (qf&mask)==0 で推定
                        if args.qf_mask and ((int(qf[yi, xi]) & args.qf_mask) == 0):
                            reason_counts['qf_reject'] += 1
                            if len(reason_examples['qf_reject']) < 3:
                                reason_examples['qf_reject'].append(str(dt))
                        else:
                            reason_counts['raw_nan'] += 1
                            if len(reason_examples['raw_nan']) < 3:
                                reason_examples['raw_nan'].append(str(dt))
                    else:
                        reason_counts['neighbors_nan'] += 1
                        if len(reason_examples['neighbors_nan']) < 3:
                            reason_examples['neighbors_nan'].append(str(dt))
                else:
                    reason_counts['out_of_bounds'] += 1
                    if len(reason_examples['out_of_bounds']) < 3:
                        reason_examples['out_of_bounds'].append(str(dt))
            else:
                got_ok = True
                reason_counts['ok'] += 1
                if len(reason_examples['ok']) < 3:
                    reason_examples['ok'].append(f"{dt}: {val} mm/h vs AMeDAS {rain_amedas}")

        if not got_ok:
            # 全地域でNaNだったスロット
            pass

    # レポート
    print('--- Station ---')
    print(f"prec={st.prec_no} block={st.block_no:04d} name={st.name} lon/lat={st.lon},{st.lat} -> pixel=({x},{y})")
    print('--- Period ---')
    print(f"{args.start}..{args.end} slots={len(slots)} neighbor={args.neighbor} qf_mask={args.qf_mask}")
    print('--- Reasons (counts) ---')
    for k in ['ok','amedas_nan','frame_missing','decode_error','qf_reject','raw_nan','neighbors_nan','out_of_bounds']:
        if reason_counts.get(k,0):
            print(f"{k}: {reason_counts[k]}")
    print('--- Examples ---')
    for k, lst in reason_examples.items():
        print(f"[{k}] {lst}")


if __name__ == '__main__':
    main()
