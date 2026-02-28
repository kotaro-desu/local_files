#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
指定した1観測所(prec,block)と1時刻(YYYY-mm-dd HH:MM)について、
地域×時刻バッチ評価で参照されるXRAINフレームから近傍値を抽出して表示するデバッグ用ワンショット。

公式16-bitデコード（QFマスク対応）と暫定ジオ変換(geo.py)を使用。
"""
from __future__ import annotations
import argparse
from pathlib import Path
from datetime import datetime
import re
import tarfile
import gzip
import numpy as np

from .sample_xrain_at_stations import load_stations_from_json
from .geo import latlon_to_xy, neighborhood_values

H, W, HEADER = 3712, 4757, 4

def _factor_shape(n: int, h_range=(200, 6000), w_range=(200, 6000)):
    out = []
    step = 1
    for w in range(max(200, w_range[0]), min(6000, w_range[1]) + 1, step):
        if n % w == 0:
            h = n // w
            if h_range[0] <= h <= h_range[1]:
                out.append((h, w))
                if len(out) > 128:
                    break
    return out

def infer_header_shape_u16(raw_samples):
    from collections import Counter
    prefer_hw = (3712, 4757)
    if not raw_samples:
        raise ValueError('no samples')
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


def _list_members_with_ts(tar_path: Path):
    rx = re.compile(r'-([0-9]{8})-([0-9]{4})-G[0-9]{3}-EL[0-9]{6}\.gz$')
    out = []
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


def _read_member_frame_from_tar(tf: tarfile.TarFile, member_name: str, qf_mask: int = 0, header_len: int = 4, shape_hw=None) -> np.ndarray:
    m = tf.getmember(member_name)
    f = tf.extractfile(m)
    raw = gzip.decompress(f.read())
    if shape_hw is None:
        raise RuntimeError('shape_hw required')
    h, w = shape_hw
    body = raw[header_len:]
    expected_len = h * w * 2
    if len(body) != expected_len:
        raise RuntimeError(f"unexpected size: body={len(body)} raw={len(raw)} header={header_len} h={h} w={w}")
    u16 = np.frombuffer(body, dtype='>u2').reshape(h, w)
    qf = ((u16 >> 12) & 0xF).astype(np.uint8)
    raw12 = (u16 & 0x0FFF).astype(np.int32)
    rain = (raw12.astype(np.float32) * 0.1)
    rain[raw12 == 0xFFA] = 409.0
    mask_nan = (raw12 == 0xFFB) | (raw12 == 0xFFC)
    rain[mask_nan] = np.nan
    if qf_mask:
        rain[(qf & qf_mask) == 0] = np.nan
    return rain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stations-json', type=Path, required=True)
    ap.add_argument('--tenmin-csv', type=Path, help='対象観測所の10分CSV（行の時間と値も併記する場合）')
    ap.add_argument('--region-dir', type=Path, required=True, help='xrain_data_segmented/composite_cx_XXXX')
    ap.add_argument('--prec', type=int, required=True)
    ap.add_argument('--block', type=int, required=True)
    ap.add_argument('--datetime', type=str, required=True, help='YYYY-mm-dd HH:MM (10分刻み推奨)')
    ap.add_argument('--neighbor', type=str, default='n1', choices=['n1','n4','n8','n4ring','n4corners'])
    ap.add_argument('--qf-mask', type=int, default=8)
    args = ap.parse_args()

    target_ts = datetime.strptime(args.datetime, '%Y-%m-%d %H:%M')
    target_ep = int(target_ts.timestamp())

    stations = load_stations_from_json(args.stations_json)
    st = stations.get((args.prec, args.block))
    if st is None:
        raise SystemExit(f"station not found: prec={args.prec} block={args.block}")

    # 観測所の画素座標
    x, y = latlon_to_xy(st.lon, st.lat, W, H)

    # 地域内のtarを走査して最も近いフレームを探す
    region_dir = Path(args.region_dir)
    tar_list = sorted(list(region_dir.glob('cx_*.tar')) + list(region_dir.glob('data_part_*.tar')))
    best = None  # (abs_dt, tar_path, member_name, frame_ep)
    for tp in tar_list:
        pairs = _list_members_with_ts(tp)
        for name, ep in pairs:
            dt = abs(ep - target_ep)
            if (best is None) or (dt < best[0]):
                best = (dt, tp, name, ep)
    if best is None:
        raise SystemExit('no frames found in region')

    abs_dt, tp, name, frame_ep = best
    with tarfile.open(tp, 'r') as tf:
        # 推定用にこのtarからいくつかサンプル取得
        sample_names = [name]
        # 可能なら同tarの冒頭からもいくつか
        k = 0
        for m in tf:
            if m.name.endswith('.gz'):
                sample_names.append(m.name)
                k += 1
                if k >= 8:
                    break
        # 再オープンしてサンプル展開
        raw_samples = []
        with tarfile.open(tp, 'r') as tf2:
            for nm in sample_names[:10]:
                try:
                    ef = tf2.getmember(nm)
                except KeyError:
                    continue
                f = tf2.extractfile(ef)
                if f is None:
                    continue
                raw_samples.append(gzip.decompress(f.read()))
        header_len, hh, ww = infer_header_shape_u16(raw_samples)
        frame = _read_member_frame_from_tar(tf, name, qf_mask=args.qf_mask, header_len=header_len, shape_hw=(hh, ww))

    # 近傍抽出
    val = neighborhood_values(frame, x, y, mode=args.neighbor, nodata=None)

    # AMeDAS値（任意）
    amedas_val = None
    if args.tenmin_csv and args.tenmin_csv.exists():
        import csv
        with open(args.tenmin_csv, 'r', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                if row.get('datetime') == target_ts.isoformat():
                    v = row.get('降水量(mm)')
                    try:
                        amedas_val = float(v)
                    except Exception:
                        amedas_val = None
                    break

    print('--- one-point debug ---')
    print(f'station: prec={st.prec_no} block={st.block_no:04d} name={st.name}')
    print(f'lon/lat: {st.lon}, {st.lat} -> pixel(x,y)=({x},{y})')
    print(f'target:  {target_ts} (epoch={target_ep})')
    print(f'frame:   {Path(tp).name}:{name.split("/")[-1]} (epoch={frame_ep}) | |Δt|={abs_dt}s')
    print(f'neighbor: {args.neighbor}  qf_mask={args.qf_mask}')
    print(f'XRAIN mm/h: {val}')
    if amedas_val is not None:
        print(f'AMeDAS mm/h: {amedas_val}')
        if val is not None and not np.isnan(val):
            print(f'|err|: {abs(float(val) - amedas_val)}')


if __name__ == '__main__':
    main()
