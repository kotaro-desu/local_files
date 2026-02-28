#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
composite_cx の既存 data_part_*.tar を、指定した日数（例: 10日）ごとの時間区間に再パックする。
出力ファイル名は REGION_YYYYMMDD_YYYYMMDD.tar の形式。

注意:
- 元のtarは変更しない（読み取りのみ）。
- 出力先は別ディレクトリ（既定: xrain_data_segmented/composite_cx_{REGION}）。
- 同一メンバー名の重複は自動でスキップ（setで管理）。
"""
import argparse
import io
import re
import tarfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

RX_MEMBER = re.compile(r'-([0-9]{8})-([0-9]{4})-G[0-9]{3}-EL[0-9]{6}\.gz$')

HUMAN_REGIONS = ["HOKAIDO","TOHOKU","KANTO","CYUGOKU","KYUSYU","OKINAWA"]


def list_tar_paths(region_dir: Path) -> List[Path]:
    return sorted(region_dir.glob('data_part_*.tar'))


def parse_member_ts(member_name: str) -> Optional[datetime]:
    name = Path(member_name).name
    if not name.endswith('.gz'):
        return None
    mo = RX_MEMBER.search(name)
    if not mo:
        return None
    return datetime.strptime(mo.group(1)+mo.group(2), '%Y%m%d%H%M')


@dataclass
class MemberRef:
    tar: Path
    name: str
    ts: datetime


def iter_members(tar_path: Path) -> Iterable[MemberRef]:
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            if not m.name.endswith('.gz'):
                continue
            ts = parse_member_ts(m.name)
            if ts is None:
                continue
            yield MemberRef(tar=tar_path, name=m.name, ts=ts)


def gen_bins(start: datetime, end: datetime, span_days: int) -> List[Tuple[datetime, datetime]]:
    bins: List[Tuple[datetime, datetime]] = []
    cur = datetime(start.year, start.month, start.day)
    # align cur to start
    if cur < start:
        cur = start
    while cur <= end:
        to = cur + timedelta(days=span_days) - timedelta(minutes=1)
        if to > end:
            to = end
        bins.append((cur, to))
        cur = to + timedelta(minutes=1)
    return bins


def ensure_out_dir(root: Path, region: str) -> Path:
    d = root / f'composite_cx_{region}'
    d.mkdir(parents=True, exist_ok=True)
    return d


def repack_region(region: str, src_root: Path, out_root: Path, span_days: int, start: Optional[str], end: Optional[str], overwrite: bool):
    src_dir = src_root / f'composite_cx_{region}'
    tars = list_tar_paths(src_dir)
    if not tars:
        print(f"[skip] {region}: no source tars in {src_dir}")
        return
    # 1) 収録範囲の決定
    mn: Optional[datetime] = None
    mx: Optional[datetime] = None
    for tp in tars:
        try:
            with tarfile.open(tp, 'r') as tf:
                for m in tf:
                    if not m.name.endswith('.gz'):
                        continue
                    ts = parse_member_ts(m.name)
                    if ts is None:
                        continue
                    mn = ts if mn is None or ts < mn else mn
                    mx = ts if mx is None or ts > mx else mx
        except Exception as e:
            print(f"[warn] open {tp}: {e}")
    if mn is None or mx is None:
        print(f"[skip] {region}: no frames parsed")
        return
    # 期間クリップ
    s = datetime.fromisoformat(start) if start else mn
    e = datetime.fromisoformat(end) if end else mx
    if s < mn:
        s = mn
    if e > mx:
        e = mx
    bins = gen_bins(s, e, span_days)
    out_dir = ensure_out_dir(out_root, region)
    print(f"[plan] {region}: bins={len(bins)} from {s} to {e} span={span_days}d -> {out_dir}")

    # 2) メンバーをバケット分配（bin_index -> [MemberRef]）
    # 重複防止のため (tar,name) のセット管理
    seen: set[Tuple[str,str]] = set()
    buckets: List[List[MemberRef]] = [[] for _ in range(len(bins))]
    def bin_index(ts: datetime) -> Optional[int]:
        # 二分探索でも良いが線形でもbin数は小さい
        for i, (b0, b1) in enumerate(bins):
            if b0 <= ts <= b1:
                return i
        return None
    for tp in tars:
        for ref in iter_members(tp):
            if not (s <= ref.ts <= e):
                continue
            key = (str(ref.tar), ref.name)
            if key in seen:
                continue
            seen.add(key)
            bi = bin_index(ref.ts)
            if bi is not None:
                buckets[bi].append(ref)

    # 3) 各binごとにtarを作成
    import time
    for i, (b0, b1) in enumerate(bins):
        out_name = f"cx_{region}_{b0:%Y%m%d}_{b1:%Y%m%d}.tar"
        out_tar = out_dir / out_name
        if out_tar.exists() and not overwrite:
            print(f"[keep] {out_tar} (exists)")
            continue
        refs = buckets[i]
        refs.sort(key=lambda r: r.ts)
        print(f"[make] {out_tar} frames={len(refs)}")
        t0 = time.time()
        with tarfile.open(out_tar, 'w') as out_tf:
            # 入力tarをキャッシュして再利用
            open_map: Dict[Path, tarfile.TarFile] = {}
            try:
                for j, ref in enumerate(refs, 1):
                    tf = open_map.get(ref.tar)
                    if tf is None:
                        tf = tarfile.open(ref.tar, 'r')
                        open_map[ref.tar] = tf
                    m = tf.getmember(ref.name)
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    ti = tarfile.TarInfo(name=ref.name)
                    ti.size = len(data)
                    ti.mtime = int(ref.ts.timestamp())
                    out_tf.addfile(ti, io.BytesIO(data))
                    if j % 1000 == 0:
                        elapsed = time.time() - t0
                        print(f"  [bin {i+1}/{len(bins)}] wrote {j}/{len(refs)} ({j/ max(elapsed,1):.1f} files/s)")
            finally:
                for tp, tf in open_map.items():
                    try:
                        tf.close()
                    except Exception:
                        pass
        print(f"[done] {out_tar}")


def main():
    ap = argparse.ArgumentParser(description='Repack composite_cx tars into time-bounded chunks')
    ap.add_argument('--regions', nargs='*', default=HUMAN_REGIONS, choices=HUMAN_REGIONS)
    ap.add_argument('--src-root', type=Path, default=Path('xrain_data'))
    ap.add_argument('--out-root', type=Path, default=Path('xrain_data_segmented'))
    ap.add_argument('--span-days', type=int, default=10, help='days per output tar (e.g., 7 or 10)')
    ap.add_argument('--start', type=str, default=None, help='ISO date-time, e.g., 2025-06-01T00:00')
    ap.add_argument('--end', type=str, default=None, help='ISO date-time, e.g., 2025-09-10T23:59')
    ap.add_argument('--overwrite', action='store_true', help='overwrite existing output tars')
    args = ap.parse_args()

    print(f"[setup] regions={','.join(args.regions)} span_days={args.span_days} start={args.start} end={args.end}")
    for region in args.regions:
        repack_region(region, args.src_root, args.out_root, args.span_days, args.start, args.end, args.overwrite)


if __name__ == '__main__':
    main()
