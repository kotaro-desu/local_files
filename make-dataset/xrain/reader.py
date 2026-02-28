#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XRAIN composite_cx データの最小ローダー。

前提:
- 入力は tar 内の .gz ファイル（各1フレーム）。
- .gz 解凍後は [固定長ヘッダ(推定)] + [格子データ (高さH, 幅W, 1byte/画素)] の並び。
- H, W, ヘッダ長はタール内の複数サンプルから整合的に推定する。

注意:
- 現時点では画素値をそのまま uint8 として返す（mm/h への変換は未実装）。
- 投影・ジオリファレンス不明のため、地理→画素の変換は別モジュールで扱う。
"""
from __future__ import annotations
import re
import io
import gzip
import tarfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np


FILENAME_TS_RE = re.compile(r"(?P<region>[A-Z]+\d+)\-(?P<date>\d{8})\-(?P<time>\d{4})\-G\d{3}\-EL\d{6}\.gz$")


@dataclass
class XrainFrameMeta:
    region: str
    timestamp: datetime
    header_len: int
    height: int
    width: int
    dtype: str = "uint8"


def parse_timestamp_from_name(name: str) -> Optional[Tuple[str, datetime]]:
    m = FILENAME_TS_RE.search(name)
    if not m:
        return None
    region = m.group("region")
    dt = datetime.strptime(m.group("date") + m.group("time"), "%Y%m%d%H%M")
    return region, dt


def _factor_shape(n: int, h_range=(200, 6000), w_range=(200, 6000)) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    # 試行的に幅を200..6000の範囲で走査し、割り切れる組を列挙
    # 上限は性能のため適度に制限
    for w in range(max(200, h_range[0]), min(6000, w_range[1]) + 1):
        if n % w == 0:
            h = n // w
            if h_range[0] <= h <= h_range[1]:
                out.append((h, w))
                if len(out) > 64:
                    break
    return out


def infer_header_and_shape(samples: List[bytes]) -> Tuple[int, int, int]:
    """複数フレームの生データ（gzip展開済みbytes）から (header_len, H, W) を推定。

    戦略:
    - 候補ヘッダ長 k を 0..256 step 4 で試し、(len(s) - k) が (H*W) で整合するものを探す。
    - 全サンプルで同じ (H, W) が得られる k を採用。複数候補がある場合は (H, W) のばらつきが小さいものを優先。
    - 実測では H=3712, W=4757, header≈4 が観測されたため、この組に近いものをバイアス。
    """
    if not samples:
        raise ValueError("no samples to infer shape")

    from collections import Counter
    prefer_hw = (3712, 4757)
    # 1) 既知の全国合成サイズ(3712x4757)にフィットするヘッダをまず確認
    all_len = {len(s) for s in samples}
    if len(all_len) == 1:
        L = next(iter(all_len))
        k = L - (prefer_hw[0] * prefer_hw[1])
        if 0 <= k <= 256 and (L - k) == prefer_hw[0] * prefer_hw[1]:
            return k, prefer_hw[0], prefer_hw[1]

    # 2) 一般探索
    best = None
    best_score = (-10**9, -10**9, -10**9)  # (ok_count, freq_of_top_dim, proximity_score)
    for k in range(0, 257, 4):
        dim_counts = Counter()
        ok = 0
        for s in samples:
            n = len(s) - k
            if n <= 0:
                break
            dims = _factor_shape(n)
            if not dims:
                continue
            # 最も prefer_hw に近いものを加点
            dims_sorted = sorted(dims, key=lambda hw: abs(hw[0]-prefer_hw[0]) + abs(hw[1]-prefer_hw[1]))
            dim_counts[dims_sorted[0]] += 1
            ok += 1
        if ok != len(samples):
            continue
        # 最頻の (H,W) を採用
        (h, w), cnt = dim_counts.most_common(1)[0]
        prox = - (abs(h - prefer_hw[0]) + abs(w - prefer_hw[1]))
        score = (ok, cnt, prox)
        if score > best_score:
            best_score = score
            best = (k, h, w)

    if best is None:
        raise RuntimeError("failed to infer header/shape from samples")
    return best


def read_frame_bytes(raw: bytes, header_len: int, height: int, width: int, dtype=np.uint8) -> np.ndarray:
    if len(raw) < header_len:
        raise ValueError("raw too short for header")
    body = raw[header_len:]
    expected = height * width
    if len(body) != expected:
        raise ValueError(f"body length mismatch: {len(body)} != {expected} (H*W)")
    arr = np.frombuffer(body, dtype=dtype)
    return arr.reshape((height, width))


def iter_tar_frames(
    tar_path: Path,
    max_samples: Optional[int] = None,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> Iterable[Tuple[XrainFrameMeta, np.ndarray]]:
    """tar 内の .gz フレームを順に読み出すジェネレータ。
    最初に複数サンプルからヘッダ/形状を推定し、その後は同条件で読み出す。
    """
    tar_path = Path(tar_path)
    members: List[tarfile.TarInfo] = []
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            if not m.name.endswith('.gz'):
                continue
            members.append(m)
            if max_samples and len(members) >= max_samples:
                break

        if not members:
            return

        # 推定用にいくつか展開
        raw_samples: List[bytes] = []
        tf.members = []  # reset internal list to allow getmember by name
        with tarfile.open(tar_path, 'r') as tf2:
            for m in members[: min(20, len(members))]:
                f = tf2.extractfile(m)
                assert f is not None
                gzdata = f.read()
                raw = gzip.decompress(gzdata)
                raw_samples.append(raw)

        header_len, h, w = infer_header_and_shape(raw_samples)

        # 再度イテレートして全件読む
        with tarfile.open(tar_path, 'r') as tf3:
            for m in tf3:
                if not m.name.endswith('.gz'):
                    continue
                ts_parsed = parse_timestamp_from_name(Path(m.name).name)
                if ts_parsed is None:
                    # 無名はスキップ
                    continue
                region, ts = ts_parsed
                if start and ts < start:
                    continue
                if end and ts > end:
                    continue
                f = tf3.extractfile(m)
                assert f is not None
                gzdata = f.read()
                raw = gzip.decompress(gzdata)
                # 期待サイズでないもの（補助ファイル等）はスキップ
                expected = header_len + (h * w)
                if len(raw) != expected:
                    # 軽く別パターンに当てはまるか検査（ヘッダ0仮説）
                    if len(raw) == (h * w):
                        try:
                            frame = read_frame_bytes(raw, 0, h, w, dtype=np.uint8)
                        except Exception:
                            continue
                    else:
                        continue
                else:
                    frame = read_frame_bytes(raw, header_len, h, w, dtype=np.uint8)
                meta = XrainFrameMeta(region=region, timestamp=ts, header_len=header_len, height=h, width=w)
                yield meta, frame


def inspect_tar(tar_path: Path, limit: int = 3) -> None:
    cnt = 0
    for meta, frame in iter_tar_frames(tar_path):
        print(f"[{cnt}] {meta.region} {meta.timestamp} shape=({meta.height},{meta.width}) header={meta.header_len} dtype={meta.dtype}")
        # 値の簡単な要約
        flat = frame.ravel()
        print("  min/max:", int(flat.min()), int(flat.max()))
        # 代表的な値の分布(先頭10)
        uniq, counts = np.unique(flat[: 200000], return_counts=True)
        top = sorted(zip(counts, uniq), reverse=True)[:10]
        print("  top values:", [(int(v), int(k)) for v, k in top])
        cnt += 1
        if cnt >= limit:
            break


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Inspect XRAIN tar and print frame metadata")
    ap.add_argument("tar", type=Path)
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()
    inspect_tar(args.tar, args.limit)
