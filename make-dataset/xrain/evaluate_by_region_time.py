#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
地域×時刻バッチ方式の全国評価:
- 期間内の10分スロットを作成
- 各地域について、全フレームの時刻索引(昇順)を構築
- 各スロットに対して、全地域の中から最も近いフレームを1つだけ選択
- 地域ごとに選ばれたフレームを tar 単位にまとめ、1回のopenで複数メンバーを展開
- 展開した1フレームを、その地域に関係するか否かに関わらず全観測所に適用して n1/n4/n8 を一括サンプリング

備考:
- 投影は暫定の経緯度線形(geo.py)を使用
- XRAIN値→mm/hは scale/offset で線形変換（デフォルト=恒等）
"""
import csv
import os
import re
import tarfile
import gzip
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from .sample_xrain_at_stations import load_stations_from_json, Station  # type: ignore
    from .geo import latlon_to_xy, neighborhood_values  # type: ignore
    try:  # Lazy import PyXRAIN adapter (optional)
        from .pyxrain_adapter import decode_gz_bytes as pyxrain_decode_gz  # type: ignore
    except Exception:  # pragma: no cover
        pyxrain_decode_gz = None  # type: ignore
except Exception:  # Fallback when executed as a plain script
    from xrain.sample_xrain_at_stations import load_stations_from_json, Station  # type: ignore
    from xrain.geo import latlon_to_xy, neighborhood_values  # type: ignore
    try:
        from xrain.pyxrain_adapter import decode_gz_bytes as pyxrain_decode_gz  # type: ignore
    except Exception:
        pyxrain_decode_gz = None  # type: ignore


H, W, HEADER = 3712, 4757, 4


def _factor_shape(n: int, h_range=(200, 6000), w_range=(200, 6000)) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    # 幅候補を走査して割り切れる形状を集計
    # 性能のためステップを適度に増やす
    step = 1
    for w in range(max(200, w_range[0]), min(6000, w_range[1]) + 1, step):
        if n % w == 0:
            h = n // w
            if h_range[0] <= h <= h_range[1]:
                out.append((h, w))
                if len(out) > 128:
                    break
    return out


def infer_header_shape_u16(raw_samples: List[bytes]) -> Tuple[int, int, int]:
    """gzip解凍後の生bytesリストから、(header_len, H, W) を推定（16bit画素）。"""
    if not raw_samples:
        raise ValueError("no samples")
    from collections import Counter
    prefer_hw = (3712, 4757)
    # 代表長が揃っていれば、prefer_hw に合うヘッダをまず試す
    all_len = {len(s) for s in raw_samples}
    if len(all_len) == 1:
        L = next(iter(all_len))
        # (L - k) が 2 * (H*W) に一致するkを試す
        k = L - (prefer_hw[0] * prefer_hw[1] * 2)
        if 0 <= k <= 4096 and (L - k) == prefer_hw[0] * prefer_hw[1] * 2:
            return k, prefer_hw[0], prefer_hw[1]
    best = None
    best_score = (-10**9, -10**9, -10**9)
    for k in range(0, 4097, 4):
        dim_counts = Counter()
        ok = 0
        for s in raw_samples:
            n = len(s) - k
            if n <= 0 or (n % 2) != 0:
                break
            cells = n // 2
            dims = _factor_shape(cells)
            if not dims:
                continue
            dims_sorted = sorted(dims, key=lambda hw: abs(hw[0]-prefer_hw[0]) + abs(hw[1]-prefer_hw[1]))
            dim_counts[dims_sorted[0]] += 1
            ok += 1
        if ok != len(raw_samples):
            continue
        (h, w), cnt = dim_counts.most_common(1)[0]
        prox = - (abs(h - prefer_hw[0]) + abs(w - prefer_hw[1]))
        score = (ok, cnt, prox)
        if score > best_score:
            best_score = score
            best = (k, h, w)
    if best is None:
        raise RuntimeError("failed to infer u16 header/shape")
    return best


def infer_header_shape_u8(raw_samples: List[bytes]) -> Tuple[int, int, int]:
    """gzip解凍後の生bytesリストから、(header_len, H, W) を推定（8bit画素）。"""
    if not raw_samples:
        raise ValueError("no samples")
    from collections import Counter
    prefer_hw = (H, W)
    best = None
    best_score = (-10 ** 9, -10 ** 9)
    # header は8バイト単位で走査（0..4096）
    for k in range(0, 4097, 8):
        dims_list: List[Tuple[int, int]] = []
        ok = True
        for raw in raw_samples:
            n = len(raw) - k
            if n <= 0:
                ok = False
                break
            dims = _factor_shape(n)
            if not dims:
                ok = False
                break
            dims_sorted = sorted(dims, key=lambda hw: abs(hw[0]-prefer_hw[0]) + abs(hw[1]-prefer_hw[1]))
            dims_list.append(dims_sorted[0])
        if not ok or not dims_list:
            continue
        counter = Counter(dims_list)
        (hh, ww), cnt = counter.most_common(1)[0]
        prox = - (abs(hh - prefer_hw[0]) + abs(ww - prefer_hw[1]))
        score = (cnt, prox)
        if score > best_score:
            best_score = score
            best = (k, hh, ww)
    if best is None:
        raise RuntimeError("failed to infer u8 header/shape")
    return best

def list_tar_paths(region_dir: Path) -> List[Path]:
    """regionディレクトリ直下の入力tarを列挙する。
    互換性のため、従来の `data_part_*.tar` と再パック後の `cx_*.tar` の両方を対象にする。
    """
    d = Path(region_dir)
    tars: List[Path] = []
    for pat in ('data_part_*.tar', 'cx_*.tar'):
        tars.extend(d.glob(pat))
    # 重複排除して名前順に整列
    return sorted(set(tars), key=lambda p: p.name)


def list_members_with_ts(tar_path: Path) -> List[Tuple[str, int]]:
    """tar内の.gzメンバー名と対応するUNIX秒を返す。"""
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
    epochs: np.ndarray       # int64 (sorted)
    tars: List[Path]         # parallel list
    names: List[str]         # parallel list


def build_region_index(region_dir: Path) -> RegionIndex:
    region = Path(region_dir).name
    epochs: List[int] = []
    tars: List[Path] = []
    names: List[str] = []
    print(f"[index] scanning {region} ...", flush=True)
    for tp in list_tar_paths(region_dir):
        pairs = list_members_with_ts(tp)
        if not pairs:
            continue
        # tar内時系列で整列
        pairs.sort(key=lambda x: x[1])
        for name, ep in pairs:
            epochs.append(ep); tars.append(tp); names.append(name)
    if not epochs:
        return RegionIndex(region, np.empty((0,), dtype=np.int64), [], [])
    order = np.argsort(np.array(epochs, dtype=np.int64))
    epochs_arr = np.array(epochs, dtype=np.int64)[order]
    tars_arr = [tars[i] for i in order]
    names_arr = [names[i] for i in order]
    print(f"[index] built {region}: frames={epochs_arr.size}", flush=True)
    return RegionIndex(region, epochs_arr, tars_arr, names_arr)


def gen_slots(start: datetime, end: datetime) -> Tuple[List[datetime], np.ndarray]:
    """start..endを10分刻みで列挙。戻り値=(slot_datetimes, slot_epochs[int64])"""
    slots: List[datetime] = []
    cur = start
    while cur <= end:
        slots.append(cur)
        cur += timedelta(minutes=10)
    epochs = np.fromiter((int(dt.timestamp()) for dt in slots), dtype=np.int64, count=len(slots))
    return slots, epochs


def assign_per_region(region_indices: List[RegionIndex], slot_epochs: np.ndarray) -> List[List[Tuple[int,int]]]:
    """
    地域ごとに、各スロットに対して自地域の最近傍フレームを割り当てる。
    戻り値: per_region_assigns[ri][si] = (ri, fi) or (-1,-1)
    """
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
                        best_dt = dt
                        best_fi = kk
            if best_fi >= 0:
                assigns_R[si] = (ri, best_fi)
        per_region.append(assigns_R)
    return per_region


def read_member_frame_from_tar(
    tf: tarfile.TarFile,
    member_name: str,
    cx16: bool = False,
    qf_mask: int = 0,
    header_len: Optional[int] = None,
    shape_hw: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """tar内のメンバーを読み込み、フレーム配列を返す。
    - cx16=False: 既存のu8+HEADER前提（nodata=128想定）。戻りはuint8。
    - cx16=True: 16bit(BE)でQF+雨量を分解し、mm/h(float32)配列を返す。
      QFマスクが指定されていれば (qf & qf_mask) == 0 の画素は NaN にする。
    """
    m = tf.getmember(member_name)
    f = tf.extractfile(m)
    if f is None:
        return None
    raw = gzip.decompress(f.read())
    if not cx16:
        # 8bit: allow inferred header/shape
        h = H
        w = W
        head = HEADER
        if header_len is not None:
            head = header_len
        if shape_hw is not None:
            h, w = shape_hw
        body = raw[head:]
        expected_len = h * w
        if len(body) != expected_len:
            if len(raw) == expected_len:
                body = raw
            else:
                return None
        try:
            return np.frombuffer(body, dtype=np.uint8).reshape((h, w))
        except ValueError:
            return None
    else:
        # 16bit BE デコード。形状は推定値を使用（必須）。
        if header_len is None or shape_hw is None:
            return None
        h, w = shape_hw
        body = raw[header_len:]
        expected_len = h * w * 2
        if len(body) != expected_len:
            return None
        try:
            u16 = np.frombuffer(body, dtype='>u2').reshape(h, w)
        except ValueError:
            return None
        qf = ((u16 >> 12) & 0xF).astype(np.uint8)
        raw12 = (u16 & 0x0FFF).astype(np.int32)
        rain = (raw12.astype(np.float32) * 0.1)
        # 特殊値
        rain[raw12 == 0xFFA] = 409.0
        mask_nan = (raw12 == 0xFFB) | (raw12 == 0xFFC)
        rain[mask_nan] = np.nan
        # QFフィルタ: 指定されたビットが立っていない画素はNaN
        if qf_mask:
            rain[(qf & qf_mask) == 0] = np.nan
    return rain


def load_amedas_series_for_stations(tenmin_dir: Path, stations: List[Station], slot_map: Dict[int, int], start: datetime, end: datetime) -> Dict[Tuple[int,int], np.ndarray]:
    """各観測所について、スロット長の配列を返す（NaN初期化）。キーは(prec_no,block_no)。"""
    S = len(slot_map)
    series: Dict[Tuple[int,int], np.ndarray] = {}
    start_iso = start.isoformat()
    end_iso = end.isoformat()
    for st in stations:
        key = (st.prec_no, st.block_no)
        arr = np.full((S,), np.nan, dtype=np.float32)
        csv_path = Path(tenmin_dir) / f"10min_prec{st.prec_no}_block{st.block_no:04d}.csv"
        if not csv_path.exists():
            series[key] = arr
            continue
        with csv_path.open('r', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                dt = row.get('datetime')
                if not dt:
                    continue
                # 範囲チェック（文字列比較で概ねOKだが安全のためparse）
                try:
                    ts = datetime.fromisoformat(dt)
                except Exception:
                    continue
                if ts < start or ts > end:
                    continue
                # 10分スロットのみ採用
                if ts.minute % 10 != 0:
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
        series[key] = arr
    return series


def evaluate_region_time(
    stations: List[Station],
    tenmin_dir: Path,
    region_dirs: List[Path],
    start: datetime,
    end: datetime,
    neighbors_list: List[str],
    nodata: int,
    scale: float,
    offset: float,
    workers: int = 6,
    out: Path = Path('xrain/_out/eval_by_region_time.csv'),
    cx16: bool = False,
    qf_mask: int = 0,
    pyxrain: bool = False,
):
    # スロット準備
    slots, slot_epochs = gen_slots(start, end)
    slot_map = {int(dt.timestamp()): i for i, dt in enumerate(slots)}

    # 地域インデックス
    reg_indices = [build_region_index(Path(d)) for d in region_dirs]
    # スロット割り当て（各スロット→(region_idx, frame_idx)）
    print(f"[slots] total={len(slots)} (10-min steps)", flush=True)
    per_region_assigns = assign_per_region(reg_indices, slot_epochs)
    total_pairs = sum(sum(1 for a in assigns if a != (-1,-1)) for assigns in per_region_assigns)
    print(f"[assign] region-wise assignments: {total_pairs} slot-frames across {len(reg_indices)} regions", flush=True)

    # 地域→tar→[(name, slot_index)] にグルーピング
    from collections import defaultdict
    jobs_by_region: List[Dict[Path, List[Tuple[str, int]]]] = []
    for ri, R in enumerate(reg_indices):
        buckets: Dict[Path, List[Tuple[str, int]]] = defaultdict(list)
        assigns_R = per_region_assigns[ri]
        for si, (ari, fi) in enumerate(assigns_R):
            if fi < 0:
                continue
            name = R.names[fi]; tp = R.tars[fi]
            buckets[tp].append((name, si))
        jobs_by_region.append(buckets)
        total_pairs_R = sum(len(v) for v in buckets.values())
        unique_frames_R = sum(len(set(n for n, _ in v)) for v in buckets.values())
        print(f"[plan] region={R.region} pairs={total_pairs_R} unique_frames={unique_frames_R} tars={len(buckets)}", flush=True)

    # AMeDAS時系列ロード（スロット配列）
    am_series = load_amedas_series_for_stations(tenmin_dir, stations, slot_map, start, end)

    # 観測所情報（画素座標は形状ごとにキャッシュ）
    station_keys = [(st.prec_no, st.block_no) for st in stations]
    station_xy_cache: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

    def get_station_xy(shape_hw: Tuple[int, int]) -> List[Tuple[int, int]]:
        if shape_hw not in station_xy_cache:
            h, w = shape_hw
            coords = [latlon_to_xy(st.lon, st.lat, w, h) for st in stations]
            station_xy_cache[shape_hw] = coords
        return station_xy_cache[shape_hw]

    # メトリクス配列（近傍×観測所×カテゴリ）
    # カテゴリ: 0=0mm, 1=0.1-<3mm, 2=3-<10mm, 3>=10mm, 4=all
    cat_names = ['0mm', '0.1-<3mm', '3-<10mm', '>=10mm', 'all']
    Nc = len(cat_names)

    nb_index = {nb: i for i, nb in enumerate(neighbors_list)}
    C = len(stations)
    K = len(neighbors_list)
    counts = np.zeros((K, C, Nc), dtype=np.int32)
    sum_abs = np.zeros((K, C, Nc), dtype=np.float64)
    sum_sq = np.zeros((K, C, Nc), dtype=np.float64)

    def _process_region(ri: int) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """1地域分を処理し、局所集計を返す。"""
        region_name = reg_indices[ri].region
        buckets = jobs_by_region[ri]
        print(f"[region] {region_name}: pairs={sum(len(v) for v in buckets.values())} tars={len(buckets)}", flush=True)
        # local arrays for this region (neighbor, station, category)
        local_counts = np.zeros_like(counts)
        local_sum_abs = np.zeros_like(sum_abs)
        local_sum_sq = np.zeros_like(sum_sq)
        for ti, (tp, items) in enumerate(buckets.items()):
            # 安定のためメンバー順をslot_index昇順に
            items.sort(key=lambda x: x[1])
            with tarfile.open(tp, 'r') as tf:
                # tarごとにフレーム形状を推定
                local_header = None
                local_shape = None
                if not pyxrain:
                    sample_names = [name for name, _ in items[: min(16, len(items))]]
                    raw_samples: List[bytes] = []
                    for nm in sample_names:
                        try:
                            m = tf.getmember(nm)
                        except KeyError:
                            continue
                        ef = tf.extractfile(m)
                        if ef is None:
                            continue
                        raw = gzip.decompress(ef.read())
                        raw_samples.append(raw)
                    if raw_samples:
                        try:
                            if cx16:
                                local_header, hh, ww = infer_header_shape_u16(raw_samples)
                            else:
                                local_header, hh, ww = infer_header_shape_u8(raw_samples)
                            local_shape = (hh, ww)
                        except Exception as e:
                            print(f"[warn] infer shape failed for {tp.name}: {e}", flush=True)
                # 同じメンバー名が複数スロットに割り当たっている場合のためキャッシュ&グルーピング
                from collections import defaultdict
                by_name: Dict[str, List[int]] = defaultdict(list)
                for name, si in items:
                    by_name[name].append(si)
                frame_cache: Dict[str, np.ndarray] = {}
                station_xy_shape: Optional[List[Tuple[int, int]]] = None
                station_xy_shape_key: Optional[Tuple[int, int]] = None
                for name, slot_list in by_name.items():
                    frame = frame_cache.get(name)
                    if frame is None:
                        if pyxrain:
                            if pyxrain_decode_gz is None:
                                print("[error] --pyxrain specified but adapter unavailable", flush=True)
                                continue
                            try:
                                m = tf.getmember(name)
                            except KeyError:
                                continue
                            ef = tf.extractfile(m)
                            if ef is None:
                                continue
                            gz_bytes = ef.read()
                            decoded = pyxrain_decode_gz(gz_bytes)
                            if decoded is None:
                                continue
                            frame, meta = decoded  # type: ignore
                            # frame already float mm/h with NaN; ignore qf_mask (not exposed by PyXRAIN)
                        else:
                            frame = read_member_frame_from_tar(tf, name, cx16=cx16, qf_mask=qf_mask, header_len=local_header, shape_hw=local_shape)
                        if frame is None:
                            continue
                        frame_cache[name] = frame
                    if station_xy_shape_key != frame.shape:
                        station_xy_shape = get_station_xy(frame.shape)
                        station_xy_shape_key = frame.shape
                    coords = station_xy_shape if station_xy_shape is not None else get_station_xy(frame.shape)
                    for si in slot_list:
                        # 各観測所についてこのスロットのAMeDASが有効なら評価
                        for ci, ((prec, block), (x, y)) in enumerate(zip(station_keys, coords)):
                            rain = am_series[(prec, block)][si]
                            if np.isnan(rain):
                                continue
                            # determine categories for this observed rain value
                            try:
                                rval = float(rain)
                            except Exception:
                                continue
                            cats = []
                            if rval == 0.0:
                                cats.append(0)
                            if rval >= 0.1 and rval < 3.0:
                                cats.append(1)
                            if rval >= 3.0 and rval < 10.0:
                                cats.append(2)
                            if rval >= 10.0:
                                cats.append(3)
                            # always include 'all' category
                            cats.append(4)

                            for nb, ki in nb_index.items():
                                # cx16 の場合はフレームが mm/h(float) なので nodata=None で NaN のみ除外
                                val = neighborhood_values(frame, x, y, mode=nb, nodata=(None if cx16 else nodata))
                                if np.isnan(val):
                                    continue
                                mmh = float(val) if cx16 else (val * scale + offset)
                                err = abs(mmh - float(rval))
                                for cat in cats:
                                    local_counts[ki, ci, cat] += 1
                                    local_sum_abs[ki, ci, cat] += err
                                    local_sum_sq[ki, ci, cat] += err * err
        return ri, local_counts, local_sum_abs, local_sum_sq

    # 地域ごとに処理（workers>1ならスレッド並列）
    if workers and workers > 1 and len(jobs_by_region) > 1:
        print(f"[parallel] processing regions with {workers} workers", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_process_region, ri) for ri in range(len(jobs_by_region))]
            for fut in as_completed(futures):
                _, lc, la, ls = fut.result()
                counts[:] += lc
                sum_abs[:] += la
                sum_sq[:] += ls
    else:
        for ri in range(len(jobs_by_region)):
            _, lc, la, ls = _process_region(ri)
            counts[:] += lc
            sum_abs[:] += la
            sum_sq[:] += ls

    # 出力（カテゴリ別カラムを追加）
    cols = ['prec_no','block_no','station_name']
    for nb in neighbors_list:
        for ci_cat, cname in enumerate(cat_names):
            cols += [f'count_{nb}_{cname}', f'MAE_{nb}_{cname}', f'RMSE_{nb}_{cname}']
    cols += ['best_by_MAE','best_by_RMSE']
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ci, st in enumerate(stations):
            row = {'prec_no': st.prec_no, 'block_no': st.block_no, 'station_name': st.name}
            picks = []
            for nb, ki in nb_index.items():
                # compute per-category metrics and also a combined MAE for picking best
                pick_mae = float('nan')
                pick_rmse = float('nan')
                pick_sum_abs = 0.0
                pick_sum_cnt = 0
                pick_sum_sq = 0.0
                for cat in range(Nc):
                    cnt = int(counts[ki, ci, cat])
                    if cnt > 0:
                        mae = float(sum_abs[ki, ci, cat] / cnt)
                        rmse = float((sum_sq[ki, ci, cat] / cnt) ** 0.5)
                    else:
                        mae = float('nan'); rmse = float('nan')
                    row[f'count_{nb}_{cat_names[cat]}'] = cnt
                    row[f'MAE_{nb}_{cat_names[cat]}'] = mae
                    row[f'RMSE_{nb}_{cat_names[cat]}'] = rmse
                    # accumulate for overall pick (use 'all' category for pick if present)
                    if cat == Nc-1 and cnt > 0:
                        pick_mae = mae
                        pick_rmse = rmse
                    if cnt > 0:
                        pick_sum_abs += float(sum_abs[ki, ci, cat])
                        pick_sum_sq += float(sum_sq[ki, ci, cat])
                        pick_sum_cnt += cnt
                if pick_sum_cnt > 0:
                    # global mae across categories (weighted by counts)
                    pick_mae = pick_sum_abs / pick_sum_cnt
                    pick_rmse = (pick_sum_sq / pick_sum_cnt) ** 0.5
                if not (np.isnan(pick_mae) or np.isnan(pick_rmse)):
                    picks.append((nb, pick_mae, pick_rmse))
            if picks:
                row['best_by_MAE'] = min(picks, key=lambda t:(t[1], t[2]))[0]
                row['best_by_RMSE'] = min(picks, key=lambda t:t[2])[0]
            else:
                row['best_by_MAE'] = ''
                row['best_by_RMSE'] = ''
            w.writerow(row)
        # 最後に全観測所の平均を1行で出力（カテゴリ・neighbor別）
        summary = {'prec_no': 'ALL', 'block_no': '', 'station_name': 'ALL_STATIONS'}
        for nb, ki in nb_index.items():
            for cat in range(Nc):
                cnt = int(counts[ki, :, cat].sum())
                if cnt > 0:
                    mae = float(sum_abs[ki, :, cat].sum() / cnt)
                    rmse = float((sum_sq[ki, :, cat].sum() / cnt) ** 0.5)
                else:
                    mae = float('nan'); rmse = float('nan')
                summary[f'count_{nb}_{cat_names[cat]}'] = cnt
                summary[f'MAE_{nb}_{cat_names[cat]}'] = mae
                summary[f'RMSE_{nb}_{cat_names[cat]}'] = rmse
        summary['best_by_MAE'] = ''
        summary['best_by_RMSE'] = ''
        w.writerow(summary)
    print(f"[done] wrote {len(stations)} rows -> {out}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Evaluate best neighbor strategy by batching region/time')
    ap.add_argument('--stations-json', type=Path, required=True)
    ap.add_argument('--tenmin-dir', type=Path, default=Path('JMA/tenmin_all'))
    ap.add_argument('--region-dirs', type=Path, nargs='+', required=True)
    ap.add_argument('--start', type=str, required=True)
    ap.add_argument('--end', type=str, required=True)
    ap.add_argument('--neighbors', nargs='+', choices=['n1','n4','n8','n4ring','n4corners'], default=['n1','n4','n8'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--nodata', type=int, default=128)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--offset', type=float, default=0.0)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only-prec', type=int, nargs='*', default=None)
    ap.add_argument('--only-block', type=int, nargs='*', default=None)
    ap.add_argument('--cx16', action='store_true', help='Use composite-cx 16bit decoding (QF+rain).')
    ap.add_argument('--qf-mask', type=int, default=0, help='Bit mask to require in QF (e.g., 8 for bit3). 0 to disable.')
    ap.add_argument('--pyxrain', action='store_true', help='Use PyXRAIN decoder (overrides header inference; qf-mask ignored).')
    args = ap.parse_args()

    stations_map = load_stations_from_json(args.stations_json)
    if args.only_prec:
        stations_map = {k:v for k,v in stations_map.items() if k[0] in set(args.only_prec)}
    if args.only_block:
        stations_map = {k:v for k,v in stations_map.items() if k[1] in set(args.only_block)}
    stations = list(stations_map.values())

    start = datetime.strptime(args.start, '%Y-%m-%d')
    end = datetime.strptime(args.end, '%Y-%m-%d') + timedelta(days=1) - timedelta(seconds=1)

    print(f"[setup] stations={len(stations)} neighbors={','.join(args.neighbors)} period={args.start}..{args.end}")
    print(f"[setup] regions: {', '.join(map(str, args.region_dirs))}")
    if args.pyxrain:
        print("[setup] decoder=PyXRAIN (qf-mask disabled)")
        if args.qf_mask:
            print("[warn] qf-mask specified but ignored in PyXRAIN mode", flush=True)

    evaluate_region_time(
        stations=stations,
        tenmin_dir=args.tenmin_dir,
        region_dirs=list(args.region_dirs),
        start=start,
        end=end,
        neighbors_list=list(args.neighbors),
        nodata=args.nodata,
        scale=args.scale,
        offset=args.offset,
        workers=args.workers,
        out=args.out,
        cx16=args.cx16,
    qf_mask=(0 if args.pyxrain else args.qf_mask),
    pyxrain=args.pyxrain,
    )


if __name__ == '__main__':
    raise SystemExit(main())
