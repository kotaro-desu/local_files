#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
composite_cx の不足期間を公式 xrain-ls.py / xrain-dl.py を使って取得するダウンローダ。

認証（どちらか一方でOK）:
- ~/.netrc に DIAS 資格情報を格納する（machine xrain.diasjp.net login <USER> password <PASS>）。
- もしくは環境変数 DIAS_USER / DIAS_PASS を設定（本スクリプトが一時 netrc を生成して使用）。

保存先前提:
- 既存の保存先は xrain_data/composite_cx_{REGION}（REGION=HOKAIDO,TOHOKU,KANTO,CYUGOKU,KYUSYU,OKINAWA）。

挙動:
- 既存ディレクトリ内の data_part_*.tar を走査し coverage を表示。
- 指定期間 [--start, --end] の ID を xrain-ls.py で列挙し、チャンク分割して xrain-dl.py で data_part_{N}.tar を追記作成。
- 既存の最大 data_part_N の次番号から作成し、OS 引数長回避のため適度な CHUNK サイズで分割。
"""
import argparse
import os
import re
import subprocess
import tarfile
import tempfile
import stat
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

AREAS = ["HOKAIDO","TOHOKU","KANTO","CYUGOKU","KYUSYU","OKINAWA"]

RX_MEMBER = re.compile(r'-([0-9]{8})-([0-9]{4})-G[0-9]{3}-EL[0-9]{6}\.gz$')
RX_PART = re.compile(r'data_part_(\d+)\.tar$')

def list_tar_paths(region_dir: Path) -> List[Path]:
    return sorted(region_dir.glob('data_part_*.tar'))

def iter_ts_in_tar(tar_path: Path) -> Iterable[datetime]:
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            name = Path(m.name).name
            if not name.endswith('.gz'):
                continue
            mo = RX_MEMBER.search(name)
            if not mo:
                continue
            yield datetime.strptime(mo.group(1)+mo.group(2), '%Y%m%d%H%M')

def iter_member_ids_in_tar(tar_path: Path) -> Iterable[str]:
    """公式ls/dlのIDと同じ形式（tar内のメンバーパス）を返す想定。"""
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            if m.name.endswith('.gz'):
                yield m.name

def region_dir(area: str) -> Path:
    return Path(f'xrain_data/composite_cx_{area}')

def coverage_for_area(area: str) -> Tuple[Optional[datetime], Optional[datetime], int, int]:
    d = region_dir(area)
    tars = list_tar_paths(d)
    mn: Optional[datetime] = None
    mx: Optional[datetime] = None
    n = 0
    for tp in tars:
        for ts in iter_ts_in_tar(tp):
            n += 1
            if mn is None or ts < mn:
                mn = ts
            if mx is None or ts > mx:
                mx = ts
    return mn, mx, n, len(tars)

def next_part_index(d: Path) -> int:
    mx = 0
    for p in d.glob('data_part_*.tar'):
        m = RX_PART.search(p.name)
        if not m:
            continue
        mx = max(mx, int(m.group(1)))
    return mx + 1

def run_ls(ls_script: Path, area: str, start: str, end: str, netrc: Optional[Path], user: Optional[str]) -> List[str]:
    target = f'composite_cx/{area}'
    cmd = ['python3', str(ls_script), '-f', start, '-t', end, target]
    if netrc and Path(netrc).exists():
        cmd += ['-n', str(netrc)]
        # netrc を使う場合は -u は渡さない（公式スクリプト側がパスワード入力を要求するため）
    elif user:
        cmd += ['-u', user]
    out = subprocess.check_output(cmd, text=True)
    ids = [line.strip() for line in out.splitlines() if line.strip()]
    return ids

def run_dl(dl_script: Path, ids: List[str], output_tar: Path, netrc: Optional[Path], user: Optional[str]):
    cmd = ['python3', str(dl_script), '-o', str(output_tar)] + ids
    if netrc and Path(netrc).exists():
        cmd += ['-n', str(netrc)]
        # netrc を使う場合は -u は渡さない
    elif user:
        cmd += ['-u', user]
    subprocess.check_call(cmd)

def chunked(seq: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(seq), size):
        yield seq[i:i+size]

def main():
    ap = argparse.ArgumentParser(description='Download missing composite_cx data using official scripts')
    ap.add_argument('--areas', nargs='*', choices=AREAS, default=AREAS)
    ap.add_argument('--start', required=True, help='YYYY-MM-DDThh:mm')
    ap.add_argument('--end', required=True, help='YYYY-MM-DDThh:mm')
    ap.add_argument('--ls-script', type=Path, default=Path('xrain/xrain-download-script-3/xrain-ls.py'))
    ap.add_argument('--dl-script', type=Path, default=Path('xrain/xrain-download-script-3/xrain-dl.py'))
    ap.add_argument('--netrc', type=Path, default=None, help='Path to .netrc (machine xrain.diasjp.net ...)')
    ap.add_argument('--user', type=str, default=None, help='DIAS username (使うとパスワード入力が必要。非対話が必要なら netrc か --password を使用)')
    ap.add_argument('--password', type=str, default=None, help='DIAS password（--user とセットで指定。内部で一時 netrc を生成）')
    ap.add_argument('--chunk', type=int, default=500, help='IDs per tar to avoid long argv')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    print(f"[setup] areas={','.join(args.areas)} period={args.start}..{args.end} chunk={args.chunk}")

    # 認証の調整: 優先順位 = --netrc > (--user + --password or DIAS_USER/DIAS_PASS 環境変数) > --user(対話要求あり)
    temp_netrc: Optional[Path] = None
    netrc_path: Optional[Path] = args.netrc
    # --netrc が指定されてもファイルが無ければ無効化
    if netrc_path is not None and not netrc_path.exists():
        print(f"[warn] --netrc {netrc_path} not found. Falling back to defaults.")
        netrc_path = None
    user_arg: Optional[str] = args.user
    password_arg: Optional[str] = args.password
    if password_arg is None:
        # 環境変数から補完
        env_user = os.environ.get('DIAS_USER')
        env_pass = os.environ.get('DIAS_PASS')
        if env_user and env_pass:
            user_arg = env_user
            password_arg = env_pass
    # 明示指定が無い場合、ホームの ~/.netrc を自動検知
    if netrc_path is None:
        home_netrc = Path.home() / '.netrc'
        if home_netrc.exists():
            netrc_path = home_netrc

    if netrc_path is None and user_arg and password_arg:
        # 一時 netrc を生成（パーミッション 600）
        fd, tmp_path = tempfile.mkstemp(prefix='netrc_', text=True)
        os.close(fd)
        p = Path(tmp_path)
        with p.open('w', encoding='utf-8') as f:
            f.write(f"machine xrain.diasjp.net login {user_arg} password {password_arg}\n")
        os.chmod(p, 0o600)
        temp_netrc = p
        netrc_path = temp_netrc
        # 一時 netrc を使う場合は -u を渡さない
        user_arg = None

    # 最終的に認証手段が無いなら明示的に中断（非対話で止まらないように）
    if netrc_path is None and user_arg is None:
        print('[fatal] 認証情報が見つかりません。以下のいずれかを準備してください:')
        print('  - ~/.netrc に machine xrain.diasjp.net login <USER> password <PASS> を記載（権限 600）')
        print('  - 環境変数 DIAS_USER / DIAS_PASS を設定（本スクリプトが一時 netrc を生成）')
        print('  - あるいは --user と --password を指定')
        raise SystemExit(2)

    # coverage report
    for area in args.areas:
        mn, mx, n, t = coverage_for_area(area)
        print(f"[have] {area:8s} tars={t:2d} frames={n:6d} min={mn} max={mx}")

    for area in args.areas:
        print(f"[list] {area} {args.start}..{args.end}")
        try:
            ids = run_ls(args.ls_script, area, args.start, args.end, netrc_path, user_arg)
        except subprocess.CalledProcessError as e:
            print('[error] xrain-ls failed. 認証が必要です。以下を確認してください:')
            print('  - ~/.netrc に machine xrain.diasjp.net の login/password があるか（権限 600）')
            print('  - もしくは DIAS_USER/DIAS_PASS を環境変数で指定する（本スクリプトが一時 netrc を作成）')
            raise
        if not ids:
            print(f"[skip] {area} no ids")
            continue
        out_dir = region_dir(area)
        out_dir.mkdir(parents=True, exist_ok=True)
        # 既存IDの集合を作成して重複排除
        have: set[str] = set()
        for tp in list_tar_paths(out_dir):
            for mid in iter_member_ids_in_tar(tp):
                have.add(mid)
        ids = [i for i in ids if i not in have]
        if not ids:
            print(f"[ok  ] {area} already complete for requested period")
            continue
        part = next_part_index(out_dir)
        total = len(ids)
        print(f"[plan] {area} ids={total} -> chunk={args.chunk} parts≈{(total + args.chunk - 1)//args.chunk}")
        for ci, chunk in enumerate(chunked(ids, args.chunk), 1):
            out_tar = out_dir / f'data_part_{part}.tar'
            print(f"[dl ] {area} part={part} ({len(chunk)} ids) -> {out_tar}")
            if not args.dry_run:
                try:
                    run_dl(args.dl_script, chunk, out_tar, netrc_path, user_arg)
                except subprocess.CalledProcessError:
                    print('[error] xrain-dl failed. 認証や接続を確認してください。')
                    raise
            else:
                print("[dry] skip download")
            part += 1
    print("[done]")

    # 一時 netrc の掃除
    if temp_netrc is not None:
        try:
            temp_netrc.unlink()
        except Exception:
            pass

if __name__ == '__main__':
    main()
