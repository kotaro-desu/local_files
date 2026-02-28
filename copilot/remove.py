#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colab_restore_private.py

軽量版: private アカウント用に特化した Colab 実行スクリプト。
目的:
 - マッピングに基づき、日付フォルダをフォルダ単位で移動する (ファイル単位のスキャンはしない)
 - マッピング内で未配置 (suggested_location_name が空) ではない行を処理
 - フォルダが空（サブフォルダ含め非フォルダファイルが存在しない）ならゴミ箱へ移動する
 - フォルダにファイルが存在するなら、日付のサフィックスを除去してリネーム後に目的地へ移動する

使い方 (Colab):
  - マッピング CSV/JSON と client secret / token は次のディレクトリに置く想定:
    /content/drive/MyDrive/XRAIN/yano/colab/private
  - 例: マッピングは recovery_mapping.*.plan.csv など
  - 実行例:
      from google.colab import drive, auth
      auth.authenticate_user()
      drive.mount('/content/drive')
      !python colab_restore_private.py

設定はファイル上部の定数を編集、または環境変数で上書きできます。

注意: 実行は破壊的（ゴミ箱へ移動／フォルダ移動）なので実行前に確認を求めます。
"""
from __future__ import annotations
import os
import sys
import csv
import json
import time
import random
import threading
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

try:
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    import google.auth
    from google.auth.exceptions import RefreshError
    try:
        from google.oauth2.credentials import Credentials as OAuthCredentials
    except Exception:
        OAuthCredentials = None
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except Exception:
        InstalledAppFlow = None
except ImportError:
    print('[ERROR] google-api-python-client が見つかりません。Colab 上で pip install してください。')
    sys.exit(1)

# ========== Config (編集または環境変数で上書き可能) ============
PRIVATE_BASE = '/content/drive/MyDrive/XRAIN/yano/colab/private'
MAPPING_DIR = os.environ.get('PRIVATE_MAPPING_DIR', PRIVATE_BASE)
# 自動検出: recovery_mapping.*.plan.csv / *.plan.csv を優先
DEFAULT_DEST_BASE = os.environ.get('PRIVATE_DEST_BASE', '/content/drive/MyDrive/XRAIN/yano/wni_all_image_final')
CLIENT_SECRET_FILE = os.environ.get('PRIVATE_CLIENT_SECRET', os.path.join(PRIVATE_BASE, 'privete.account.json'))
OAUTH_TOKEN_CACHE = os.environ.get('PRIVATE_TOKEN_FILE', os.path.join(PRIVATE_BASE, 'token_private.json'))
SCOPES = ['https://www.googleapis.com/auth/drive']

FOLDER_MIME = 'application/vnd.google-apps.folder'
DATE_NAME_WITH_DUP_RE = re.compile(r"^(20\d{2}-\d{2}-\d{2})(?: \(\d+\))?$")

PERFORM_ACTIONS = os.environ.get('PRIVATE_PERFORM', '0') == '1'  # 確認を省く場合は env で 1 をセット
# 処理上限 (テスト用). 0=無制限
PRIVATE_LIMIT = int(os.environ.get('PRIVATE_LIMIT', '0'))
# 進捗表示頻度 / 中間レポート書き出し頻度
PROGRESS_EVERY = int(os.environ.get('PRIVATE_PROGRESS_EVERY', '10'))
WRITE_REPORT_EVERY = int(os.environ.get('PRIVATE_WRITE_REPORT_EVERY', '50'))


@dataclass
class MappingRow:
    child_id: str
    child_name: str
    suggested_location_name: str


def _find_mapping_file(directory: str) -> Optional[str]:
    # 優先パターン
    patterns = ['recovery_mapping.*.plan.csv', '*.plan.csv', 'recovery_mapping.*.csv', '*.csv', '*.json']
    import glob
    for pat in patterns:
        matches = glob.glob(os.path.join(directory, pat))
        if matches:
            # 優先: plan を含むファイル
            matches_sorted = sorted(matches)
            for m in matches_sorted:
                if '.plan.' in os.path.basename(m) or m.endswith('.plan.csv'):
                    return m
            return matches_sorted[0]
    return None


def load_mapping(path: str) -> List[MappingRow]:
    rows: List[MappingRow] = []
    if not path or not os.path.exists(path):
        return rows
    if path.lower().endswith('.csv'):
        with open(path, 'r', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for line in r:
                cid = (line.get('child_id') or line.get('id') or line.get('childId'))
                loc = (line.get('suggested_location_name') or line.get('suggested_location') or line.get('location'))
                if not cid or not loc:
                    continue
                rows.append(MappingRow(child_id=cid.strip(), child_name=(line.get('child_name') or '').strip(), suggested_location_name=loc.strip()))
    else:
        # JSON: list of objects
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for obj in data:
                cid = obj.get('child_id') or obj.get('id')
                loc = obj.get('suggested_location_name') or obj.get('suggested_location') or obj.get('location')
                if not cid or not loc:
                    continue
                rows.append(MappingRow(child_id=str(cid).strip(), child_name=str(obj.get('child_name','')).strip(), suggested_location_name=str(loc).strip()))
    return rows


def strip_date_suffix(name: str) -> str:
    m = DATE_NAME_WITH_DUP_RE.match(name)
    return m.group(1) if m else name


def _load_cached_token():
    if not OAuthCredentials:
        return None
    if not OAUTH_TOKEN_CACHE or not os.path.exists(OAUTH_TOKEN_CACHE):
        return None
    try:
        data = json.load(open(OAUTH_TOKEN_CACHE, 'r'))
        return OAuthCredentials.from_authorized_user_info(data, SCOPES)
    except Exception:
        return None


def get_drive_credentials():
    creds = _load_cached_token()
    if creds and creds.valid:
        print('[AUTH] reuse cached token')
        return creds
    # Colab authenticate_user チェック
    in_colab = 'google.colab' in sys.modules
    if in_colab:
        try:
            from google.colab import auth as colab_auth
            colab_auth.authenticate_user()
            creds2, _ = google.auth.default(scopes=SCOPES)
            if creds2 and creds2.valid:
                print('[AUTH] colab default creds OK')
                return creds2
        except Exception:
            pass
    try:
        creds3, _ = google.auth.default(scopes=SCOPES)
        if creds3 and creds3.valid:
            print('[AUTH] google.auth.default')
            return creds3
        if creds3 and hasattr(creds3, 'refresh'):
            creds3.refresh(google.auth.transport.requests.Request())
            if creds3.valid:
                return creds3
    except Exception:
        pass
    # InstalledAppFlow
    if not InstalledAppFlow:
        print('[AUTH][ERROR] InstalledAppFlow unavailable')
        return None
    if not os.path.exists(CLIENT_SECRET_FILE):
        print(f'[AUTH][ERROR] client_secret not found: {CLIENT_SECRET_FILE}')
        return None
    try:
        flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, scopes=SCOPES)
        in_colab = 'google.colab' in sys.modules
        if in_colab:
            creds4 = flow.run_console()
        else:
            creds4 = flow.run_local_server(open_browser=True, port=0)
        # save minimal cache
        try:
            with open(OAUTH_TOKEN_CACHE, 'w', encoding='utf-8') as f:
                json.dump({'token': creds4.token, 'refresh_token': getattr(creds4, 'refresh_token', None), 'client_id': getattr(creds4, 'client_id', None), 'client_secret': getattr(creds4, 'client_secret', None), 'scopes': creds4.scopes}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        return creds4
    except Exception as e:
        print('[AUTH][ERROR]', e)
        return None


class DriveHelper:
    def __init__(self, drive_service):
        self.drive = drive_service

    def api_call(self, func):
        # minimal wrapper
        res = func()
        if hasattr(res, 'execute'):
            return res.execute()
        return res

    def get_root_id(self) -> str:
        return self.api_call(lambda: self.drive.files().get(fileId='root', fields='id'))['id']

    def resolve_path_segment(self, parent_id: str, name: str) -> Optional[str]:
        esc = name.replace("'", "\\'")
        q = f"'{parent_id}' in parents and name = '{esc}' and mimeType = '{FOLDER_MIME}' and trashed = false"
        data = self.api_call(lambda: self.drive.files().list(q=q, spaces='drive', fields='files(id,name)', pageSize=10))
        files = data.get('files', [])
        return files[0]['id'] if files else None

    def list_files_non_folder(self, parent_id: str) -> List[Dict[str, Any]]:
        res = []
        page_token = None
        while True:
            data = self.api_call(lambda: self.drive.files().list(q=f"'{parent_id}' in parents and mimeType!='{FOLDER_MIME}' and trashed=false", spaces='drive', fields='nextPageToken, files(id,name)', pageToken=page_token, pageSize=1000))
            res.extend(data.get('files', []))
            page_token = data.get('nextPageToken')
            if not page_token:
                break
        return res

    def iter_tree_files(self, folder_id: str):
        stack = [folder_id]
        while stack:
            fid = stack.pop()
            sub = self.api_call(lambda: self.drive.files().list(q=f"'{fid}' in parents and mimeType='{FOLDER_MIME}' and trashed=false", spaces='drive', fields='files(id,name)', pageSize=1000))
            for sf in sub.get('files', []):
                stack.append(sf['id'])
            files = self.api_call(lambda: self.drive.files().list(q=f"'{fid}' in parents and mimeType!='{FOLDER_MIME}' and trashed=false", spaces='drive', fields='files(id,name)', pageSize=1000))
            for f in files.get('files', []):
                yield f

    def trash_folder(self, folder_id: str) -> bool:
        self.api_call(lambda: self.drive.files().update(fileId=folder_id, body={'trashed': True}))
        # best-effort check
        return True

    def rename_item(self, file_id: str, new_name: str) -> bool:
        self.api_call(lambda: self.drive.files().update(fileId=file_id, body={'name': new_name}, fields='id,name'))
        return True

    def move_item(self, file_id: str, dest_parent_id: str) -> bool:
        meta = self.api_call(lambda: self.drive.files().get(fileId=file_id, fields='id, parents'))
        prev_parents = ','.join(meta.get('parents', []))
        self.api_call(lambda: self.drive.files().update(fileId=file_id, addParents=dest_parent_id, removeParents=prev_parents, fields='id,parents'))
        return True


def run():
    print('[START] colab_restore_private')
    if not os.path.exists('/content/drive/MyDrive'):
        print('[ERROR] /content/drive/MyDrive が存在しません。drive.mount を行ってください。')
        return
    mapping_file = _find_mapping_file(MAPPING_DIR)
    if not mapping_file:
        print(f'[ERROR] マッピングファイルが見つかりません: dir={MAPPING_DIR}')
        return
    print(f'[INFO] found mapping: {mapping_file}')
    rows = load_mapping(mapping_file)
    print(f'[INFO] loaded rows={len(rows)}')
    if not rows:
        print('[WARN] 対象行無し')
        return

    creds = get_drive_credentials()
    if not creds:
        print('[ERROR] 認証に失敗しました')
        return
    drive_service = build('drive', 'v3', credentials=creds)
    helper = DriveHelper(drive_service)

    # DEST_BASE を ID 解決
    if not DEFAULT_DEST_BASE.startswith('/content/drive/MyDrive'):
        print('[ERROR] DEFAULT_DEST_BASE は /content/drive/MyDrive 以下にある必要があります')
        return
    rel = DEFAULT_DEST_BASE.split('/content/drive/MyDrive/')[1].split('/')
    current_id = helper.get_root_id()
    for seg in rel:
        if not seg:
            continue
        cid = helper.resolve_path_segment(current_id, seg)
        if not cid:
            # 柔軟なフォールバック: グローバル検索（ショートカット対応）
            esc = seg.replace("'", "\\'")
            try:
                data = helper.api_call(lambda: helper.drive.files().list(
                    q=f"name = '{esc}' and trashed=false and (mimeType='application/vnd.google-apps.folder' or mimeType='application/vnd.google-apps.shortcut')",
                    fields="files(id,name,mimeType,parents,shortcutDetails(targetId,targetMimeType),driveId)",
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=True,
                    pageSize=50
                ))
                cands = data.get('files', [])
            except Exception as e:
                cands = []
                print(f'[FALLBACK-ERROR] global search failed seg={seg}: {e}')
            chosen = None
            if len(cands) == 1:
                chosen = cands[0]
            elif len(cands) > 1:
                # 優先: mimeType が folder のものを選ぶ
                folders = [c for c in cands if c.get('mimeType') == FOLDER_MIME]
                if len(folders) == 1:
                    chosen = folders[0]
                elif not folders and len(cands) == 1:
                    chosen = cands[0]
                else:
                    # まだ複数ある場合は最初の候補を使う（将来的に改善可）
                    chosen = cands[0]
            if chosen:
                if chosen.get('mimeType') == 'application/vnd.google-apps.shortcut':
                    det = chosen.get('shortcutDetails', {})
                    if det.get('targetMimeType') == FOLDER_MIME:
                        cid = det.get('targetId')
                        print(f"[FALLBACK] shortcut name={seg} targetFolderId={cid}")
                    else:
                        print(f"[FALLBACK] shortcut found but target not a folder: {seg}")
                        cid = None
                else:
                    cid = chosen.get('id')
                    print(f"[FALLBACK] global search resolved name={seg} id={cid}")
            if not cid:
                print(f'[ERROR] DEST path segment not found: {seg}')
                return
        current_id = cid
    dest_base_id = current_id
    print(f'[INFO] DEST_BASE_ID={dest_base_id}')

    # 事前確認サマリ
    to_delete = []
    to_move = []
    for r in rows:
        if not r.suggested_location_name:
            continue
        # skip if mapping suggests other location than our DEST base's children? We'll use suggested_location_name as folder under dest
        to_move.append(r)
    print(f'[PLAN] total_candidates={len(to_move)}')
    if not PERFORM_ACTIONS:
        ans = input('実行しますか？(y/N) -> ').strip().lower()
        if ans != 'y':
            print('中止しました')
            return
    else:
        # 確認省略モードの場合も一行出力しておく
        print('[INFO] actions will be performed (PRIVATE_PERFORM=1)')

    ts = time.strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(MAPPING_DIR, f'restore_private_run_{ts}')
    os.makedirs(out_dir, exist_ok=True)
    report = []

    total = len(to_move)
    if PRIVATE_LIMIT and PRIVATE_LIMIT > 0:
        total = min(total, PRIVATE_LIMIT)
        to_move = to_move[:total]
    print(f'[INFO] processing total={total}')
    sys.stdout.flush()

    for idx, r in enumerate(to_move, start=1):
        cid = r.child_id
        name = r.child_name
        base = strip_date_suffix(name)
        try:
            meta = helper.api_call(lambda: helper.drive.files().get(fileId=cid, fields='id, trashed, name'))
            if meta.get('trashed'):
                report.append({'child_id': cid, 'child_name': name, 'action': 'skip_trashed'})
                continue
        except Exception as e:
            report.append({'child_id': cid, 'child_name': name, 'action': 'skip_not_found', 'error': str(e)})
            continue
        # empty 判定: 再帰で非フォルダファイルがあるか
        has_non_folder = False
        for f in helper.iter_tree_files(cid):
            has_non_folder = True
            break
        if not has_non_folder:
            ok = helper.trash_folder(cid)
            report.append({'child_id': cid, 'child_name': name, 'action': 'trash_empty', 'ok': ok})
            if idx % PROGRESS_EVERY == 0 or idx == total:
                print(f'[PROGRESS] {idx}/{total} trashed_empty so_far={len(report)}')
                sys.stdout.flush()
            if idx % WRITE_REPORT_EVERY == 0 or idx == total:
                # 中間レポート
                try:
                    with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8') as f:
                        json.dump(report, f, ensure_ascii=False, indent=2)
                except Exception:
                    pass
            continue
        # else move whole folder under dest_base_id / suggested_location_name
        # resolve location folder under dest_base_id
        loc_name = r.suggested_location_name
        # find or create location folder (simple search)
        loc_id = None
        # list child folders of dest_base_id and match by name (small set expected)
        children = helper.api_call(lambda: helper.drive.files().list(q=f"'{dest_base_id}' in parents and mimeType='{FOLDER_MIME}' and trashed=false", spaces='drive', fields='files(id,name)', pageSize=1000))
        for c in children.get('files', []):
            if c.get('name') == loc_name:
                loc_id = c.get('id'); break
        if not loc_id:
            # create
            created = helper.api_call(lambda: helper.drive.files().create(body={'name': loc_name, 'mimeType': FOLDER_MIME, 'parents': [dest_base_id]}, fields='id,name'))
            loc_id = created.get('id')
        # rename if needed
        if name != base:
            try:
                helper.rename_item(cid, base)
            except Exception:
                pass
        # move
        try:
            helper.move_item(cid, loc_id)
            report.append({'child_id': cid, 'child_name': name, 'action': 'moved_whole_folder', 'dest_location': loc_name})
        except Exception as e:
            report.append({'child_id': cid, 'child_name': name, 'action': 'move_failed', 'error': str(e)})
        if idx % PROGRESS_EVERY == 0 or idx == total:
            print(f'[PROGRESS] {idx}/{total} processed so_far={len(report)}')
            sys.stdout.flush()
        if idx % WRITE_REPORT_EVERY == 0 or idx == total:
            try:
                with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8') as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

    # write final report (ensure dir exists)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('[DONE] report written to', out_dir)


if __name__ == '__main__':
    run()
