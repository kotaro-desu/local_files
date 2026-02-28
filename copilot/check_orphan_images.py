#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_orphan_images.py

MyDrive 直下に置かれた画像ファイルの親情報を調査するスクリプト。

目的:
 - MyDrive ルート直下の画像ファイル (例: 20250807052000.webp) を列挙
 - 各画像の親ディレクトリ情報 (日時ディレクトリ) を Drive API で取得
 - さらにその親の親ディレクトリ (場所ディレクトリ) を取得
 - 親情報が残っているかどうかを判定してレポート出力

使い方:
  python check_orphan_images.py

設定:
  - CLIENT_SECRET_FILE と TOKEN_FILE のパスを確認
  - 対象ディレクトリは MYDRIVE_ROOT (デフォルト: My Drive ルート)

出力:
  - orphan_images_report.json: 画像ごとの親情報を含むレポート
"""
from __future__ import annotations
import os
import sys
import json
import time
from typing import List, Dict, Any, Optional
from pathlib import Path

try:
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    import google.auth
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
except ImportError:
    print('[ERROR] google-api-python-client が見つかりません。pip install してください。')
    sys.exit(1)

# ========== Config ============
SCOPES = ['https://www.googleapis.com/auth/drive']
CLIENT_SECRET_FILE = os.environ.get('CLIENT_SECRET_FILE', './client_secret_28729390992-3hg6m5tntjfld6u8njqvsnsm6ahaob21.apps.googleusercontent.com.json')
TOKEN_FILE = os.environ.get('TOKEN_FILE', './token.json')

# 画像拡張子
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.gif', '.bmp', '.webp'}

# 対象ディレクトリ (My Drive ルート)
MYDRIVE_ROOT_NAME = 'My Drive'

# 処理上限 (0=無制限)
LIMIT = int(os.environ.get('LIMIT', '0'))


def load_credentials() -> Optional[Credentials]:
    """token.json から認証情報をロード。期限切れの場合はリフレッシュ。"""
    creds = None
    if os.path.exists(TOKEN_FILE):
        try:
            creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
        except Exception as e:
            print(f'[WARN] token load failed: {e}')
    
    if creds and creds.valid:
        return creds
    
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            # save refreshed token
            with open(TOKEN_FILE, 'w', encoding='utf-8') as f:
                f.write(creds.to_json())
            print('[AUTH] token refreshed')
            return creds
        except Exception as e:
            print(f'[WARN] token refresh failed: {e}')
    
    # 新規認証が必要な場合
    if os.path.exists(CLIENT_SECRET_FILE):
        try:
            from google_auth_oauthlib.flow import InstalledAppFlow
            flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
            with open(TOKEN_FILE, 'w', encoding='utf-8') as f:
                f.write(creds.to_json())
            print('[AUTH] new token obtained')
            return creds
        except Exception as e:
            print(f'[ERROR] auth flow failed: {e}')
            return None
    
    print(f'[ERROR] client_secret not found: {CLIENT_SECRET_FILE}')
    return None


class DriveHelper:
    def __init__(self, drive_service):
        self.drive = drive_service

    def api_call(self, func):
        res = func()
        if hasattr(res, 'execute'):
            return res.execute()
        return res

    def get_root_id(self) -> str:
        """My Drive ルートの ID を取得."""
        return self.api_call(lambda: self.drive.files().get(fileId='root', fields='id'))['id']

    def list_files_in_folder(self, folder_id: str, mime_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """フォルダ内のファイルを列挙 (ページング対応)."""
        results = []
        page_token = None
        q = f"'{folder_id}' in parents and trashed = false"
        if mime_filter:
            q += f" and mimeType = '{mime_filter}'"
        
        while True:
            try:
                data = self.api_call(lambda: self.drive.files().list(
                    q=q, spaces='drive', fields='nextPageToken, files(id,name,mimeType,parents)',
                    pageToken=page_token, pageSize=1000))
                results.extend(data.get('files', []))
                page_token = data.get('nextPageToken')
                if not page_token:
                    break
            except HttpError as e:
                print(f'[ERROR] list files failed: {e}')
                break
        return results

    def get_file_metadata(self, file_id: str) -> Optional[Dict[str, Any]]:
        """ファイルのメタデータを取得 (parents 含む)."""
        try:
            return self.api_call(lambda: self.drive.files().get(
                fileId=file_id, fields='id,name,mimeType,parents,trashed', supportsAllDrives=True))
        except HttpError as e:
            print(f'[WARN] get metadata failed for {file_id}: {e}')
            return None

    def get_parent_chain(self, file_id: str, max_depth: int = 5) -> List[Dict[str, Any]]:
        """ファイルの親ディレクトリチェーンを取得 (最大 max_depth 階層)."""
        chain = []
        current_id = file_id
        for _ in range(max_depth):
            meta = self.get_file_metadata(current_id)
            if not meta:
                break
            chain.append({
                'id': meta['id'],
                'name': meta['name'],
                'mimeType': meta.get('mimeType', ''),
                'trashed': meta.get('trashed', False)
            })
            parents = meta.get('parents', [])
            if not parents:
                break
            current_id = parents[0]  # 最初の親を辿る
        return chain


def is_image_file(name: str) -> bool:
    ext = Path(name).suffix.lower()
    return ext in IMAGE_EXTS


def is_date_folder(name: str) -> bool:
    """日時フォルダ名 (YYYY-MM-DD 形式) かどうかを判定."""
    import re
    return bool(re.match(r'^20\d{2}-\d{2}-\d{2}$', name))


def analyze_image(helper: DriveHelper, image: Dict[str, Any]) -> Dict[str, Any]:
    """画像ファイルの親情報を解析."""
    image_id = image['id']
    image_name = image['name']
    
    # 親チェーンを取得 (画像 -> 親1 -> 親2 -> ...)
    chain = helper.get_parent_chain(image_id)
    
    result = {
        'image_id': image_id,
        'image_name': image_name,
        'has_parent_info': len(chain) > 1,  # 画像自身以外に親がいるか
        'parent_chain': []
    }
    
    # chain[0] は画像自身なのでスキップ、chain[1] 以降が親
    if len(chain) > 1:
        for i, parent in enumerate(chain[1:], start=1):
            parent_info = {
                'level': i,
                'id': parent['id'],
                'name': parent['name'],
                'mimeType': parent['mimeType'],
                'trashed': parent['trashed'],
                'is_date_folder': is_date_folder(parent['name'])
            }
            result['parent_chain'].append(parent_info)
    
    # 判定: 日時ディレクトリと場所ディレクトリの特定
    date_folder = None
    location_folder = None
    
    for parent in result['parent_chain']:
        if parent['is_date_folder'] and date_folder is None:
            date_folder = parent
        elif date_folder and location_folder is None:
            # 日時フォルダの次の親が場所フォルダ候補
            location_folder = parent
            break
    
    result['date_folder'] = date_folder
    result['location_folder'] = location_folder
    result['has_date_parent'] = date_folder is not None
    result['has_location_parent'] = location_folder is not None
    
    return result


def run():
    print('[START] check_orphan_images')
    
    creds = load_credentials()
    if not creds:
        print('[ERROR] 認証に失敗しました')
        return
    
    drive_service = build('drive', 'v3', credentials=creds)
    helper = DriveHelper(drive_service)
    
    # My Drive ルート ID 取得
    root_id = helper.get_root_id()
    print(f'[INFO] My Drive root ID: {root_id}')
    
    # ルート直下のファイルを列挙
    print('[INFO] listing files in My Drive root...')
    files = helper.list_files_in_folder(root_id)
    print(f'[INFO] found {len(files)} items in root')
    
    # 画像ファイルのみフィルタ
    images = [f for f in files if is_image_file(f['name'])]
    print(f'[INFO] found {len(images)} image files')
    
    if not images:
        print('[WARN] 画像ファイルが見つかりませんでした')
        return
    
    # 処理上限適用
    total = len(images)
    if LIMIT and LIMIT > 0:
        total = min(total, LIMIT)
        images = images[:total]
    print(f'[INFO] processing {total} images')
    
    # 各画像の親情報を解析
    results = []
    for idx, img in enumerate(images, start=1):
        print(f'[PROGRESS] {idx}/{total} analyzing {img["name"]}...')
        analysis = analyze_image(helper, img)
        results.append(analysis)
        if idx % 10 == 0 or idx == total:
            print(f'  -> processed {idx}/{total}')
    
    # レポート出力
    ts = time.strftime('%Y%m%d_%H%M%S')
    out_file = f'orphan_images_report_{ts}.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f'[DONE] report written to {out_file}')
    
    # サマリ
    has_date = sum(1 for r in results if r['has_date_parent'])
    has_location = sum(1 for r in results if r['has_location_parent'])
    orphans = sum(1 for r in results if not r['has_parent_info'])
    
    print('\n[SUMMARY]')
    print(f'  Total images:               {len(results)}')
    print(f'  Has parent info:            {len(results) - orphans}')
    print(f'  Has date folder parent:     {has_date}')
    print(f'  Has location folder parent: {has_location}')
    print(f'  Orphans (no parent):        {orphans}')


if __name__ == '__main__':
    run()
