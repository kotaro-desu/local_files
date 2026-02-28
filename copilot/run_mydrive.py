#!/usr/bin/env python3
"""Run sampling for unmapped date-folders (uses Drive API).

Usage:
  python run_mydrive.py

This imports helpers from `sample_images.py` and writes `date_samples_mydrive.json` in ./sampled_images
"""
from pathlib import Path
import json

import os
import sys
import re
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

try:
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
except Exception:
    raise RuntimeError("Google API libraries not found. In Colab run: !pip install google-api-python-client google-auth")

# Config
MAPPING_FILE = os.environ.get('GDRIVE_MAPPING_FILE', '/content/drive/MyDrive/yano/colab/recovery_mapping.skipped_resolved.still_skipped.csv')
DEST_BASE_PATH = os.environ.get('DEST_BASE_PATH', '/content/drive/MyDrive/yano/wni_all_image_final')
TARGET_DRIVE_DIR = os.environ.get('COLAB_TARGET_DIR', '/content/drive/MyDrive/yano/colab/sampled_images')
OUT_DIR = Path('./sampled_images')  # kept for backward compatibility but not used for date saves
# target where to place date samples directly in MyDrive
DATE_DIR = Path(TARGET_DRIVE_DIR) / 'unmapped_dates'

try:
    DATE_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    # if drive not mounted or not writable, fallback to local sampled_images/date_folder_samples
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'date_folder_samples').mkdir(parents=True, exist_ok=True)
    DATE_DIR = OUT_DIR / 'date_folder_samples'

TIME_TARGET = datetime.strptime('12:00', '%H:%M').time()
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tif', '.tiff', '.webp'}


def get_drive_service():
    creds = None
    try:
        creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
    except Exception:
        creds = None
    if not creds or not getattr(creds, 'valid', True):
        try:
            if 'google.colab' in sys.modules:
                from google.colab import auth as colab_auth  # type: ignore
                colab_auth.authenticate_user()
                creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
        except Exception:
            creds = creds or None
    if not creds or not getattr(creds, 'valid', True):
        sa_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS') or os.environ.get('GDRIVE_TOKEN_FILE')
        if sa_path and os.path.exists(sa_path):
            try:
                from google.oauth2.service_account import Credentials as SA_Creds  # type: ignore
                creds = SA_Creds.from_service_account_file(sa_path, scopes=['https://www.googleapis.com/auth/drive'])
            except Exception:
                creds = None
    if not creds:
        raise RuntimeError('Failed to obtain Google credentials. In Colab: run "from google.colab import auth; auth.authenticate_user()" and mount Drive; or set GOOGLE_APPLICATION_CREDENTIALS to a service account JSON.')
    return build('drive', 'v3', credentials=creds, cache_discovery=False)


def parse_mapping(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    if path.lower().endswith('.json'):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                for k in ('plan', 'items', 'rows'):
                    if k in data and isinstance(data[k], list):
                        return data[k]
                out = []
                for v in data.values():
                    if isinstance(v, list):
                        out.extend([x for x in v if isinstance(x, dict)])
                return out
    elif path.lower().endswith('.csv'):
        import csv
        out = []
        with open(path, 'r', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                out.append(row)
        return out
    return []


def iter_files_recursive(drive, folder_id: str):
    stack = [folder_id]
    while stack:
        fid = stack.pop()
        page_token = None
        while True:
            resp = drive.files().list(q=f"'{fid}' in parents and trashed=false", supportsAllDrives=True, includeItemsFromAllDrives=True,
                                      spaces='drive', fields='nextPageToken, files(id,name,mimeType, createdTime, modifiedTime)', pageToken=page_token, pageSize=1000).execute()
            for f in resp.get('files', []):
                if f.get('mimeType') == 'application/vnd.google-apps.folder':
                    stack.append(f['id'])
                else:
                    yield f
            page_token = resp.get('nextPageToken')
            if not page_token:
                break


def choose_closest_to_noon(files: List[Dict]) -> Optional[Dict]:
    cand = []
    for f in files:
        name = f.get('name', '')
        tscore = None
        m = re.search(r"(\d{2})[:_\-]?(\d{2})", name)
        if m:
            try:
                hh = int(m.group(1)); mm = int(m.group(2))
                t = datetime.strptime(f"{hh:02d}:{mm:02d}", '%H:%M').time()
                dt = abs((datetime.combine(datetime.today(), t) - datetime.combine(datetime.today(), TIME_TARGET)).total_seconds())
                tscore = dt
            except Exception:
                tscore = None
        if tscore is None:
            ct = f.get('createdTime') or f.get('modifiedTime')
            if ct:
                try:
                    dtobj = datetime.fromisoformat(ct.replace('Z', '+00:00'))
                    t = dtobj.time()
                    dt = abs((datetime.combine(datetime.today(), t) - datetime.combine(datetime.today(), TIME_TARGET)).total_seconds())
                    tscore = dt
                except Exception:
                    tscore = None
        if tscore is None:
            tscore = 24 * 3600
        cand.append((tscore, f))
    if not cand:
        return None
    cand.sort(key=lambda x: x[0])
    return cand[0][1]


def download_file(drive, file_id: str, dest_path: Path):
    request = drive.files().get_media(fileId=file_id)
    fh = dest_path.open('wb')
    downloader = MediaIoBaseDownload(fh, request)
    done = False
    try:
        while not done:
            status, done = downloader.next_chunk()
    finally:
        fh.close()


def sample_date_folders(drive) -> List[Dict]:
    rows = parse_mapping(MAPPING_FILE)
    candidates = []
    for r in rows:
        sid = r.get('child_id') or r.get('id') or r.get('folder_id')
        name = r.get('child_name') or r.get('child') or r.get('name')
        suggested = r.get('suggested_location_name') or r.get('suggested_location') or r.get('location') or r.get('suggested_location_id')
        if not sid:
            continue
        if not suggested:
            candidates.append({'id': sid, 'name': name})
    out = []
    for idx, c in enumerate(candidates, 1):
        fid = c['id']
        files = list(iter_files_recursive(drive, fid))
        img_files = [f for f in files if (f.get('mimeType','').startswith('image/') or Path(f.get('name','')).suffix.lower() in IMAGE_EXTS)]
        if not img_files:
            continue
        pick = choose_closest_to_noon(img_files)
        if not pick:
            continue
        safe = re.sub(r"[^0-9A-Za-z._-]", '_', pick.get('name'))
        # prefer to write directly into DATE_DIR (which is under MyDrive if mounted)
        out_path = DATE_DIR / f"{fid}_{safe}"
        try:
            # ensure parent exists
            out_path.parent.mkdir(parents=True, exist_ok=True)
            download_file(drive, pick['id'], out_path)
            print(f"[DATE] saved {out_path}")
            out.append({'folder_id': fid, 'folder_name': c.get('name'), 'file_id': pick['id'], 'file_name': pick.get('name'), 'local_path': str(out_path)})
        except Exception as e:
            print(f"[ERR] download date {fid}: {e}")
    return out


def main():
    drive = get_drive_service()
    date_out = sample_date_folders(drive)
    # Write JSON next to the date images in TARGET_DRIVE_DIR
    out_path = Path(TARGET_DRIVE_DIR) / 'date_samples_mydrive.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(date_out, f, ensure_ascii=False, indent=2)
    print('Wrote', out_path)


if __name__ == '__main__':
    main()
