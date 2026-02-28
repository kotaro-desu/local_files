#!/usr/bin/env python3
"""Sample images from unmapped date folders and from locations under wni_all_image_final.

Usage (Colab):
  from google.colab import drive, auth
  auth.authenticate_user()
  drive.mount('/content/drive')
  python sample_images.py

Outputs:
  ./sampled_images/date_folder_samples/...
  ./sampled_images/location_samples/...
  ./sampled_images/date_samples.json
  ./sampled_images/location_samples.json

The script expects Application Default Credentials to be available in the environment
(e.g. after `google.colab.auth.authenticate_user()` in Colab).
"""

import os
import sys
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

try:
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
except Exception as e:
    raise RuntimeError("Google API libraries not found. In Colab run: !pip install google-api-python-client google-auth")

# Config (edit if needed)
MAPPING_FILE = os.environ.get('GDRIVE_MAPPING_FILE', '/content/drive/MyDrive/yano/colab/recovery_mapping.skipped_resolved.still_skipped.json')
DEST_BASE_PATH = os.environ.get('DEST_BASE_PATH', '/content/drive/MyDrive/yano/wni_all_image_final')
# Where to also place copies in the mounted MyDrive (under yano/colab).
# If running in Colab and Drive is mounted, files will be copied here as well.
TARGET_DRIVE_DIR = os.environ.get('COLAB_TARGET_DIR', '/content/drive/MyDrive/yano/colab/sampled_images')
OUT_DIR = Path('./sampled_images')
DATE_DIR = OUT_DIR / 'date_folder_samples'
LOC_DIR = OUT_DIR / 'location_samples'

OUT_DIR.mkdir(parents=True, exist_ok=True)
DATE_DIR.mkdir(parents=True, exist_ok=True)
LOC_DIR.mkdir(parents=True, exist_ok=True)
try:
    Path(TARGET_DRIVE_DIR).mkdir(parents=True, exist_ok=True)
    Path(TARGET_DRIVE_DIR, 'unmapped_dates').mkdir(parents=True, exist_ok=True)
    Path(TARGET_DRIVE_DIR, 'wni_all_image_final_samples').mkdir(parents=True, exist_ok=True)
except Exception:
    # If drive not mounted or not writable, ignore — script will still save locally
    pass

TIME_TARGET = datetime.strptime('12:00', '%H:%M').time()
TIME_WINDOW_MIN = 60  # +/- minutes
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tif', '.tiff', '.webp'}


def get_drive_service():
    # Try Application Default Credentials first
    creds = None
    try:
        creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
    except Exception:
        creds = None

    # If running in Colab, try interactive authenticate_user() to populate ADC
    if not creds or not getattr(creds, 'valid', True):
        try:
            if 'google.colab' in sys.modules:
                from google.colab import auth as colab_auth  # type: ignore
                colab_auth.authenticate_user()
                creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
        except Exception:
            creds = creds or None

    # Fallback: service account file provided via GOOGLE_APPLICATION_CREDENTIALS or GDRIVE_TOKEN_FILE
    if not creds or not getattr(creds, 'valid', True):
        sa_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS') or os.environ.get('GDRIVE_TOKEN_FILE')
        if sa_path and os.path.exists(sa_path):
            try:
                from google.oauth2.service_account import Credentials as SA_Creds  # type: ignore
                creds = SA_Creds.from_service_account_file(sa_path, scopes=['https://www.googleapis.com/auth/drive'])
            except Exception:
                creds = None

    if not creds:
        raise RuntimeError(
            'Failed to obtain Google credentials. In Colab: run "from google.colab import auth; auth.authenticate_user()" and mount Drive;'
            ' or set GOOGLE_APPLICATION_CREDENTIALS to a service account JSON.'
        )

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
        # try to parse HHMM from filename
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
        out_path = DATE_DIR / f"{fid}_{safe}"
        try:
            download_file(drive, pick['id'], out_path)
            # Also copy into target drive folder if available
            try:
                tgt = Path(TARGET_DRIVE_DIR) / 'unmapped_dates' / out_path.name
                shutil.copy2(out_path, tgt)
            except Exception:
                pass
            out.append({'folder_id': fid, 'folder_name': c.get('name'), 'file_id': pick['id'], 'file_name': pick.get('name'), 'local_path': str(out_path)})
            print(f"[DATE] saved {out_path}")
        except Exception as e:
            print(f"[ERR] download date {fid}: {e}")
    return out


def resolve_path_to_id(drive, path: str) -> Optional[str]:
    # Accept several forms:
    #  - /content/drive/MyDrive/dir/sub
    #  - /content/drive/MyDrive/dir/sub/
    #  - MyDrive/dir/sub
    #  - dir/sub
    #  - a folder ID (no slash)
    if not path:
        return None
    # if it looks like a folder ID (no slash, short-ish), return as-is
    if '/' not in path and len(path) > 8:
        return path

    rel = None
    if path.startswith('/content/drive/MyDrive/'):
        rel = path.split('/content/drive/MyDrive/')[1].strip('/').split('/')
    elif '/MyDrive/' in path:
        # handles cases like '/mnt/.../MyDrive/...'
        rel = path.split('/MyDrive/')[1].strip('/').split('/')
    elif path.startswith('MyDrive/'):
        rel = path.split('MyDrive/')[1].strip('/').split('/')
    else:
        # assume it's a relative path under MyDrive
        rel = path.strip('/').split('/')

    current = drive.files().get(fileId='root', fields='id').execute().get('id')
    for seg in rel:
        if not seg:
            continue
        # escape single quotes in the name for the query
        seg_esc = seg.replace("'", "\\'")
        q = f"'{current}' in parents and name = '{seg_esc}' and mimeType = 'application/vnd.google-apps.folder' and trashed=false"
        # Useful debug: if resolution fails, prints can help (kept minimal)
        try:
            resp = drive.files().list(q=q, supportsAllDrives=True, includeItemsFromAllDrives=True, spaces='drive', fields='files(id,name)', pageSize=10).execute()
        except Exception:
            # try a looser match (name contains) as a fallback
            q2 = f"'{current}' in parents and name contains '{seg_esc}' and mimeType = 'application/vnd.google-apps.folder' and trashed=false"
            resp = drive.files().list(q=q2, supportsAllDrives=True, includeItemsFromAllDrives=True, spaces='drive', fields='files(id,name)', pageSize=10).execute()
        files = resp.get('files', [])
        if not files:
            # failed to find this segment under current parent
            return None
        current = files[0]['id']
    return current


def sample_locations(drive, dest_base_path: str) -> List[Dict]:
    # If the destination base is a mounted MyDrive path, use local filesystem scanning
    out: List[Dict] = []
    if dest_base_path and dest_base_path.startswith('/content/drive/MyDrive/') and os.path.exists(dest_base_path):
        for child in sorted(os.listdir(dest_base_path)):
            loc_dir = os.path.join(dest_base_path, child)
            if not os.path.isdir(loc_dir):
                continue
            # collect image files under this location recursively
            img_files_fs = []
            for root, _, files in os.walk(loc_dir):
                for fn in files:
                    if Path(fn).suffix.lower() in IMAGE_EXTS:
                        full = os.path.join(root, fn)
                        try:
                            mtime = datetime.fromtimestamp(os.path.getmtime(full))
                        except Exception:
                            mtime = None
                        img_files_fs.append({'path': full, 'name': fn, 'mtime': mtime})
            if not img_files_fs:
                continue
            # choose by filename time first, else by mtime
            def score_fs(f):
                name = f.get('name', '')
                m = re.search(r"(\d{2})[:_\-]?(\d{2})", name)
                if m:
                    try:
                        hh = int(m.group(1)); mm = int(m.group(2))
                        t = datetime.strptime(f"{hh:02d}:{mm:02d}", '%H:%M').time()
                        return abs((datetime.combine(datetime.today(), t) - datetime.combine(datetime.today(), TIME_TARGET)).total_seconds())
                    except Exception:
                        pass
                mt = f.get('mtime')
                if mt:
                    t = mt.time()
                    return abs((datetime.combine(datetime.today(), t) - datetime.combine(datetime.today(), TIME_TARGET)).total_seconds())
                return 24 * 3600

            img_files_fs.sort(key=score_fs)
            pick = img_files_fs[0]
            safe = re.sub(r"[^0-9A-Za-z._-]", '_', pick.get('name'))
            out_path = LOC_DIR / f"{child}_{safe}"
            try:
                shutil.copy2(pick['path'], out_path)
                # Also copy into target drive folder if available
                try:
                    tgt = Path(TARGET_DRIVE_DIR) / 'wni_all_image_final_samples' / out_path.name
                    shutil.copy2(out_path, tgt)
                except Exception:
                    pass
                out.append({'location_id': None, 'location_name': child, 'file_id': None, 'file_name': pick.get('name'), 'local_path': str(out_path)})
                print(f"[LOC] saved {out_path}")
            except Exception as e:
                print(f"[ERR] copy loc {child}: {e}")
        return out

    # Fallback: use Drive API as before
    base_id = resolve_path_to_id(drive, dest_base_path)
    if not base_id:
        print('[ERROR] cannot resolve dest base path')
        return []
    locs = []
    page_token = None
    while True:
        resp = drive.files().list(q=f"'{base_id}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false",
                                  supportsAllDrives=True, includeItemsFromAllDrives=True, spaces='drive', fields='nextPageToken, files(id,name)', pageToken=page_token, pageSize=1000).execute()
        locs.extend(resp.get('files', []))
        page_token = resp.get('nextPageToken')
        if not page_token:
            break
    for loc in locs:
        lid = loc['id']
        lname = loc.get('name')
        files = list(iter_files_recursive(drive, lid))
        img_files = [f for f in files if (f.get('mimeType','').startswith('image/') or Path(f.get('name','')).suffix.lower() in IMAGE_EXTS)]
        if not img_files:
            continue
        pick = choose_closest_to_noon(img_files)
        if not pick:
            continue
        safe = re.sub(r"[^0-9A-Za-z._-]", '_', pick.get('name'))
        out_path = LOC_DIR / f"{lname}_{pick.get('id')}_{safe}"
        try:
            download_file(drive, pick['id'], out_path)
            # Also copy into target drive folder if available
            try:
                tgt = Path(TARGET_DRIVE_DIR) / 'wni_all_image_final_samples' / out_path.name
                shutil.copy2(out_path, tgt)
            except Exception:
                pass
            out.append({'location_id': lid, 'location_name': lname, 'file_id': pick['id'], 'file_name': pick.get('name'), 'local_path': str(out_path)})
            print(f"[LOC] saved {out_path}")
        except Exception as e:
            print(f"[ERR] download loc {lid}: {e}")
    return out


def main():
    drive = get_drive_service()
    date_out = sample_date_folders(drive)
    loc_out = sample_locations(drive, DEST_BASE_PATH)
    with open(OUT_DIR / 'date_samples.json', 'w', encoding='utf-8') as f:
        json.dump(date_out, f, ensure_ascii=False, indent=2)
    with open(OUT_DIR / 'location_samples.json', 'w', encoding='utf-8') as f:
        json.dump(loc_out, f, ensure_ascii=False, indent=2)
    print('Done. outputs in', OUT_DIR)


if __name__ == '__main__':
    main()
