#!/usr/bin/env python3
"""Self-contained runner for sampling images under WNI locations.

This script prefers scanning a mounted MyDrive path (local filesystem at
`/content/drive/MyDrive/...`). It copies images (never moves) into an
output directory and writes a JSON manifest of copied files.

Usage:
  python run_wni.py

Environment variables:
  DEST_BASE_PATH  Path to the base of XRAIN data (default: /content/drive/MyDrive/XRAIN/yano/)
  OUT_DIR         Where to write sampled images and manifest (default: auto under MyDrive or ./sampled_images)
"""
from pathlib import Path
import os
import json
import shutil
from typing import Dict, List
import re
import datetime

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}


def get_drive_service():
    """Try to return an authenticated Google Drive service client or None.

    This is a best-effort helper: in typical Colab use the mounted filesystem
    will be used and the Drive API is not required. Return None when a
    Drive client cannot be created quickly.
    """
    try:
        # Lazy import so non-Drive runs don't require the packages.
        import google.auth
        from googleapiclient.discovery import build

        creds, _ = google.auth.default()
        service = build('drive', 'v3', credentials=creds, cache_discovery=False)
        return service
    except Exception:
        # Try Colab auth flow if available
        try:
            from google.colab import auth as colab_auth

            colab_auth.authenticate_user()
            import google.auth
            from googleapiclient.discovery import build

            creds, _ = google.auth.default()
            service = build('drive', 'v3', credentials=creds, cache_discovery=False)
            return service
        except Exception:
            # Fall back to None; local filesystem scanning will be used when possible.
            return None


def copy_file_to_target(src_path: str, target_dir: Path) -> str:
    target_dir.mkdir(parents=True, exist_ok=True)
    src = Path(src_path)
    dest = target_dir / src.name
    try:
        shutil.copy2(str(src), str(dest))
        print(f'COPIED: {src} -> {dest}')
        return str(dest)
    except Exception as e:
        print(f'ERROR copying {src} -> {dest}: {e}')
        return ''


def sample_locations_local(dest_base: str, out_base: Path) -> Dict[str, List[str]]:
    """Scan a mounted filesystem path and copy image files grouped by location.

    The function walks dest_base recursively. Any directory that contains one
    or more image files becomes a "location". Copied files are placed under
    out_base/<location_relative_path>.
    """
    results: Dict[str, List[str]] = {}
    base = Path(dest_base)
    if not base.exists():
        print(f'dest base does not exist: {base}')
        return results

    for dirpath, dirnames, filenames in os.walk(base):
        images = [f for f in filenames if Path(f).suffix.lower() in IMAGE_EXTS]
        if not images:
            continue

        rel = Path(dirpath).relative_to(base)
        # Skip files that live directly in the base directory (these are often
        # aggregate images like *_all.png). Only consider subdirectories as
        # distinct locations.
        if rel == Path('.'):
            continue

        # location key: use the relative path with / replaced by __ for filesystem safety
        location_key = str(rel).replace(os.sep, '__') or 'root'
        target_dir = out_base / location_key
        copied = []
        for img in images:
            src = os.path.join(dirpath, img)
            outp = copy_file_to_target(src, target_dir)
            if outp:
                copied.append(outp)

        if copied:
            results[location_key] = copied

    return results


def choose_closest_to_noon(paths: List[str]) -> str:
    """Given a list of file paths, choose the path whose time is closest to 12:00.

    Attempt to parse HHMM from the filename. If parsing fails, fall back to the
    file's modification time. Comparison is based on time-of-day distance to 12:00.
    """
    def time_of_day_seconds(p: str) -> int:
        name = os.path.basename(p)
        m = re.search(r'(\d{2})(\d{2})', name)
        if m:
            hh = int(m.group(1))
            mm = int(m.group(2))
            return hh * 3600 + mm * 60
        try:
            ts = os.path.getmtime(p)
            dt = datetime.datetime.fromtimestamp(ts)
            return dt.hour * 3600 + dt.minute * 60 + dt.second
        except Exception:
            return 12 * 3600

    target = 12 * 3600
    best = None
    best_diff = None
    for p in paths:
        tod = time_of_day_seconds(p)
        diff = abs(tod - target)
        if best is None or diff < best_diff:
            best = p
            best_diff = diff
    return best or ''


def sample_wni_all(dest_base: str, out_base: Path) -> Dict[str, List[str]]:
    """Scan the `wni_all_image_final` subtree and pick one image per location.

    Expected layout: <dest_base>/wni_all_image_final/<location>/<date>/<images>
    For each <location> choose a single image closest to 12:00 and copy it to
    out_base/wni_all_image_final_samples/<location>/
    """
    results: Dict[str, List[str]] = {}
    base = Path(dest_base) / 'wni_all_image_final'
    if not base.exists():
        print(f'wni_all_image_final not found at: {base}')
        return results

    target_root = out_base / 'wni_all_image_final_samples'
    for loc in sorted(base.iterdir()):
        if not loc.is_dir():
            continue
        # collect image files under date subdirectories
        candidates: List[str] = []
        for date_dir in loc.iterdir():
            if not date_dir.is_dir():
                continue
            for f in date_dir.iterdir():
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    candidates.append(str(f))

        if not candidates:
            continue

        chosen = choose_closest_to_noon(candidates)
        if not chosen:
            continue

        location_key = loc.name
        dest_dir = target_root / location_key
        copied = copy_file_to_target(chosen, dest_dir)
        if copied:
            results[location_key] = [copied]

    return results


def sample_locations(drive_service, dest_base: str, out_base: Path) -> Dict[str, List[str]]:
    """Top-level sampler: prefer local filesystem; Drive API fallback is limited.

    drive_service is accepted for compatibility; when dest_base is not
    mounted this function currently cannot perform a full Drive API recursive
    scan (that logic lives in `sample_images.py` if you need it). In that
    case we return an empty result and a message.
    """
    # Prefer local mounted path
    if os.path.exists(dest_base):
        print('Using local filesystem scanning for', dest_base)
        return sample_locations_local(dest_base, out_base)

    # Fallback: attempt minimal Drive API usage if a client exists
    if drive_service is None:
        print('Drive base path not found and no Drive client available; cannot sample.')
        return {}

    print('Drive API fallback requested but not implemented in this lightweight runner.')
    print('If you need Drive API sampling, either mount MyDrive or use the full library version of this script.')
    return {}


def main():
    drive = get_drive_service()
    dest = os.environ.get('DEST_BASE_PATH', '/content/drive/MyDrive/XRAIN/yano/')

    # Choose OUT_DIR: prefer a MyDrive location under yano/colab when MyDrive is mounted
    env_out = os.environ.get('OUT_DIR')
    if env_out:
        out_dir = Path(env_out)
    else:
        if os.path.exists('/content/drive/MyDrive'):
            out_dir = Path('/content/drive/MyDrive/yano/colab/sampled_images')
        else:
            out_dir = Path('./sampled_images')

    out_dir.mkdir(parents=True, exist_ok=True)
    print('Writing samples to', out_dir)

    loc_out = sample_locations(drive, dest, out_dir)

    out_path = out_dir / 'location_samples_wni.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(loc_out, f, ensure_ascii=False, indent=2)
    print('Wrote', out_path)


if __name__ == '__main__':
    main()
