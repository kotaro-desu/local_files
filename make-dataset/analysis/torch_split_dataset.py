#!/usr/bin/env python3
"""
PyTorch Dataset for loading images listed in split CSVs from tar.gz archives.

- Reads train/val/test CSV produced by analysis/split_dataset.py
  columns: archive, original_name, labeled_name, location, timestamp, is_rain
- Loads images directly from tar.gz in M2/Image_data (no extraction)
- Returns (image, target) where target can be binary (is_rain) or regression (rainfall)
- Optional: join rainfall features from image_rain_labels.csv and compute max/mean

Example:
    from torch.utils.data import DataLoader
    from torchvision import transforms
    ds = TarSplitDataset(
        split_csv='/home/.../M2/Image_data_manifest_trial/train.csv',
        archive_dir='/home/.../M2/Image_data',
        manifest_csv='/home/.../M2/Image_data_manifest_trial/image_rain_labels.csv',
        target_mode='binary',   # or 'regression'
        regression_agg='max',   # 'max' or 'mean' over 9 rain_* columns
        transform=transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
        ])
    )
    loader = DataLoader(ds, batch_size=64, num_workers=4, shuffle=True)

Notes:
- Tar files are opened lazily per-process and cached while the Dataset object lives in the worker.
- If torchvision is missing, pass transform=None to get PIL.Image objects.
"""
from __future__ import annotations

import csv
import io
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, List

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore

RAIN_COLS = [
    "rain_T_left",
    "rain_T_center",
    "rain_T_right",
    "rain_M_left",
    "rain_M_center",
    "rain_M_right",
    "rain_B_left",
    "rain_B_center",
    "rain_B_right",
]


@dataclass
class Item:
    archive: str
    labeled_name: str
    original_name: str
    is_rain: int


class TarSplitDataset:
    def __init__(
        self,
        split_csv: str | Path,
        archive_dir: str | Path,
        transform=None,
        target_mode: str = "binary",  # 'binary' or 'regression'
        manifest_csv: Optional[str | Path] = None,
        regression_agg: str = "max",   # 'max' or 'mean'
    ) -> None:
        self.split_csv = Path(split_csv)
        self.archive_dir = Path(archive_dir)
        self.transform = transform
        self.target_mode = target_mode
        self.manifest_csv = Path(manifest_csv) if manifest_csv else None
        self.regression_agg = regression_agg

        assert self.split_csv.exists(), f"split csv not found: {self.split_csv}"
        # Load split rows
        self.items: List[Item] = []
        with self.split_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                archive = row.get("archive", "").strip()
                labeled_name = row.get("labeled_name", "").strip() or row.get("original_name", "").strip()
                original_name = row.get("original_name", "").strip()
                is_rain = int(row.get("is_rain", "0") or 0)
                if not archive or not labeled_name:
                    continue
                self.items.append(Item(archive=archive, labeled_name=labeled_name, original_name=original_name, is_rain=is_rain))
        # Build rainfall lookup if needed
        self.rain_lookup: Optional[Dict[str, Tuple[float, float]]] = None
        if self.target_mode == "regression":
            assert self.manifest_csv and Path(self.manifest_csv).exists(), "manifest_csv is required for regression"
            self.rain_lookup = self._build_rain_lookup_for_items(self.manifest_csv)
        # Per-process tar handle cache
        self._tars: Dict[str, tarfile.TarFile] = {}
        # Per-archive member index for quick getmember
        self._member_names: Dict[str, Dict[str, str]] = {}

    def __len__(self) -> int:
        return len(self.items)

    def _get_tar(self, archive_name: str) -> tarfile.TarFile:
        t = self._tars.get(archive_name)
        if t and t.closed:
            t = None
        if t is None:
            tar_path = self.archive_dir / archive_name
            if not tar_path.exists():
                raise FileNotFoundError(f"archive missing: {tar_path}")
            t = tarfile.open(tar_path, "r:gz")
            self._tars[archive_name] = t
            # Build index lazily
            self._member_names.setdefault(archive_name, {})
            idx = self._member_names[archive_name]
            if not idx:
                for m in t.getmembers():
                    # Use basename as key (archives store plain names)
                    key = Path(m.name).name
                    idx[key] = m.name
        return t

    def _read_member(self, archive_name: str, name: str) -> bytes:
        tar = self._get_tar(archive_name)
        idx = self._member_names[archive_name]
        member_name = idx.get(name)
        if member_name is None:
            # Not indexed? Try to fetch directly, then store
            try:
                member = tar.getmember(name)
                member_name = member.name
                idx[name] = member_name
            except KeyError:
                raise FileNotFoundError(f"member not found: {archive_name}:{name}")
        member = tar.getmember(member_name)
        f = tar.extractfile(member)
        if f is None:
            raise IOError(f"cannot extract: {archive_name}:{member_name}")
        data = f.read()
        f.close()
        return data

    def _build_rain_lookup_for_items(self, manifest_csv: Path) -> Dict[str, Tuple[float, float]]:
        needed = {it.labeled_name for it in self.items}
        lookup: Dict[str, Tuple[float, float]] = {}
        with manifest_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                name = row.get("labeled_name", "").strip()
                if name and name in needed:
                    vals = []
                    for c in RAIN_COLS:
                        raw = row.get(c, "").strip()
                        if not raw:
                            continue
                        try:
                            v = float(raw)
                        except ValueError:
                            continue
                        if math.isfinite(v):
                            vals.append(v)
                    if vals:
                        mx = max(vals)
                        mn = sum(vals) / len(vals)
                    else:
                        mx = 0.0
                        mn = 0.0
                    lookup[name] = (mx, mn)
        missing = len(needed) - len(lookup)
        if missing:
            # Not fatal: some entries might be missing rainfall (treat as 0)
            for name in needed:
                if name not in lookup:
                    lookup[name] = (0.0, 0.0)
        return lookup

    def __getitem__(self, idx: int):
        it = self.items[idx]
        # Archive holds original_name (manifest-only labeling kept files unchanged)
        member_name = it.original_name or it.labeled_name
        data = self._read_member(it.archive, member_name)
        if Image is None:
            img = data  # raw bytes fallback
        else:
            bio = io.BytesIO(data)
            img = Image.open(bio).convert("RGB")
        # target
        if self.target_mode == "binary":
            target = it.is_rain
        elif self.target_mode == "regression":
            assert self.rain_lookup is not None
            mx, mn = self.rain_lookup.get(it.labeled_name, (0.0, 0.0))
            target = mx if self.regression_agg == "max" else mn
        else:
            raise ValueError("unknown target_mode")
        if self.transform is not None and Image is not None:
            img = self.transform(img)
        return img, target


def demo_load_n(n: int = 3) -> None:
    """Tiny demo to sanity-check reading a few samples without training."""
    split_dir = Path("/home/student/e20/e205748/eff/M2/Image_data_manifest_trial")
    ds = TarSplitDataset(
        split_csv=split_dir / "train.csv",
        archive_dir=Path("/home/student/e20/e205748/eff/M2/Image_data"),
        target_mode="binary",
        transform=None,
    )
    for i in range(min(n, len(ds))):
        img, y = ds[i]
        print(type(img), y)


if __name__ == "__main__":  # simple local test
    demo_load_n(3)
