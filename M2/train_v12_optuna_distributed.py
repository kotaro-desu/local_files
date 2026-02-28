#!/usr/bin/env python3
"""
V12 Optuna Distributed Search - Multi-Environment Version
==========================================================
Supports: SLURM Server / Google Colab / Local Machine

Usage:
    # SLURM Server
    sbatch train_v12_optuna.sbatch
    
    # Google Colab
    !python train_v12_optuna_distributed.py --env colab --n-trials 50
    
    # Local Machine
    python train_v12_optuna_distributed.py --env local --n-trials 10

All environments share the same CockroachDB study.
"""

import sys
import os
import gc
import json
import argparse
import math
import socket
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import timm
from tqdm import tqdm

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

print("All imports finished", file=sys.stderr, flush=True)

# =============================================================================
# ENVIRONMENT DETECTION & CONFIGURATION
# =============================================================================

def detect_environment():
    """Auto-detect the execution environment."""
    # Check for Colab
    try:
        import google.colab
        return 'colab'
    except ImportError:
        pass
    
    # Check for SLURM
    if os.environ.get('SLURM_JOB_ID'):
        return 'slurm'
    
    # Default to local
    return 'local'


def get_environment_config(env: str) -> Dict[str, Any]:
    """Get environment-specific configuration."""
    
    configs = {
        'slurm': {
            'base_dir': Path("/home/student/e20/e205748/eff/M2/Image_data_manifest_trial"),
            'train_csv': "dataset_v8_jaxa_imbalanced/train.csv",
            'val_csv': "dataset_v8_jaxa_imbalanced/val.csv",
            'image_dir': None,  # Use absolute paths from CSV as-is
            'output_dir': "experiments/v12_optuna_distributed",
            'num_workers': 4,
            'pin_memory': True,
            'default_trials': 100,
        },
        'colab': {
            'base_dir': Path("/content/drive/MyDrive/XRAIN/v12_optuna"),  # サブディレクトリ
            'train_csv': "dataset/train.csv",
            'val_csv': "dataset/val.csv",
            'image_dir': "/content/drive/MyDrive/XRAIN/datasetv2",  # npz files here
            'output_dir': "experiments",
            'num_workers': 2,
            'pin_memory': True,
            'default_trials': 50,
        },
        'local': {
            'base_dir': Path("/home/user/yano/workspace/M2"),
            'train_csv': "dataset/train.csv",
            'val_csv': "dataset/val.csv",
            'image_dir': "/home/user/yano/workspace/M2/Image_data",
            'output_dir': "experiments/v12_optuna_distributed",
            'num_workers': 0,
            'pin_memory': False,
            'default_trials': 10,
        }
    }
    
    return configs.get(env, configs['local'])


# =============================================================================
# COCKROACHDB CONFIGURATION
# =============================================================================

# CockroachDB Connection
COCKROACH_DB_URL = (
    "cockroachdb://yano:q9eq705-rDDV12x5SiRwHQ@"
    "optuna-db-21132.j77.aws-ap-southeast-1.cockroachlabs.cloud:26257/"
    "defaultdb?sslmode=verify-full"
)

COCKROACH_CERT_URL = (
    "https://cockroachlabs.cloud/clusters/"
    "588cf455-4a13-40fc-8a99-77705940ebd8/cert"
)

# Study Configuration
STUDY_NAME = "v12_moe_distributed_search_v4"  # With minimum epochs guarantee
MAX_EPOCHS = 100
MIN_EPOCHS = 20  # Early stopping only kicks in after this many epochs
EARLY_STOPPING_PATIENCE = 12  # Increased patience

# JAXA 5-class boundaries
JAXA_BOUNDARIES = [0.5, 2.0, 5.0, 10.0, 20.0]


def setup_cockroachdb_cert():
    """Download CockroachDB SSL certificate if not exists."""
    cert_path = Path.home() / ".postgresql" / "root.crt"
    
    if not cert_path.exists():
        print("Downloading CockroachDB SSL certificate...", file=sys.stderr)
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        
        import urllib.request
        urllib.request.urlretrieve(COCKROACH_CERT_URL, cert_path)
        print(f"Certificate saved to {cert_path}", file=sys.stderr)
    
    return cert_path


def create_retry_engine(base_url: str, cert_path: str, max_retries: int = 10, base_delay: float = 2.0):
    """Create SQLAlchemy engine with automatic retry for CockroachDB conflicts.
    
    Args:
        base_url: Database URL
        cert_path: Path to SSL certificate
        max_retries: Maximum retry attempts (default: 10)
        base_delay: Base delay in seconds between retries (default: 2.0)
    
    Returns:
        SQLAlchemy engine with retry capability
    """
    from sqlalchemy import create_engine, event
    from sqlalchemy.exc import OperationalError
    import time
    import random
    
    engine = create_engine(
        base_url,
        connect_args={
            "sslmode": "verify-full",
            "sslrootcert": str(cert_path),
        },
        pool_size=5,
        max_overflow=10,
        pool_timeout=30,
        pool_recycle=1800,
        pool_pre_ping=True,
    )
    
    # Track retry count per connection
    retry_count = {}
    
    @event.listens_for(engine, "handle_error")
    def handle_error(context):
        """Handle serialization errors with retry."""
        if context.original_exception:
            error_str = str(context.original_exception)
            if "SerializationFailure" in error_str or "restart transaction" in error_str:
                conn_id = id(context.connection) if context.connection else 0
                current_retry = retry_count.get(conn_id, 0)
                
                if current_retry < max_retries:
                    retry_count[conn_id] = current_retry + 1
                    delay = base_delay * (1.5 ** current_retry) + random.uniform(0, 2)
                    print(f"  [DB Retry {current_retry + 1}/{max_retries}] Waiting {delay:.1f}s...", 
                          file=sys.stderr)
                    time.sleep(delay)
                    # Return None to let SQLAlchemy handle it
                else:
                    print(f"  [DB] Max retries ({max_retries}) exceeded", file=sys.stderr)
                    retry_count[conn_id] = 0
    
    return engine


def get_optuna_storage(use_local_db: bool = False, local_db_path: Optional[str] = None):
    """
    Get Optuna storage with retry mechanism for CockroachDB.
    
    Args:
        use_local_db: If True, use local SQLite instead of CockroachDB
        local_db_path: Path for local SQLite database
    
    Returns:
        Optuna storage object or URL string
    """
    if use_local_db:
        db_path = local_db_path or "./optuna_study.db"
        print(f"Using local SQLite: {db_path}", file=sys.stderr)
        return f"sqlite:///{db_path}"
    
    # Use CockroachDB with NullPool and retry wrapper
    from sqlalchemy.pool import NullPool
    
    cert_path = setup_cockroachdb_cert()
    
    # Create base RDBStorage with NullPool
    base_storage = optuna.storages.RDBStorage(
        url=COCKROACH_DB_URL,
        engine_kwargs={
            "connect_args": {
                "sslmode": "verify-full",
                "sslrootcert": str(cert_path),
            },
            # NullPool: No connection pooling - connect/disconnect per operation
            "poolclass": NullPool,
        },
        # Heartbeat for long-running trials
        heartbeat_interval=120,  # Increased to reduce DB load
        grace_period=300,
        failed_trial_callback=None,
    )
    
    # Wrap with retry logic
    return RetryStorage(base_storage, max_retries=10, retry_interval=10.0)


class RetryStorage:
    """Wrapper around Optuna storage that adds retry logic for CockroachDB conflicts.
    
    Retries failed operations with fixed interval (10 seconds, 10 times).
    """
    
    def __init__(self, backend_storage, max_retries: int = 10, retry_interval: float = 10.0):
        self._backend = backend_storage
        self._max_retries = max_retries
        self._retry_interval = retry_interval  # Fixed 10 second interval
    
    def _retry_operation(self, operation_name: str, func):
        """Execute a function with retry on DB errors."""
        import time as time_module
        
        last_error = None
        for attempt in range(self._max_retries):
            try:
                return func()
            except (optuna.exceptions.StorageInternalError, Exception) as e:
                error_str = str(e)
                if any(x in error_str for x in ["SerializationFailure", "restart transaction", 
                                                  "StorageInternalError", "ReadWithinUncertaintyInterval"]):
                    last_error = e
                    if attempt < self._max_retries - 1:
                        print(f"  [DB Retry {attempt+1}/{self._max_retries}] {operation_name}: "
                              f"waiting {self._retry_interval}s...", file=sys.stderr)
                        time_module.sleep(self._retry_interval)
                        continue
                    else:
                        print(f"  [DB] {operation_name}: Max retries exceeded", file=sys.stderr)
                        raise
                else:
                    raise
        raise last_error
    
    # Delegate all methods to backend with retry
    def create_new_study(self, *args, **kwargs):
        return self._retry_operation("create_new_study", 
            lambda: self._backend.create_new_study(*args, **kwargs))
    
    def delete_study(self, *args, **kwargs):
        return self._retry_operation("delete_study",
            lambda: self._backend.delete_study(*args, **kwargs))
    
    def set_study_user_attr(self, *args, **kwargs):
        return self._retry_operation("set_study_user_attr",
            lambda: self._backend.set_study_user_attr(*args, **kwargs))
    
    def set_study_system_attr(self, *args, **kwargs):
        return self._retry_operation("set_study_system_attr",
            lambda: self._backend.set_study_system_attr(*args, **kwargs))
    
    def get_study_id_from_name(self, *args, **kwargs):
        return self._retry_operation("get_study_id_from_name",
            lambda: self._backend.get_study_id_from_name(*args, **kwargs))
    
    def get_study_name_from_id(self, *args, **kwargs):
        return self._retry_operation("get_study_name_from_id",
            lambda: self._backend.get_study_name_from_id(*args, **kwargs))
    
    def get_study_directions(self, *args, **kwargs):
        return self._retry_operation("get_study_directions",
            lambda: self._backend.get_study_directions(*args, **kwargs))
    
    def get_study_user_attrs(self, *args, **kwargs):
        return self._retry_operation("get_study_user_attrs",
            lambda: self._backend.get_study_user_attrs(*args, **kwargs))
    
    def get_study_system_attrs(self, *args, **kwargs):
        return self._retry_operation("get_study_system_attrs",
            lambda: self._backend.get_study_system_attrs(*args, **kwargs))
    
    def get_all_studies(self, *args, **kwargs):
        return self._retry_operation("get_all_studies",
            lambda: self._backend.get_all_studies(*args, **kwargs))
    
    def create_new_trial(self, *args, **kwargs):
        return self._retry_operation("create_new_trial",
            lambda: self._backend.create_new_trial(*args, **kwargs))
    
    def set_trial_param(self, *args, **kwargs):
        return self._retry_operation("set_trial_param",
            lambda: self._backend.set_trial_param(*args, **kwargs))
    
    def get_trial_id_from_study_id_trial_number(self, *args, **kwargs):
        return self._retry_operation("get_trial_id_from_study_id_trial_number",
            lambda: self._backend.get_trial_id_from_study_id_trial_number(*args, **kwargs))
    
    def get_trial_number_from_id(self, *args, **kwargs):
        return self._retry_operation("get_trial_number_from_id",
            lambda: self._backend.get_trial_number_from_id(*args, **kwargs))
    
    def get_trial_param(self, *args, **kwargs):
        return self._retry_operation("get_trial_param",
            lambda: self._backend.get_trial_param(*args, **kwargs))
    
    def set_trial_state_values(self, *args, **kwargs):
        return self._retry_operation("set_trial_state_values",
            lambda: self._backend.set_trial_state_values(*args, **kwargs))
    
    def set_trial_intermediate_value(self, *args, **kwargs):
        return self._retry_operation("set_trial_intermediate_value",
            lambda: self._backend.set_trial_intermediate_value(*args, **kwargs))
    
    def set_trial_user_attr(self, *args, **kwargs):
        return self._retry_operation("set_trial_user_attr",
            lambda: self._backend.set_trial_user_attr(*args, **kwargs))
    
    def set_trial_system_attr(self, *args, **kwargs):
        return self._retry_operation("set_trial_system_attr",
            lambda: self._backend.set_trial_system_attr(*args, **kwargs))
    
    def get_trial(self, *args, **kwargs):
        return self._retry_operation("get_trial",
            lambda: self._backend.get_trial(*args, **kwargs))
    
    def get_all_trials(self, *args, **kwargs):
        return self._retry_operation("get_all_trials",
            lambda: self._backend.get_all_trials(*args, **kwargs))
    
    def get_n_trials(self, *args, **kwargs):
        return self._retry_operation("get_n_trials",
            lambda: self._backend.get_n_trials(*args, **kwargs))
    
    def get_best_trial(self, *args, **kwargs):
        return self._retry_operation("get_best_trial",
            lambda: self._backend.get_best_trial(*args, **kwargs))
    
    def record_heartbeat(self, *args, **kwargs):
        # Heartbeat can fail silently - don't retry aggressively
        try:
            return self._backend.record_heartbeat(*args, **kwargs)
        except Exception:
            pass  # Ignore heartbeat failures
    
    def get_heartbeat_interval(self, *args, **kwargs):
        return self._backend.get_heartbeat_interval(*args, **kwargs)
    
    def get_failed_trial_callback(self, *args, **kwargs):
        return self._backend.get_failed_trial_callback(*args, **kwargs)


def run_with_retry(func, max_retries=10, base_delay=2.0):
    """Run a function with exponential backoff retry on DB errors.
    
    Args:
        func: Function to execute
        max_retries: Maximum retry attempts (default: 10)
        base_delay: Base delay in seconds (default: 2.0)
    
    Returns:
        Function result or raises exception after max retries
    """
    import time
    import random
    
    for attempt in range(max_retries):
        try:
            return func()
        except (optuna.exceptions.StorageInternalError, Exception) as e:
            if "SerializationFailure" in str(e) or "StorageInternalError" in str(e):
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                    print(f"  [DB Retry] Attempt {attempt+1}/{max_retries}, waiting {delay:.1f}s...", 
                          file=sys.stderr)
                    time.sleep(delay)
                    continue
            raise
    return None


# =============================================================================
# DATA LOADING
# =============================================================================

# Global data cache
_GLOBAL_DATA_CACHE = {
    'train_images': None,
    'train_labels': None,
    'train_rain': None,
    'val_images': None,
    'val_labels': None,
    'val_rain': None,
}


def rain_to_jaxa_class(rain_value):
    """Convert rain value to JAXA 5-class label."""
    if rain_value < JAXA_BOUNDARIES[0]:
        return -1  # Clear/below threshold
    elif rain_value < JAXA_BOUNDARIES[1]:
        return 0  # 0.5-2mm
    elif rain_value < JAXA_BOUNDARIES[2]:
        return 1  # 2-5mm
    elif rain_value < JAXA_BOUNDARIES[3]:
        return 2  # 5-10mm
    elif rain_value < JAXA_BOUNDARIES[4]:
        return 3  # 10-20mm
    else:
        return 4  # 20+mm


def convert_source_path(source_file: str, image_dir: Optional[str] = None) -> str:
    """Convert source file path based on environment.
    
    CSV has absolute paths for SLURM like:
    /home/student/e20/e205748/eff/M2/Image_data/dataset_rain_part_0.npz
    
    We extract the filename and prepend the environment-specific image_dir.
    """
    if image_dir is None:
        return source_file  # Use path as-is (SLURM environment)
    
    # Extract just the filename (e.g., dataset_rain_part_0.npz)
    filename = Path(source_file).name
    # Combine with environment-specific image directory
    return str(Path(image_dir) / filename)


def load_data_from_csv(csv_path, max_samples: Optional[int] = None, image_dir: Optional[str] = None):
    """Load images, labels, and rain values from CSV.
    
    Args:
        csv_path: Path to CSV file
        max_samples: Optional limit on samples
        image_dir: Optional path to image directory (for Colab/Local environments)
    """
    print(f"Loading data from {csv_path}", file=sys.stderr)
    if image_dir:
        print(f"  Using image directory: {image_dir}", file=sys.stderr)
    df = pd.read_csv(csv_path)
    
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        print(f"  Subsampled to {max_samples} samples", file=sys.stderr)
    
    grouped = df.groupby('source_file')
    all_images = []
    all_labels = []
    all_rain = []
    
    for source_file, group in tqdm(grouped, desc="Loading data", file=sys.stderr):
        # Convert path based on environment
        actual_path = convert_source_path(source_file, image_dir)
        try:
            with np.load(actual_path, allow_pickle=True) as data:
                images = data['images']
                for _, row in group.iterrows():
                    idx = int(row['source_index'])
                    img = images[idx]
                    rain_val = float(row['max_rain'])
                    label = rain_to_jaxa_class(rain_val)
                    
                    all_images.append(img)
                    all_labels.append(label)
                    all_rain.append(rain_val)
        except Exception as e:
            print(f"Error loading {actual_path}: {e}", file=sys.stderr)
            continue
    
    print(f"  Loaded {len(all_images)} samples", file=sys.stderr)
    return np.array(all_images), np.array(all_labels), np.array(all_rain, dtype=np.float32)


def load_all_data(config: Dict[str, Any], max_samples: Optional[int] = None):
    """Load and cache all data."""
    global _GLOBAL_DATA_CACHE
    
    base_dir = config['base_dir']
    # Get image_dir for path conversion (None for SLURM = use original paths)
    image_dir = config.get('image_dir')
    
    if _GLOBAL_DATA_CACHE['train_images'] is None:
        print("Loading training data...", file=sys.stderr)
        train_csv = base_dir / config['train_csv']
        train_imgs, train_labels, train_rain = load_data_from_csv(train_csv, max_samples, image_dir)
        _GLOBAL_DATA_CACHE['train_images'] = train_imgs
        _GLOBAL_DATA_CACHE['train_labels'] = train_labels
        _GLOBAL_DATA_CACHE['train_rain'] = train_rain
        print(f"Train: {len(train_imgs)} samples", file=sys.stderr)
    
    if _GLOBAL_DATA_CACHE['val_images'] is None:
        print("Loading validation data...", file=sys.stderr)
        val_csv = base_dir / config['val_csv']
        val_max = max_samples // 8 if max_samples else None
        val_imgs, val_labels, val_rain = load_data_from_csv(val_csv, val_max, image_dir)
        _GLOBAL_DATA_CACHE['val_images'] = val_imgs
        _GLOBAL_DATA_CACHE['val_labels'] = val_labels
        _GLOBAL_DATA_CACHE['val_rain'] = val_rain
        print(f"Val: {len(val_imgs)} samples", file=sys.stderr)


# =============================================================================
# DATASET & TRANSFORMS
# =============================================================================

class MoEDataset(Dataset):
    def __init__(self, images, labels, rain_values, transform=None):
        self.images = images
        self.labels = labels
        self.rain_values = rain_values
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        rain = self.rain_values[idx]
        
        binary_label = 0 if label == -1 else 1
        level_label = max(label, 0)
        
        if self.transform:
            img = Image.fromarray(img)
            img = self.transform(img)
        
        return img, binary_label, level_label, rain, label


def get_transforms(augment=False, resolution=224, aug_level=1, 
                   use_randaugment=False, randaugment_magnitude=9):
    """Get transforms based on augmentation settings."""
    
    if augment:
        aug_list = [
            transforms.Resize((resolution, resolution)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ]
        
        if aug_level >= 2:
            aug_list.append(transforms.RandomRotation(15))
        
        if aug_level >= 3:
            aug_list.append(transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05
            ))
        
        if use_randaugment:
            try:
                from timm.data.auto_augment import rand_augment_transform
                aug_list.append(rand_augment_transform(
                    config_str=f'rand-m{randaugment_magnitude}-mstd0.5',
                    hparams={'translate_const': 100}
                ))
            except ImportError:
                print("RandAugment not available, skipping", file=sys.stderr)
        
        aug_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return transforms.Compose(aug_list)
    else:
        return transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_weighted_sampler(labels, strategy='binary'):
    """Create weighted sampler based on strategy."""
    
    if strategy == 'binary':
        binary_labels = np.array([0 if l == -1 else 1 for l in labels])
        class_counts = np.bincount(binary_labels)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[binary_labels]
    
    elif strategy == 'multiclass':
        adjusted_labels = np.array([l + 1 for l in labels])
        class_counts = np.bincount(adjusted_labels, minlength=6)
        class_counts = np.maximum(class_counts, 1)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[adjusted_labels]
    
    elif strategy == 'hybrid':
        adjusted_labels = np.array([l + 1 for l in labels])
        class_counts = np.bincount(adjusted_labels, minlength=6)
        class_counts = np.maximum(class_counts, 1)
        class_weights = 1.0 / np.sqrt(class_counts)
        sample_weights = class_weights[adjusted_labels]
    
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )


# =============================================================================
# MODEL
# =============================================================================

class ViTMoEModel(nn.Module):
    """ViT-based MoE model with Binary Gate."""
    
    def __init__(self, model_name='vit_small_patch16_224', num_classes=5,
                 dropout=0.1, drop_path_rate=0.1, 
                 head_layers=1, head_hidden_dim=256, head_dropout=0.1,
                 gate_temperature=1.0):
        super().__init__()
        
        self.gate_temperature = gate_temperature
        
        self.backbone = timm.create_model(
            model_name, pretrained=True,
            drop_rate=dropout,
            drop_path_rate=drop_path_rate,
            num_classes=0
        )
        self.num_features = self.backbone.num_features
        
        self.binary_head = self._build_head(
            self.num_features, 1, head_layers, head_hidden_dim, head_dropout
        )
        self.level_head = self._build_head(
            self.num_features, num_classes, head_layers, head_hidden_dim, head_dropout
        )
        self.regression_head = self._build_head(
            self.num_features, 1, head_layers, head_hidden_dim, head_dropout
        )
    
    def _build_head(self, in_features, out_features, num_layers, hidden_dim, dropout):
        layers = []
        current_dim = in_features
        
        for i in range(num_layers):
            if i == num_layers - 1:
                layers.append(nn.Dropout(dropout))
                layers.append(nn.Linear(current_dim, out_features))
            else:
                layers.append(nn.Dropout(dropout))
                layers.append(nn.Linear(current_dim, hidden_dim))
                layers.append(nn.GELU())
                current_dim = hidden_dim
        
        return nn.Sequential(*layers)
    
    def freeze_backbone(self, freeze_ratio):
        """Freeze a portion of backbone layers."""
        if freeze_ratio <= 0.0:
            return 0
        
        if hasattr(self.backbone, 'blocks'):
            blocks = list(self.backbone.blocks)
            num_freeze = int(len(blocks) * freeze_ratio)
            
            for param in self.backbone.patch_embed.parameters():
                param.requires_grad = False
            
            for block in blocks[:num_freeze]:
                for param in block.parameters():
                    param.requires_grad = False
            
            return num_freeze
        return 0
    
    def forward(self, x):
        features = self.backbone(x)
        
        binary_logits = self.binary_head(features).squeeze(-1)
        level_logits = self.level_head(features)
        regression = self.regression_head(features).squeeze(-1)
        
        binary_prob = torch.sigmoid(binary_logits / self.gate_temperature)
        
        return {
            'binary_logits': binary_logits,
            'binary_prob': binary_prob,
            'level_logits': level_logits,
            'regression': regression,
        }


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class MoELoss(nn.Module):
    """Flexible MoE loss with multiple configurations."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.binary_weight = config.get('binary_weight', 2.0)
        self.level_weight = config.get('level_weight', 1.0)
        self.ordinal_weight = config.get('ordinal_weight', 0.3)
        self.regression_weight = config.get('regression_weight', 1.0)
        self.fn_weight = config.get('fn_weight', 2.5)
        self.fp_weight = config.get('fp_weight', 1.0)
        
        self.level_loss_type = config.get('level_loss_type', 'ce')
        self.regression_loss_type = config.get('regression_loss_type', 'huber')
        
        self.focal_gamma = config.get('focal_gamma', 2.0)
        self.label_smoothing = config.get('label_smoothing', 0.1)
        self.soft_label_sigma = config.get('soft_label_sigma', 1.0)
        self.huber_delta = config.get('huber_delta', 5.0)
        
        self._setup_losses()
    
    def _setup_losses(self):
        if self.level_loss_type == 'ce':
            self.level_loss_fn = nn.CrossEntropyLoss(
                label_smoothing=self.label_smoothing, reduction='none'
            )
        
        if self.regression_loss_type == 'huber':
            self.reg_loss_fn = nn.HuberLoss(delta=self.huber_delta, reduction='none')
        elif self.regression_loss_type == 'mse':
            self.reg_loss_fn = nn.MSELoss(reduction='none')
        elif self.regression_loss_type == 'mae':
            self.reg_loss_fn = nn.L1Loss(reduction='none')
    
    def _focal_loss(self, logits, targets, gamma):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** gamma) * ce_loss
    
    def _ordinal_soft_loss(self, logits, targets, num_classes=5):
        device = logits.device
        class_indices = torch.arange(num_classes, device=device).float()
        targets_expanded = targets.float().unsqueeze(1)
        
        soft_labels = torch.exp(-((class_indices - targets_expanded) ** 2) / (2 * self.soft_label_sigma ** 2))
        soft_labels = soft_labels / soft_labels.sum(dim=1, keepdim=True)
        
        log_probs = F.log_softmax(logits, dim=1)
        return -(soft_labels * log_probs).sum(dim=1)
    
    def _logcosh_loss(self, pred, target):
        diff = pred - target
        return torch.log(torch.cosh(diff + 1e-12))
    
    def _ordinal_consistency_loss(self, logits):
        probs = F.softmax(logits, dim=1)
        cumsum = torch.cumsum(probs, dim=1)
        diff = cumsum[:, 1:] - cumsum[:, :-1]
        return F.relu(-diff).mean()
    
    def forward(self, outputs, binary_labels, level_labels, rain_values, original_labels):
        device = outputs['binary_logits'].device
        
        binary_logits = outputs['binary_logits']
        level_logits = outputs['level_logits']
        regression = outputs['regression']
        
        binary_labels = binary_labels.to(device).float()
        level_labels = level_labels.to(device).long()
        rain_values = rain_values.to(device).float()
        original_labels = original_labels.to(device).long()
        
        # Binary Loss
        bce_loss = F.binary_cross_entropy_with_logits(binary_logits, binary_labels, reduction='none')
        weights = torch.where(
            binary_labels == 1,
            torch.full_like(bce_loss, self.fn_weight),
            torch.full_like(bce_loss, self.fp_weight)
        )
        binary_loss = (bce_loss * weights).mean()
        
        # Level Loss
        rain_mask = original_labels >= 0
        
        if rain_mask.sum() > 0:
            rain_level_logits = level_logits[rain_mask]
            rain_level_labels = level_labels[rain_mask]
            
            if self.level_loss_type == 'ce':
                level_loss = self.level_loss_fn(rain_level_logits, rain_level_labels).mean()
            elif self.level_loss_type == 'focal':
                level_loss = self._focal_loss(rain_level_logits, rain_level_labels, self.focal_gamma).mean()
            elif self.level_loss_type == 'ordinal_soft':
                level_loss = self._ordinal_soft_loss(rain_level_logits, rain_level_labels).mean()
            else:
                level_loss = torch.tensor(0.0, device=device)
            
            ordinal_loss = self._ordinal_consistency_loss(rain_level_logits)
        else:
            level_loss = torch.tensor(0.0, device=device)
            ordinal_loss = torch.tensor(0.0, device=device)
        
        # Regression Loss
        regression_targets = torch.where(original_labels >= 0, rain_values, torch.zeros_like(rain_values))
        
        if self.regression_loss_type == 'logcosh':
            reg_loss = self._logcosh_loss(regression, regression_targets).mean()
        else:
            reg_loss = self.reg_loss_fn(regression, regression_targets).mean()
        
        total_loss = (
            self.binary_weight * binary_loss +
            self.level_weight * level_loss +
            self.ordinal_weight * ordinal_loss +
            self.regression_weight * reg_loss
        )
        
        return {
            'total': total_loss,
            'binary': binary_loss,
            'level': level_loss,
            'ordinal': ordinal_loss,
            'regression': reg_loss
        }


# =============================================================================
# MIXUP
# =============================================================================

def mixup_data(x, binary_y, level_y, rain_y, alpha=0.4):
    if alpha <= 0:
        return x, binary_y, level_y, rain_y, None, 1.0
    
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, binary_y, level_y, rain_y, index, lam


def mixup_criterion(criterion, outputs, binary_y, level_y, rain_y, orig_y, index, lam):
    if index is None:
        return criterion(outputs, binary_y, level_y, rain_y, orig_y)
    
    loss1 = criterion(outputs, binary_y, level_y, rain_y, orig_y)
    loss2 = criterion(outputs, binary_y[index], level_y[index], rain_y[index], orig_y[index])
    
    return {k: lam * loss1[k] + (1 - lam) * loss2[k] for k in loss1.keys()}


# =============================================================================
# TRAINING & EVALUATION
# =============================================================================

def get_accumulation_steps(batch_size: int, available_vram_gb: float = 15.0) -> int:
    """Determine gradient accumulation steps based on batch size and available VRAM.
    
    Memory estimation (ViT-Small + MoE with FP16):
    - Batch 32: ~4GB
    - Batch 64: ~7GB  
    - Batch 128: ~13GB
    - Batch 256: ~25GB (needs accumulation)
    
    Args:
        batch_size: Target batch size
        available_vram_gb: Available VRAM in GB (default: 15GB for RTX 4080 etc.)
    
    Returns:
        Number of accumulation steps
    """
    # Estimated VRAM per batch size
    vram_estimates = {
        32: 4.0,
        64: 7.0,
        128: 13.0,
        256: 25.0,
    }
    
    estimated_vram = vram_estimates.get(batch_size, batch_size * 0.1)
    
    if estimated_vram <= available_vram_gb:
        return 1
    
    # Calculate required accumulation steps
    accum_steps = int(np.ceil(estimated_vram / available_vram_gb))
    return accum_steps


def test_batch_size_fits(model, batch_size: int, device, image_shape=(3, 224, 224)) -> Tuple[bool, int]:
    """Test if a batch size fits in VRAM by running a dummy forward pass.
    
    Returns:
        Tuple of (fits: bool, suggested_accum_steps: int)
    """
    model.eval()
    torch.cuda.empty_cache()
    
    # Try progressively smaller effective batch sizes
    for accum_steps in [1, 2, 4, 8]:
        effective_batch = batch_size // accum_steps
        if effective_batch < 8:
            break
        
        try:
            dummy_input = torch.randn(effective_batch, *image_shape, device=device)
            
            with torch.amp.autocast('cuda'):
                with torch.no_grad():
                    _ = model(dummy_input)
            
            # If we get here, it fits
            del dummy_input
            torch.cuda.empty_cache()
            
            model.train()
            return True, accum_steps
            
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                # Clean up if possible
                try:
                    del dummy_input
                except NameError:
                    pass
                torch.cuda.empty_cache()
                continue
            else:
                raise
    
    model.train()
    return False, 0


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, 
                    device, use_mixup, mixup_alpha, accumulation_steps: int = 1):
    """Train for one epoch with optional gradient accumulation.
    
    Args:
        accumulation_steps: Number of steps to accumulate gradients over.
                           Effective batch size = batch_size * accumulation_steps
    """
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    num_batches = len(loader)
    
    for batch_idx, (images, binary_labels, level_labels, rain_values, original_labels) in enumerate(loader):
        images = images.to(device)
        binary_labels = binary_labels.to(device)
        level_labels = level_labels.to(device)
        rain_values = rain_values.to(device)
        original_labels = original_labels.to(device)
        
        if use_mixup and mixup_alpha > 0:
            images, binary_labels, level_labels, rain_values, index, lam = mixup_data(
                images, binary_labels, level_labels, rain_values, mixup_alpha
            )
        else:
            index, lam = None, 1.0
        
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            
            if index is not None:
                losses = mixup_criterion(
                    criterion, outputs, binary_labels, level_labels, 
                    rain_values, original_labels, index, lam
                )
            else:
                losses = criterion(outputs, binary_labels, level_labels, rain_values, original_labels)
            
            # Scale loss for gradient accumulation
            loss = losses['total'] / accumulation_steps
        
        scaler.scale(loss).backward()
        
        # Update weights every accumulation_steps batches or at the end
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == num_batches:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += losses['total'].item()  # Log unscaled loss
    
    if scheduler is not None:
        scheduler.step()
    
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, binary_threshold=0.5):
    model.eval()
    
    all_binary_preds = []
    all_binary_labels = []
    all_reg_preds = []
    all_rain_values = []
    all_original_labels = []
    
    for images, binary_labels, level_labels, rain_values, original_labels in loader:
        images = images.to(device)
        outputs = model(images)
        
        binary_preds = (outputs['binary_prob'] > binary_threshold).cpu().numpy()
        reg_preds = outputs['regression'].cpu().numpy()
        
        all_binary_preds.extend(binary_preds)
        all_binary_labels.extend(binary_labels.numpy())
        all_reg_preds.extend(reg_preds)
        all_rain_values.extend(rain_values.numpy())
        all_original_labels.extend(original_labels.numpy())
    
    all_binary_preds = np.array(all_binary_preds)
    all_binary_labels = np.array(all_binary_labels)
    all_reg_preds = np.array(all_reg_preds)
    all_rain_values = np.array(all_rain_values)
    all_original_labels = np.array(all_original_labels)
    
    # Binary metrics
    rain_mask_true = all_binary_labels == 1
    rain_recall = all_binary_preds[rain_mask_true].mean() if rain_mask_true.sum() > 0 else 0
    
    # MAE with binary gating
    final_predictions = np.where(all_binary_preds == 1, all_reg_preds, 0)
    final_predictions = np.clip(final_predictions, 0, None)
    true_targets = np.where(all_original_labels >= 0, all_rain_values, 0)
    
    mae = np.abs(final_predictions - true_targets).mean()
    
    return {
        'rain_recall': rain_recall,
        'mae': mae
    }


# =============================================================================
# OPTUNA OBJECTIVE
# =============================================================================

def create_objective(env_config: Dict[str, Any], max_samples: Optional[int] = None):
    """Create objective function with environment configuration."""
    
    # Create models directory for this environment
    models_dir = env_config['base_dir'] / env_config['output_dir'] / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    def objective(trial):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set seed for reproducibility
        seed = 42 + trial.number
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # Load data
        load_all_data(env_config, max_samples)
        
        # =====================================================================
        # HYPERPARAMETER SEARCH SPACE
        # =====================================================================
        
        # Model Architecture
        patch_size = trial.suggest_categorical('patch_size', [16, 32])
        model_name = f'vit_small_patch{patch_size}_224'
        
        freeze_ratio = trial.suggest_categorical('freeze_ratio', 
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        
        dropout = trial.suggest_float('dropout', 0.0, 0.3)
        drop_path_rate = trial.suggest_float('drop_path_rate', 0.05, 0.3)
        
        head_layers = trial.suggest_int('head_layers', 1, 3)
        head_hidden_dim = trial.suggest_categorical('head_hidden_dim', [256, 384, 512])
        head_dropout = trial.suggest_float('head_dropout', 0.0, 0.3)
        gate_temperature = trial.suggest_float('gate_temperature', 0.5, 2.0)
        
        # Learning Parameters
        lr = trial.suggest_float('lr', 5e-6, 2e-4, log=True)
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])  # Added 256
        weight_decay = trial.suggest_float('weight_decay', 0.01, 0.3, log=True)
        warmup_ratio = trial.suggest_float('warmup_ratio', 0.03, 0.15)
        optimizer_name = trial.suggest_categorical('optimizer', ['AdamW', 'RAdam'])
        
        # Loss Configuration
        binary_weight = trial.suggest_float('binary_weight', 1.0, 4.0)
        level_weight = trial.suggest_float('level_weight', 0.5, 3.0)
        ordinal_weight = trial.suggest_float('ordinal_weight', 0.1, 1.0)
        regression_weight = trial.suggest_float('regression_weight', 0.5, 2.0)
        fn_weight = trial.suggest_float('fn_weight', 1.5, 4.0)
        fp_weight = trial.suggest_float('fp_weight', 0.5, 2.0)
        
        level_loss_type = trial.suggest_categorical('level_loss_type', ['ce', 'focal', 'ordinal_soft'])
        regression_loss_type = trial.suggest_categorical('regression_loss_type', ['huber', 'mse', 'mae', 'logcosh'])
        
        # Conditional parameters
        if level_loss_type == 'focal':
            focal_gamma = trial.suggest_float('focal_gamma', 1.0, 3.0)
            label_smoothing = 0.0
            soft_label_sigma = 1.0
        elif level_loss_type == 'ce':
            focal_gamma = 2.0
            label_smoothing = trial.suggest_float('label_smoothing', 0.0, 0.2)
            soft_label_sigma = 1.0
        else:  # ordinal_soft
            focal_gamma = 2.0
            label_smoothing = 0.0
            soft_label_sigma = trial.suggest_float('soft_label_sigma', 0.5, 2.0)
        
        if regression_loss_type == 'huber':
            huber_delta = trial.suggest_float('huber_delta', 1.0, 10.0)
        else:
            huber_delta = 5.0
        
        # Augmentation
        aug_level = trial.suggest_categorical('aug_level', [1, 2, 3])
        use_randaugment = trial.suggest_categorical('use_randaugment', [True, False])
        randaugment_magnitude = trial.suggest_int('randaugment_magnitude', 7, 15) if use_randaugment else 9
        
        use_mixup = trial.suggest_categorical('use_mixup', [True, False])
        mixup_alpha = trial.suggest_float('mixup_alpha', 0.1, 0.8) if use_mixup else 0.0
        
        # Sampling
        use_weighted_sampling = trial.suggest_categorical('use_weighted_sampling', [True, False])
        sampling_strategy = trial.suggest_categorical('sampling_strategy', ['binary', 'multiclass', 'hybrid']) if use_weighted_sampling else 'binary'
        
        # Inference
        binary_threshold = trial.suggest_float('binary_threshold', 0.3, 0.6)
        
        # =====================================================================
        # BUILD MODEL & TRAINING
        # =====================================================================
        
        worker_info = f"{socket.gethostname()}"
        print(f"\n[{worker_info}] Trial {trial.number}: patch={patch_size}, lr={lr:.2e}, "
              f"batch={batch_size}, freeze={freeze_ratio}", file=sys.stderr)
        
        # Model
        model = ViTMoEModel(
            model_name=model_name,
            num_classes=5,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
            head_layers=head_layers,
            head_hidden_dim=head_hidden_dim,
            head_dropout=head_dropout,
            gate_temperature=gate_temperature
        ).to(device)
        
        num_frozen = model.freeze_backbone(freeze_ratio)
        
        # =================================================================
        # VRAM CHECK & GRADIENT ACCUMULATION
        # =================================================================
        # Test if batch size fits in VRAM, determine accumulation steps
        if torch.cuda.is_available():
            fits, accumulation_steps = test_batch_size_fits(model, batch_size, device)
            
            if not fits:
                # Cannot fit even with max accumulation, prune this trial
                print(f"  [VRAM] Batch size {batch_size} does not fit even with accumulation. Pruning.", file=sys.stderr)
                torch.cuda.empty_cache()
                raise optuna.TrialPruned()
            
            effective_batch = batch_size // accumulation_steps
            print(f"  [VRAM] Batch={batch_size}, Accum={accumulation_steps}, Effective={effective_batch}", file=sys.stderr)
        else:
            accumulation_steps = 1
            effective_batch = batch_size
        
        # Loss
        loss_config = {
            'binary_weight': binary_weight,
            'level_weight': level_weight,
            'ordinal_weight': ordinal_weight,
            'regression_weight': regression_weight,
            'fn_weight': fn_weight,
            'fp_weight': fp_weight,
            'level_loss_type': level_loss_type,
            'regression_loss_type': regression_loss_type,
            'focal_gamma': focal_gamma,
            'label_smoothing': label_smoothing,
            'soft_label_sigma': soft_label_sigma,
            'huber_delta': huber_delta,
        }
        criterion = MoELoss(loss_config)
        
        # Optimizer
        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        if optimizer_name == 'AdamW':
            optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        else:
            optimizer = optim.RAdam(trainable_params, lr=lr, weight_decay=weight_decay)
        
        # Data loaders - use effective_batch for actual batch size
        train_transform = get_transforms(
            augment=True, resolution=224, aug_level=aug_level,
            use_randaugment=use_randaugment, randaugment_magnitude=randaugment_magnitude
        )
        val_transform = get_transforms(augment=False, resolution=224)
        
        train_ds = MoEDataset(
            _GLOBAL_DATA_CACHE['train_images'],
            _GLOBAL_DATA_CACHE['train_labels'],
            _GLOBAL_DATA_CACHE['train_rain'],
            transform=train_transform
        )
        val_ds = MoEDataset(
            _GLOBAL_DATA_CACHE['val_images'],
            _GLOBAL_DATA_CACHE['val_labels'],
            _GLOBAL_DATA_CACHE['val_rain'],
            transform=val_transform
        )
        
        num_workers = env_config['num_workers']
        pin_memory = env_config['pin_memory']
        
        # Use effective_batch (batch_size / accumulation_steps) for DataLoader
        if use_weighted_sampling:
            sampler = get_weighted_sampler(_GLOBAL_DATA_CACHE['train_labels'], strategy=sampling_strategy)
            train_loader = DataLoader(
                train_ds, batch_size=effective_batch, sampler=sampler,
                num_workers=num_workers, pin_memory=pin_memory, drop_last=True
            )
        else:
            train_loader = DataLoader(
                train_ds, batch_size=effective_batch, shuffle=True,
                num_workers=num_workers, pin_memory=pin_memory, drop_last=True
            )
        
        val_loader = DataLoader(
            val_ds, batch_size=effective_batch, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )
        
        # Scheduler - total_steps accounts for accumulation (more iterations)
        total_steps = (len(train_loader) // accumulation_steps) * MAX_EPOCHS
        warmup_steps = int(total_steps * warmup_ratio)
        
        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.5 * (1 + math.cos(math.pi * progress))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler('cuda')
        
        # Training loop
        best_mae = float('inf')
        best_state_dict = None
        patience_counter = 0
        
        for epoch in range(MAX_EPOCHS):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, scheduler, scaler,
                device, use_mixup=use_mixup, mixup_alpha=mixup_alpha,
                accumulation_steps=accumulation_steps
            )
            
            metrics = evaluate(model, val_loader, device, binary_threshold)
            
            print(f"  Epoch {epoch+1}: Loss={train_loss:.4f}, MAE={metrics['mae']:.4f}, "
                  f"Recall={metrics['rain_recall']:.3f}", file=sys.stderr)
            
            # Report to Optuna (always report for logging)
            trial.report(metrics['mae'], epoch)
            
            # Pruning - only after MIN_EPOCHS to ensure sufficient training
            # Also wrap in try-except to handle DB errors gracefully
            if epoch + 1 >= MIN_EPOCHS:
                try:
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                except optuna.exceptions.StorageInternalError:
                    # DB error during pruning check - continue training
                    print(f"  [Warning] DB error in pruning check, continuing...", file=sys.stderr)
            
            # Early stopping & save best model state
            if metrics['mae'] < best_mae:
                best_mae = metrics['mae']
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                # Early stopping only after MIN_EPOCHS (ensure sufficient training)
                if epoch + 1 >= MIN_EPOCHS and patience_counter >= EARLY_STOPPING_PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1} (after {MIN_EPOCHS} min epochs)", file=sys.stderr)
                    break
        
        # Save the best model for this trial (locally, not to cloud DB)
        if best_state_dict is not None:
            model_save_path = models_dir / f"trial_{trial.number}_mae_{best_mae:.4f}.pt"
            torch.save({
                'trial_number': trial.number,
                'best_mae': best_mae,
                'state_dict': best_state_dict,
                'params': trial.params,
                'model_config': {
                    'model_name': model_name,
                    'num_classes': 5,
                    'dropout': dropout,
                    'drop_path_rate': drop_path_rate,
                    'head_layers': head_layers,
                    'head_hidden_dim': head_hidden_dim,
                    'head_dropout': head_dropout,
                    'gate_temperature': gate_temperature,
                },
                'loss_config': loss_config,
                'binary_threshold': binary_threshold,
                'training_config': {
                    'batch_size': batch_size,
                    'effective_batch': effective_batch,
                    'accumulation_steps': accumulation_steps,
                },
            }, model_save_path)
            print(f"  Model saved to {model_save_path}", file=sys.stderr)
        
        # Cleanup
        del model, optimizer, scheduler, scaler, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return best_mae
    
    return objective


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="V12 Optuna Distributed Search")
    parser.add_argument('--env', type=str, default=None,
                        choices=['slurm', 'colab', 'local'],
                        help='Execution environment (auto-detected if not specified)')
    parser.add_argument('--worker-id', type=int, default=0,
                        help='Worker ID for logging')
    parser.add_argument('--n-trials', type=int, default=None,
                        help='Number of trials (default depends on environment)')
    parser.add_argument('--local-db', action='store_true',
                        help='Use local SQLite instead of CockroachDB')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Max training samples (for testing/Colab)')
    parser.add_argument('--base-dir', type=str, default=None,
                        help='Override base directory for data')
    args = parser.parse_args()
    
    # Detect or use specified environment
    env = args.env or detect_environment()
    env_config = get_environment_config(env)
    
    # Override base_dir if specified
    if args.base_dir:
        env_config['base_dir'] = Path(args.base_dir)
    
    # Set number of trials
    n_trials = args.n_trials or env_config['default_trials']
    
    # Print configuration
    print("=" * 60, file=sys.stderr)
    print("V12 Optuna Distributed Search", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    print(f"Environment: {env}", file=sys.stderr)
    print(f"Worker ID: {args.worker_id}", file=sys.stderr)
    print(f"Host: {socket.gethostname()}", file=sys.stderr)
    print(f"Trials: {n_trials}", file=sys.stderr)
    print(f"Base Dir: {env_config['base_dir']}", file=sys.stderr)
    print(f"Database: {'Local SQLite' if args.local_db else 'CockroachDB'}", file=sys.stderr)
    print(f"Max Samples: {args.max_samples or 'All'}", file=sys.stderr)
    print(f"DB Retry: max 10 retries, 2-30s delay", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    
    # Create output directory
    output_dir = env_config['base_dir'] / env_config['output_dir']
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get storage
    if args.local_db:
        storage = f"sqlite:///{output_dir}/optuna_study.db"
    else:
        print("Connecting to CockroachDB...", file=sys.stderr)
        storage = get_optuna_storage()
        print("Connected!", file=sys.stderr)
    
    # Create or load study
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction='minimize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=5),
        load_if_exists=True
    )
    
    print(f"Study '{STUDY_NAME}' loaded/created.", file=sys.stderr)
    print(f"Existing trials: {len(study.trials)}", file=sys.stderr)
    
    # Create objective
    objective = create_objective(env_config, args.max_samples)
    
    # Global trial limit
    GLOBAL_TRIAL_LIMIT = 300
    
    # Run optimization with global limit check
    # Get initial count with retry (only once at startup)
    initial_count = 0
    for attempt in range(5):
        try:
            initial_count = len(study.trials)
            break
        except Exception as e:
            print(f"  Retry getting initial count: {attempt+1}/5", file=sys.stderr)
            time.sleep(3)
    
    remaining_trials = GLOBAL_TRIAL_LIMIT - initial_count
    if remaining_trials <= 0:
        print(f"Global limit reached ({GLOBAL_TRIAL_LIMIT} trials). Exiting.", file=sys.stderr)
        return
    
    # Don't exceed the global limit
    actual_trials = min(n_trials, remaining_trials)
    print(f"Will run {actual_trials} trials (global: {initial_count}/{GLOBAL_TRIAL_LIMIT})", file=sys.stderr)
    
    # No custom callback - let Optuna handle DB naturally with NullPool
    # NullPool ensures connections are opened/closed per operation, not held open
    
    study.optimize(
        objective,
        n_trials=actual_trials,
        show_progress_bar=True,
        gc_after_trial=True,
        # Catch DB errors and retry (don't crash the whole optimization)
        catch=(optuna.exceptions.StorageInternalError,),
    )
    
    # Print results
    print("\n" + "=" * 60, file=sys.stderr)
    print("OPTIMIZATION COMPLETE", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    
    print(f"\nBest trial: {study.best_trial.number}", file=sys.stderr)
    print(f"Best MAE: {study.best_value:.4f}", file=sys.stderr)
    print("\nBest parameters:", file=sys.stderr)
    for key, value in study.best_params.items():
        print(f"  {key}: {value}", file=sys.stderr)
    
    # Save results
    results = {
        'best_trial': study.best_trial.number,
        'best_mae': study.best_value,
        'best_params': study.best_params,
        'n_trials': len(study.trials),
        'worker_id': args.worker_id,
        'environment': env,
        'host': socket.gethostname(),
        'timestamp': datetime.now().isoformat()
    }
    
    results_file = output_dir / f"best_results_{env}_{args.worker_id}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}", file=sys.stderr)


if __name__ == '__main__':
    main()
