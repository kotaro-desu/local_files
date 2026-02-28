#!/usr/bin/env python3
"""
Run 100-epoch trials for top5 configurations - Colab version.
Records results to Optuna DB for tracking.

Usage in Colab:
1. Upload this file and train_optuna_v11_regression.py to Colab
2. Mount Google Drive and set BASE_DIR appropriately
3. Set TARGET_INTERVAL and TARGET_CONFIG before running
4. Run the script

Example:
  TARGET_INTERVAL = '0.5_2'  # Options: '0.5_1.5', '0.5_2', '0.5_5', '1.5_4'
  TARGET_CONFIG = 1          # 1-5 (or None to run all 5)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
import timm
from timm.data.auto_augment import rand_augment_transform
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from PIL import Image
import gc
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import optuna

# ============================================================
# CONFIGURATION - EDIT THESE FOR YOUR COLAB ENVIRONMENT
# ============================================================

# Google Drive mount point (after running drive.mount('/content/drive'))
BASE_DIR = '/content/drive/MyDrive/XRAIN'  # Base directory
DB_DIR = '/content/drive/MyDrive/XRAIN/DB_eff_reg'  # Optuna DB location
DATASET_CSV_DIR = '/content/drive/MyDrive/XRAIN/dataset_v6'  # CSV files
IMAGE_DATA_DIR = '/content/drive/MyDrive/XRAIN/datasetv2'  # Image npz files

# Which interval to run (choose one)
TARGET_INTERVAL = '0.5_2'  # Options: '0.5_1.5', '0.5_2', '0.5_5', '1.5_4'

# Which config to run (1-5, or None to run all)
TARGET_CONFIG = None  # Set to 1, 2, 3, 4, or 5 for a specific config

# ============================================================
# END CONFIGURATION
# ============================================================

RESOLUTION = 300
MAX_EPOCHS = 100
PATIENCE = 10

# Global paths
_GLOBAL_PATHS = {'base_dir': BASE_DIR, 'image_data_dir': IMAGE_DATA_DIR, 'db_dir': DB_DIR}

# Top 5 configurations for each interval (exact params from 50-epoch results)
TOP5_CONFIGS = {
    '0.5_1.5': [
        {'lr': 0.00039202599737013884, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 1.9098573235215906e-05, 'dropout': 0.10084554767964099, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.18723191521645755, 'loss_type': 'Huber', 'augment_mult': 3, 'use_randaugment': False, 'trial': 105, 'mae_50ep': 0.05981772392988205},
        {'lr': 0.0003145345168489105, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 8.86809429120322e-05, 'dropout': 0.10026538155830461, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.13535311578016707, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 125, 'mae_50ep': 0.061854615807533264},
        {'lr': 0.0003141779929007101, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 0.00011299505275172681, 'dropout': 0.11459680283508346, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.1433047064711766, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 132, 'mae_50ep': 0.06220772862434387},
        {'lr': 0.0004024505879556029, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 2.599447654728365e-05, 'dropout': 0.10071796504318749, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.20003125740485744, 'loss_type': 'Huber', 'augment_mult': 3, 'use_randaugment': False, 'trial': 106, 'mae_50ep': 0.062246862798929214},
        {'lr': 0.00033660731087782386, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 1.108393702782512e-05, 'dropout': 0.11779208708222906, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.12216296056808892, 'loss_type': 'Huber', 'augment_mult': 3, 'use_randaugment': False, 'trial': 214, 'mae_50ep': 0.06226309761404991},
    ],
    '0.5_2': [
        {'lr': 0.0003515840465694997, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 1.1328456691466988e-05, 'dropout': 0.11191459710236307, 'drop_path_rate': 0.0, 'freeze_ratio': 0.2, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.11832718881687875, 'loss_type': 'Huber', 'augment_mult': 1, 'use_randaugment': False, 'trial': 106, 'mae_50ep': 0.11801066994667053},
        {'lr': 0.0004170123442504299, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 1.3780873357961446e-05, 'dropout': 0.11183220313673208, 'drop_path_rate': 0.0, 'freeze_ratio': 0.2, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.12267524126645916, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 113, 'mae_50ep': 0.11825188249349594},
        {'lr': 0.0003447724420659576, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 1.8815017528099203e-05, 'dropout': 0.1558444010052917, 'drop_path_rate': 0.0, 'freeze_ratio': 0.2, 'head_layers': 2, 'head_hidden_dim': 1024, 'head_dropout': 0.15143272996317525, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 43, 'mae_50ep': 0.12038415670394897},
        {'lr': 0.0002449604998045821, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 1.3661017385967647e-05, 'dropout': 0.12416846854572275, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 1024, 'head_dropout': 0.10593680601419715, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 24, 'mae_50ep': 0.12054377794265747},
        {'lr': 0.00037247449249337467, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 5.513016741095585e-05, 'dropout': 0.10652176294648198, 'drop_path_rate': 0.0, 'freeze_ratio': 0.2, 'head_layers': 2, 'head_hidden_dim': 1024, 'head_dropout': 0.11925270355649964, 'loss_type': 'Huber', 'augment_mult': 1, 'use_randaugment': False, 'trial': 178, 'mae_50ep': 0.12104201316833496},
    ],
    '0.5_5': [
        {'lr': 0.00024080141152411441, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 0.0005117511613056779, 'dropout': 0.18467636701898615, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.2171436406733441, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 77, 'mae_50ep': 0.805532693862915},
        {'lr': 0.00023327313464091822, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 0.0003348175535880241, 'dropout': 0.15576485417285205, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.21117501723116183, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 136, 'mae_50ep': 0.8066306114196777},
        {'lr': 0.0002537306086661574, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 0.00037520219253088684, 'dropout': 0.15527705406657202, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.20640138639911593, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 74, 'mae_50ep': 0.8226122260093689},
        {'lr': 0.00023476395994313125, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 0.00039982046226189326, 'dropout': 0.15134385332611705, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.21020108313450733, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 70, 'mae_50ep': 0.8240953087806702},
        {'lr': 0.00014071081591058828, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 0.0003602714320997131, 'dropout': 0.14790475448692106, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 2, 'head_hidden_dim': 768, 'head_dropout': 0.18658148254426735, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 83, 'mae_50ep': 0.8241621255874634},
    ],
    '1.5_4': [
        {'lr': 0.0006414289389534404, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 1.6552646958721482e-05, 'dropout': 0.3605217189430019, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 1, 'head_hidden_dim': 1024, 'head_dropout': 0.4139577533751798, 'loss_type': 'Huber', 'augment_mult': 2, 'use_randaugment': False, 'trial': 29, 'mae_50ep': 0.1273876428604126},
        {'lr': 0.0005864268086447843, 'batch_size': 128, 'optimizer': 'AdamW', 'weight_decay': 2.261377092357411e-05, 'dropout': 0.29901984560902173, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 1, 'head_hidden_dim': 1024, 'head_dropout': 0.36399945151986746, 'loss_type': 'Huber', 'augment_mult': 3, 'use_randaugment': False, 'trial': 130, 'mae_50ep': 0.13164059817790985},
        {'lr': 0.0006786584072705124, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': 2.180571502232897e-05, 'dropout': 0.32599972655857146, 'drop_path_rate': 0.0, 'freeze_ratio': 0.2, 'head_layers': 1, 'head_hidden_dim': 1024, 'head_dropout': 0.1103558604915561, 'loss_type': 'Huber', 'augment_mult': 3, 'use_randaugment': False, 'trial': 75, 'mae_50ep': 0.13339711725711823},
        {'lr': 0.0005554808859584116, 'batch_size': 128, 'optimizer': 'AdamW', 'weight_decay': 1.1863171120044668e-05, 'dropout': 0.29959577531788445, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 1, 'head_hidden_dim': 1024, 'head_dropout': 0.2179628914987974, 'loss_type': 'Huber', 'augment_mult': 3, 'use_randaugment': False, 'trial': 63, 'mae_50ep': 0.13369911909103394},
        {'lr': 0.0005414167479269196, 'batch_size': 128, 'optimizer': 'AdamW', 'weight_decay': 0.00029802888968884494, 'dropout': 0.3534301557319265, 'drop_path_rate': 0.0, 'freeze_ratio': 0.0, 'head_layers': 1, 'head_hidden_dim': 1024, 'head_dropout': 0.15889966827122676, 'loss_type': 'Huber', 'augment_mult': 3, 'use_randaugment': False, 'trial': 52, 'mae_50ep': 0.1337081342935562},
    ],
}

BASELINE_MAE = {
    '0.5_1.5': 0.05981772392988205,
    '0.5_2': 0.11801066994667053,
    '0.5_5': 0.805532693862915,
    '1.5_4': 0.1273876428604126,
}

MY_INTERVALS = {
    1: ('0.5_1.5', 0.5, 1.5),
    2: ('0.5_2', 0.5, 2.0),
    3: ('0.5_5', 0.5, 5.0),
    4: ('1.5_4', 1.5, 4.0),
}


# ============================================================
# DATASET & MODEL CLASSES (inline for Colab)
# ============================================================

class RegressionMemoryDataset(Dataset):
    """Regression dataset from memory with optional repeat factor"""
    def __init__(self, images, rain_values, transform=None, repeat_factor=1, max_samples=None):
        self.images = images[:max_samples] if max_samples else images
        self.rain_values = rain_values[:max_samples] if max_samples else rain_values
        self.transform = transform
        self.repeat_factor = repeat_factor
        
    def __len__(self):
        return len(self.images) * self.repeat_factor
    
    def __getitem__(self, idx):
        real_idx = idx % len(self.images)
        img = self.images[real_idx]
        
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
            
        rain = torch.tensor([self.rain_values[real_idx]], dtype=torch.float32)
        return img, rain


class MultiOutputEfficientNetRegression(nn.Module):
    """EfficientNetV2 for regression with flexible head"""
    def __init__(self, model_name='tf_efficientnetv2_s.in21k_ft_in1k', 
                 dropout=0.3, drop_path_rate=0.0,
                 head_layers=2, head_hidden_dim=768, head_dropout=0.2):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, 
                                          drop_rate=dropout, drop_path_rate=drop_path_rate)
        
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        
        # Build head
        layers = []
        current_dim = in_features
        for i in range(head_layers - 1):
            layers.extend([
                nn.Linear(current_dim, head_hidden_dim),
                nn.BatchNorm1d(head_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(head_dropout),
            ])
            current_dim = head_hidden_dim
        layers.append(nn.Linear(current_dim, 1))
        self.head = nn.Sequential(*layers)
        
    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, accum_steps=1):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    for i, (imgs, targets) in enumerate(loader):
        imgs, targets = imgs.to(device), targets.to(device)
        
        with torch.cuda.amp.autocast():
            outputs = model(imgs)
            loss = criterion(outputs, targets) / accum_steps
        
        scaler.scale(loss).backward()
        
        if (i + 1) % accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
        
        total_loss += loss.item() * accum_steps
    
    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    
    with torch.no_grad():
        for imgs, targets in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            
            with torch.cuda.amp.autocast():
                outputs = model(imgs)
                loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            all_preds.extend(outputs.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy().flatten())
    
    mae = mean_absolute_error(all_targets, all_preds)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    return total_loss / len(loader), mae, rmse


# ============================================================
# DATA LOADING
# ============================================================

def load_regression_data_from_df(df, seed=42):
    """
    Load images and rain values from a pre-filtered DataFrame.
    Uses source_file and source_index to load from npz files.
    """
    # Update source_file paths to Colab paths
    def update_path(old_path):
        filename = Path(old_path).name
        return str(Path(IMAGE_DATA_DIR) / filename)
    
    df = df.copy()
    df['source_file'] = df['source_file'].apply(update_path)
    
    grouped = df.groupby('source_file')
    
    # Build index mapping
    df['_row_idx'] = np.arange(len(df))
    
    all_images = [None] * len(df)
    rain_values = df['max_rain'].values.astype(np.float32)
    
    for source_file, group in tqdm(grouped, desc="Loading Images"):
        try:
            with np.load(source_file, allow_pickle=True) as data:
                images = data['images']
                for _, row in group.iterrows():
                    idx = int(row['source_index'])
                    row_idx = int(row['_row_idx'])
                    if idx < len(images):
                        all_images[row_idx] = images[idx]
                    else:
                        print(f"  Warning: Index {idx} out of bounds in {source_file}")
                        all_images[row_idx] = np.zeros((300, 300, 3), dtype=np.uint8)
        except Exception as e:
            print(f"  Error loading {source_file}: {e}")
            for _, row in group.iterrows():
                row_idx = int(row['_row_idx'])
                all_images[row_idx] = np.zeros((300, 300, 3), dtype=np.uint8)
    
    # Fill any remaining None values
    for i in range(len(all_images)):
        if all_images[i] is None:
            all_images[i] = np.zeros((300, 300, 3), dtype=np.uint8)
    
    return np.array(all_images), rain_values


def collect_interval_data(base_dir, min_rain, max_rain, seed=42):
    """Collect UNIQUE data from all organizations for a specific rain interval."""
    orgs = ['WNI', 'JMA', 'Yahoo', 'JAXA', 'NOAA', 'NWS']
    
    # Collect all DataFrames first (for deduplication)
    all_train_dfs = []
    all_val_dfs = []
    
    for org in orgs:
        csv_dir = Path(DATASET_CSV_DIR) / org / 'regression'
        train_csv = csv_dir / 'train.csv'
        val_csv = csv_dir / 'val.csv'
        
        if not train_csv.exists():
            print(f"  Skipping {org} (no CSV found)")
            continue
        
        # Load and filter by rain range
        train_df = pd.read_csv(train_csv)
        train_df = train_df[(train_df['max_rain'] >= min_rain) & (train_df['max_rain'] < max_rain)]
        if len(train_df) > 0:
            all_train_dfs.append(train_df)
            print(f"  {org} train: {len(train_df)} samples in interval")
        
        val_df = pd.read_csv(val_csv)
        val_df = val_df[(val_df['max_rain'] >= min_rain) & (val_df['max_rain'] < max_rain)]
        if len(val_df) > 0:
            all_val_dfs.append(val_df)
            print(f"  {org} val: {len(val_df)} samples in interval")
    
    # Merge and deduplicate by source_file + source_index
    if all_train_dfs:
        train_df = pd.concat(all_train_dfs, ignore_index=True)
        train_df['unique_key'] = train_df['source_file'] + '_' + train_df['source_index'].astype(str)
        train_df = train_df.drop_duplicates(subset='unique_key', keep='first')
        print(f"  Train: {len(train_df)} unique images (after dedup)")
        
        # Cap at 10000
        if len(train_df) > 10000:
            np.random.seed(seed)
            train_df = train_df.sample(n=10000, random_state=seed)
            print(f"  Train: capped at 10000 samples")
        
        train_imgs, train_rain = load_regression_data_from_df(train_df, seed)
    else:
        train_imgs, train_rain = np.array([]), np.array([])
    
    if all_val_dfs:
        val_df = pd.concat(all_val_dfs, ignore_index=True)
        val_df['unique_key'] = val_df['source_file'] + '_' + val_df['source_index'].astype(str)
        val_df = val_df.drop_duplicates(subset='unique_key', keep='first')
        
        # Cap val at train/8 ratio (8:1 train:val)
        max_val = max(100, len(train_imgs) // 8)
        if len(val_df) > max_val:
            np.random.seed(seed + 1)
            val_df = val_df.sample(n=max_val, random_state=seed + 1)
        
        print(f"  Val: {len(val_df)} unique images (after dedup, 8:1 ratio)")
        val_imgs, val_rain = load_regression_data_from_df(val_df, seed)
    else:
        val_imgs, val_rain = np.array([]), np.array([])
    
    return (list(train_imgs), list(train_rain)), (list(val_imgs), list(val_rain))


# ============================================================
# DB FUNCTIONS
# ============================================================

def get_study_name(interval_name):
    return f'study_my_{interval_name}_v11_regression'


def get_db_path(base_dir, interval_name):
    return f'sqlite:///{DB_DIR}/optuna_my_{interval_name}_v11_regression.db'


def check_trial_completed(study, config, config_idx):
    """Check if a 100ep trial for this config already exists"""
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        is_100ep = trial.user_attrs.get('is_100ep_trial', False)
        cfg_idx = trial.user_attrs.get('config_idx', -1)
        if is_100ep and cfg_idx == config_idx:
            return True, trial
    return False, None


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def run_fixed_trial(config, interval_name, base_dir, device, config_idx, study):
    """Run a single trial with fixed hyperparameters for 100 epochs."""
    
    interval_id = [k for k, v in MY_INTERVALS.items() if v[0] == interval_name][0]
    _, min_rain, max_rain = MY_INTERVALS[interval_id]
    
    train_data, val_data = collect_interval_data(base_dir, min_rain, max_rain, seed=42)
    
    if len(train_data[0]) == 0:
        print(f"  No data for interval {interval_name}")
        return None
    
    lr = config['lr']
    batch_size = config['batch_size']
    loss_type = config['loss_type']
    augment_mult = config['augment_mult']
    weight_decay = config.get('weight_decay', 1e-05)
    dropout = config.get('dropout', 0.3)
    drop_path_rate = config.get('drop_path_rate', 0.0)
    freeze_ratio = config.get('freeze_ratio', 0.0)
    head_layers = config.get('head_layers', 2)
    head_hidden_dim = config.get('head_hidden_dim', 768)
    head_dropout = config.get('head_dropout', 0.2)
    use_randaugment = config.get('use_randaugment', False)
    
    print(f"\n  Config {config_idx+1}/5 (based on 50ep trial {config['trial']}): lr={lr:.2e}, batch={batch_size}, augment={augment_mult}x")
    
    train_transform = transforms.Compose([
        transforms.Resize((RESOLUTION, RESOLUTION)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    if use_randaugment:
        train_transform = transforms.Compose([
            transforms.Resize((RESOLUTION, RESOLUTION)),
            rand_augment_transform('rand-m9-mstd0.5', {}),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    
    val_transform = transforms.Compose([
        transforms.Resize((RESOLUTION, RESOLUTION)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    train_dataset = RegressionMemoryDataset(train_data[0], train_data[1], transform=train_transform,
                                            repeat_factor=augment_mult)
    val_dataset = RegressionMemoryDataset(val_data[0], val_data[1], transform=val_transform)
    
    print(f"  Train samples: {len(train_data[0])} -> {len(train_dataset)} (repeat_factor={augment_mult}x)")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    
    model = MultiOutputEfficientNetRegression(
        model_name='tf_efficientnetv2_s.in21k_ft_in1k',
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        head_layers=head_layers,
        head_hidden_dim=head_hidden_dim,
        head_dropout=head_dropout
    ).to(device)
    
    if loss_type == 'MSE':
        criterion = nn.MSELoss()
    elif loss_type == 'MAE':
        criterion = nn.L1Loss()
    else:
        criterion = nn.HuberLoss(delta=1.0)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=MAX_EPOCHS,
                                               steps_per_epoch=len(train_loader))
    
    scaler = GradScaler()
    best_mae = float('inf')
    best_epoch = 0
    patience_counter = 0
    
    for epoch in range(MAX_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, accum_steps=1)
        val_loss, val_mae, val_rmse = validate(model, val_loader, criterion, device)
        
        print(f"  Ep {epoch+1}: Loss {train_loss:.4f} | Val Loss {val_loss:.4f} | MAE {val_mae:.4f} | RMSE {val_rmse:.4f}")
        
        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch + 1
            patience_counter = 0
            
            save_dir = Path(base_dir) / 'output' / 'best_models_reg_v11_100ep'
            save_dir.mkdir(parents=True, exist_ok=True)
            model_path = save_dir / f'best_model_my_{interval_name}_100ep_cfg{config_idx+1}_mae{best_mae:.4f}.pt'
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
                'best_mae': best_mae,
                'best_epoch': best_epoch,
            }, model_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    print(f"  -> Best MAE: {best_mae:.4f} at epoch {best_epoch}")
    
    # Record to DB using a simpler approach that avoids distribution conflicts
    # Create a new trial directly in the study
    try:
        # Use tell() approach for recording fixed trials
        frozen_trial = optuna.trial.create_trial(
            params={
                'lr': lr,
                'batch_size': batch_size,
                'optimizer': 'AdamW',
                'weight_decay': weight_decay,
                'dropout': dropout,
                'drop_path_rate': drop_path_rate,
                'freeze_ratio': freeze_ratio,
                'head_layers': head_layers,
                'head_hidden_dim': head_hidden_dim,
                'head_dropout': head_dropout,
                'loss_type': loss_type,
                'augment_mult': augment_mult,
                'use_randaugment': use_randaugment,
            },
            distributions={
                'lr': optuna.distributions.FloatDistribution(1e-5, 1e-2, log=True),
                'batch_size': optuna.distributions.CategoricalDistribution([16, 32, 64, 128]),
                'optimizer': optuna.distributions.CategoricalDistribution(['Adam', 'AdamW', 'SGD']),
                'weight_decay': optuna.distributions.FloatDistribution(1e-6, 1e-2, log=True),
                'dropout': optuna.distributions.FloatDistribution(0.0, 0.5),
                'drop_path_rate': optuna.distributions.FloatDistribution(0.0, 0.3),
                'freeze_ratio': optuna.distributions.CategoricalDistribution([0.0, 0.2, 0.4, 0.6]),
                'head_layers': optuna.distributions.IntDistribution(1, 3),
                'head_hidden_dim': optuna.distributions.CategoricalDistribution([256, 512, 768, 1024]),
                'head_dropout': optuna.distributions.FloatDistribution(0.0, 0.5),
                'loss_type': optuna.distributions.CategoricalDistribution(['MSE', 'MAE', 'Huber']),
                'augment_mult': optuna.distributions.IntDistribution(1, 4),
                'use_randaugment': optuna.distributions.CategoricalDistribution([True, False]),
            },
            values=[best_mae],
            user_attrs={
                'is_100ep_trial': True,
                'max_epochs': MAX_EPOCHS,
                'config_idx': config_idx,
                'original_50ep_trial': config['trial'],
                'mae_50ep': config['mae_50ep'],
                'best_epoch': best_epoch,
                'improvement': config['mae_50ep'] - best_mae,
            },
        )
        study.add_trial(frozen_trial)
        print(f"  -> Recorded to DB as trial with MAE={best_mae:.4f}")
    except Exception as e:
        # If DB recording fails, just save to a separate JSON file
        print(f"  -> Warning: Could not record to DB ({e})")
        results_file = Path(base_dir) / 'output' / 'best_models_reg_v11_100ep' / f'results_my_{interval_name}_cfg{config_idx+1}.json'
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump({
                'config_idx': config_idx,
                'original_50ep_trial': config['trial'],
                'mae_100ep': float(best_mae),
                'best_epoch': best_epoch,
                'mae_50ep': config['mae_50ep'],
                'improvement': float(config['mae_50ep'] - best_mae),
                'config': {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in config.items()},
            }, f, indent=2)
        print(f"  -> Saved results to {results_file}")
    
    del model, train_loader, val_loader, train_dataset, val_dataset
    gc.collect()
    torch.cuda.empty_cache()
    
    return best_mae, best_epoch


# ============================================================
# MAIN
# ============================================================

def main():
    global BASE_DIR, TARGET_INTERVAL, TARGET_CONFIG, DB_DIR, IMAGE_DATA_DIR
    
    _GLOBAL_PATHS['base_dir'] = BASE_DIR
    _GLOBAL_PATHS['image_data_dir'] = IMAGE_DATA_DIR
    _GLOBAL_PATHS['db_dir'] = DB_DIR
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    interval_name = TARGET_INTERVAL
    
    if interval_name not in TOP5_CONFIGS:
        print(f"Unknown interval: {interval_name}")
        print(f"Available: {list(TOP5_CONFIGS.keys())}")
        return
    
    # Load study from DB
    db_path = get_db_path(BASE_DIR, interval_name)
    study_name = get_study_name(interval_name)
    
    try:
        study = optuna.load_study(study_name=study_name, storage=db_path)
        print(f"\nLoaded study '{study_name}' with {len(study.trials)} existing trials")
    except Exception as e:
        print(f"Error loading study: {e}")
        print("Make sure DB files are copied to Google Drive")
        return
    
    print(f"\n{'='*60}")
    print(f"Interval: {interval_name} (50ep baseline MAE: {BASELINE_MAE[interval_name]:.4f})")
    print(f"{'='*60}")
    
    interval_results = []
    
    if TARGET_CONFIG is not None:
        config_indices = [TARGET_CONFIG - 1]
    else:
        config_indices = list(range(5))
    
    for idx in config_indices:
        if idx < 0 or idx >= len(TOP5_CONFIGS[interval_name]):
            print(f"  Invalid config index: {idx+1}")
            continue
        
        config = TOP5_CONFIGS[interval_name][idx]
        
        completed, existing_trial = check_trial_completed(study, config, idx)
        if completed:
            mae = existing_trial.value
            best_epoch = existing_trial.user_attrs.get('best_epoch', -1)
            print(f"\n  Config {idx+1}/5 (trial {config['trial']}): SKIPPED (already in DB, MAE={mae:.4f})")
            interval_results.append({
                'config_idx': idx + 1,
                'original_trial': config['trial'],
                'mae_100ep': mae,
                'best_epoch': best_epoch,
                'mae_50ep_baseline': config['mae_50ep'],
                'improvement': config['mae_50ep'] - mae,
                'skipped': True,
            })
            continue
        
        result = run_fixed_trial(config, interval_name, BASE_DIR, device, idx, study)
        if result:
            mae, best_epoch = result
            interval_results.append({
                'config_idx': idx + 1,
                'original_trial': config['trial'],
                'mae_100ep': mae,
                'best_epoch': best_epoch,
                'mae_50ep_baseline': config['mae_50ep'],
                'improvement': config['mae_50ep'] - mae,
                'skipped': False,
            })
    
    # Summary
    print(f"\n--- Interval {interval_name} Summary ---")
    print(f"50-epoch baseline MAE: {BASELINE_MAE[interval_name]:.4f}")
    for r in interval_results:
        delta = r['improvement']
        status = "↑ IMPROVED" if delta > 0.001 else ("↓ WORSE" if delta < -0.001 else "≈ SAME")
        skipped = " (from DB)" if r.get('skipped') else ""
        print(f"  Config {r['config_idx']} (trial {r['original_trial']}): MAE={r['mae_100ep']:.4f} (best@ep{r['best_epoch']}) {status} ({delta:+.4f}){skipped}")
    
    if interval_results:
        best_100ep = min(interval_results, key=lambda x: x['mae_100ep'])
        baseline = BASELINE_MAE[interval_name]
        print(f"\nBest 100-epoch: {best_100ep['mae_100ep']:.4f} (config {best_100ep['config_idx']})")
        delta = baseline - best_100ep['mae_100ep']
        if delta > 0.005:
            print(f"-> SIGNIFICANT IMPROVEMENT: {delta:.4f}")


if __name__ == '__main__':
    main()
