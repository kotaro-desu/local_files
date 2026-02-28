#!/usr/bin/env python3
"""
EfficientNetV2-S Regression with Optuna (V9 - dataset_v6 Format)
- Single-output regression: predicts max_rain (maximum of 9 rainfall points)
- CSV-based data loading (same pattern as v8 binary)
- Objective: Minimize MAE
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
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import argparse
import json
from PIL import Image
import gc
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import sys

# --- Configuration ---
RESOLUTION = 300
MAX_EPOCHS = 50
PATIENCE = 10
DEBUG = False
NUM_GPUS = 1  # Will be updated in main()

# === INTERVAL DEFINITIONS ===
# mode=my: 17 unique intervals from merged class definitions
MY_INTERVALS = {
    1: ('0.5_1.5', 0.5, 1.5),
    2: ('0.5_2', 0.5, 2.0),
    3: ('0.5_5', 0.5, 5.0),
    4: ('1.5_4', 1.5, 4.0),
    5: ('2_4', 2.0, 4.0),
    6: ('2_5', 2.0, 5.0),
    7: ('4_8', 4.0, 8.0),
    8: ('4_10', 4.0, 10.0),
    9: ('5_10', 5.0, 10.0),
    10: ('8_16', 8.0, 16.0),
    11: ('10_20', 10.0, 20.0),
    12: ('10_25', 10.0, 25.0),
    13: ('10_inf', 10.0, 100.0),
    14: ('16_32', 16.0, 32.0),
    15: ('20_inf', 20.0, 100.0),
    16: ('25_inf', 25.0, 100.0),
    17: ('32_inf', 32.0, 100.0),
}

# mode=pre: Single model using JMA data (all 0.5-100mm)
# Uses 2500 samples per JMA class (4 classes) = 10000 total

# Target column: max rain value (maximum of 9 rain columns)
# This simplifies the task to single-value regression

# --- Global cache ---
_GLOBAL_DATA_CACHE = {
    'train_images': None,
    'train_rain': None,
    'val_images': None,
    'val_rain': None,
}

# Global path settings (set in main)
_GLOBAL_PATHS = {
    'base_dir': '/home/user/yano/workspace/M2',
    'image_data_dir': '/home/user/yano/workspace/M2/Image_data',
    'output_dir': '/home/user/yano/workspace/M2/output',
    'db_dir': '/home/user/yano/workspace/M2/DB',
    'best_models_dir': '/home/user/yano/workspace/M2/output/best_models_reg_v11',
    'checkpoints_dir': '/home/user/yano/workspace/M2/output/checkpoints_reg_v11',
}


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# --- CSV-BASED DATA LOADING (dataset_v6/regression) ---

def load_regression_data_from_csv(csv_path, max_samples=None, seed=42):
    """
    Load regression data from dataset_v6 CSV file.
    Target: max_rain column (single value per image)
    Returns: images (np.array), max_rain_values (np.array, shape (N,))
    """
    print(f"  Loading CSV: {csv_path}", file=sys.stderr, flush=True)
    df = pd.read_csv(csv_path)
    
    # Random sampling if max_samples is specified
    if max_samples is not None and len(df) > max_samples:
        np.random.seed(seed)
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    
    print(f"  Samples: {len(df)}", file=sys.stderr, flush=True)
    
    # Extract max_rain from CSV (single value per image)
    max_rain_values = df['max_rain'].values.astype(np.float32)
    
    print(f"  Max rain range: {max_rain_values.min():.3f} - {max_rain_values.max():.3f} mm", file=sys.stderr, flush=True)
    
    # Group by source_file for efficient image loading
    grouped = df.groupby('source_file')
    
    # Build index mapping: (source_file, source_index) -> row position in df
    df['_row_idx'] = np.arange(len(df))
    
    all_images = [None] * len(df)
    
    for source_file, group in tqdm(grouped, desc="Loading Images", file=sys.stderr):
        try:
            with np.load(source_file, allow_pickle=True) as data:
                images = data['images']
                for _, row in group.iterrows():
                    idx = int(row['source_index'])
                    row_idx = int(row['_row_idx'])
                    if idx < len(images):
                        all_images[row_idx] = images[idx]
                    else:
                        print(f"  Warning: Index {idx} out of bounds in {source_file}", file=sys.stderr)
                        all_images[row_idx] = np.zeros((128, 128, 3), dtype=np.uint8)
        except Exception as e:
            print(f"  Error loading {source_file}: {e}", file=sys.stderr)
            for _, row in group.iterrows():
                row_idx = int(row['_row_idx'])
                all_images[row_idx] = np.zeros((128, 128, 3), dtype=np.uint8)
    
    # Fill any remaining None values
    for i in range(len(all_images)):
        if all_images[i] is None:
            all_images[i] = np.zeros((128, 128, 3), dtype=np.uint8)
    
    return np.array(all_images), max_rain_values


class RegressionMemoryDataset(Dataset):
    """Dataset that holds images and max_rain values in memory with optional data repetition."""
    
    def __init__(self, images, max_rain_values, transform=None, repeat_factor=1, max_samples=10000):
        """
        Args:
            images: np.array of images
            max_rain_values: np.array of max_rain values
            transform: torchvision transforms
            repeat_factor: 1, 2, or 3 - how many times to repeat data (for augmentation)
            max_samples: maximum samples after repetition
        """
        self.images = images
        self.max_rain_values = max_rain_values
        self.transform = transform
        
        # Calculate effective length with cap
        base_len = len(images)
        self.effective_len = min(base_len * repeat_factor, max_samples)
        self.repeat_factor = repeat_factor
        
    def __len__(self):
        return self.effective_len
    
    def __getitem__(self, idx):
        # Map idx to actual data index (for repeated data)
        actual_idx = idx % len(self.images)
        
        img = self.images[actual_idx]
        max_rain = self.max_rain_values[actual_idx]
        
        if self.transform:
            img = Image.fromarray(img)
            img = self.transform(img)
        
        # Return single value as scalar tensor
        return img, torch.tensor(max_rain, dtype=torch.float32)


# --- MODEL ---

def freeze_layers(model, freeze_ratio=0.0):
    if freeze_ratio <= 0.0:
        for param in model.parameters():
            param.requires_grad = True
        return
    base = model.base_model
    conv_layers = [m for m in base.modules() if isinstance(m, nn.Conv2d)]
    num_freeze = int(len(conv_layers) * freeze_ratio)
    for module in conv_layers[:num_freeze]:
        for param in module.parameters():
            param.requires_grad = False


def get_transforms(augment=True, use_randaugment=False, randaugment_magnitude=9):
    """Get transforms with optional RandAugment."""
    if augment:
        transform_list = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        ]
        
        if use_randaugment:
            transform_list.append(rand_augment_transform(
                config_str=f'rand-m{randaugment_magnitude}-n2',
                hparams={'translate_const': 30}
            ))
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        return transforms.Compose(transform_list)
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


class MultiOutputEfficientNetRegression(nn.Module):
    def __init__(self, model_name, dropout=0.2, drop_path_rate=0.0, pretrained=True,
                 head_layers=1, head_hidden_dim=512, head_dropout=0.2):
        super().__init__()
        self.base_model = timm.create_model(model_name, pretrained=pretrained,
                                            drop_rate=dropout, 
                                            drop_path_rate=drop_path_rate,
                                            num_classes=0)
        self.num_features = self.base_model.num_features
        
        # Build configurable head
        def build_head(in_features, out_features):
            layers = []
            current_dim = in_features
            
            for i in range(head_layers):
                if i == head_layers - 1:
                    # Last layer: output
                    layers.append(nn.Dropout(dropout))
                    layers.append(nn.Linear(current_dim, out_features))
                else:
                    # Hidden layer
                    layers.append(nn.Dropout(head_dropout))
                    layers.append(nn.Linear(current_dim, head_hidden_dim))
                    layers.append(nn.ReLU(inplace=True))
                    current_dim = head_hidden_dim
            
            return nn.Sequential(*layers)
        
        self.head = build_head(self.num_features, 1)  # Single output: max_rain

    def forward(self, x):
        features = self.base_model(x)
        output = self.head(features)
        return output.squeeze(-1)  # (B,) - single value per image


# --- LOSS FUNCTIONS ---

def get_criterion(loss_type):
    """Get loss function by name."""
    if loss_type == 'MAE':
        return nn.L1Loss()
    elif loss_type == 'Huber':
        return nn.SmoothL1Loss(beta=1.0)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# --- TRAINING LOOP ---

def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, accum_steps=1):
    """Training with gradient accumulation support."""
    model.train()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    
    for i, (images, max_rain) in enumerate(loader):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        max_rain = max_rain.to(device, non_blocking=True)
        
        with autocast():
            outputs = model(images)  # (B,)
            loss = criterion(outputs, max_rain)
            loss = loss / accum_steps  # Scale loss for accumulation
        
        scaler.scale(loss).backward()
        
        if (i + 1) % accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            
            if scheduler and isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
                scheduler.step()
        
        running_loss += loss.item() * accum_steps  # Unscale for logging
    
    # Handle remaining gradients if total steps not divisible by accum_steps
    if len(loader) % accum_steps != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    
    return running_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, max_rain in loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            max_rain = max_rain.to(device, non_blocking=True)
            
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, max_rain)
            
            running_loss += loss.item()
            all_preds.append(outputs.cpu())
            all_targets.append(max_rain.cpu())
    
    avg_loss = running_loss / len(loader) if len(loader) > 0 else 0.0
    
    # Calculate MAE and RMSE
    val_mae = 0.0
    val_rmse = 0.0
    
    if all_preds:
        y_pred = torch.cat(all_preds).numpy()
        y_true = torch.cat(all_targets).numpy()
        
        val_mae = mean_absolute_error(y_true, y_pred)
        val_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    return avg_loss, val_mae, val_rmse


# --- CHECKPOINT UTILS ---

def save_checkpoint(trial_number, epoch, model, optimizer, scheduler, scaler, best_metric, output_dir=None):
    if output_dir is None:
        output_dir = _GLOBAL_PATHS.get('checkpoints_dir', 'checkpoints_reg')
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = f'{output_dir}/trial_{trial_number}.pt'
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict(),
        'best_metric': best_metric
    }, ckpt_path)


def load_checkpoint(trial_number, model, optimizer, scheduler, scaler, output_dir=None):
    if output_dir is None:
        output_dir = _GLOBAL_PATHS.get('checkpoints_dir', 'checkpoints_reg')
    ckpt_path = f'{output_dir}/trial_{trial_number}.pt'
    if os.path.exists(ckpt_path):
        print(f"  [Resume] Loading checkpoint from {ckpt_path}")
        checkpoint = torch.load(ckpt_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        return checkpoint['epoch'], checkpoint['best_metric']
    return 0, float('inf')


# --- TOP-K MODEL MANAGEMENT ---
TOP_K_MODELS = 5

def save_final_model(org_name, trial_number, model, best_mae, output_dir=None):
    """Save final best model after trial completes with MAE in filename."""
    if output_dir is None:
        output_dir = _GLOBAL_PATHS.get('best_models_dir', 'best_models_reg')
    os.makedirs(output_dir, exist_ok=True)
    path = f'{output_dir}/best_model_{org_name}_trial_{trial_number}_mae{best_mae:.4f}.pt'
    torch.save({
        'trial_number': trial_number,
        'model_state_dict': model.state_dict(),
        'best_mae': best_mae
    }, path)
    print(f"  Saved best model: {os.path.basename(path)}")
    
    # Delete temporary checkpoint
    checkpoints_dir = _GLOBAL_PATHS.get('checkpoints_dir', 'checkpoints_reg')
    tmp_path = f'{checkpoints_dir}/trial_{trial_number}.pt'
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    
    return path


def prune_worst_model(org_name, output_dir=None):
    """Keep only top K best models (lowest MAE), delete the worst if more than K exist."""
    import re
    import glob
    
    if output_dir is None:
        output_dir = _GLOBAL_PATHS.get('best_models_dir', 'best_models_reg')
    
    pattern = os.path.join(output_dir, f"best_model_{org_name}_trial_*_mae*.pt")
    existing = glob.glob(pattern)
    
    if len(existing) <= TOP_K_MODELS:
        return  # No pruning needed
    
    # Parse MAE from filenames
    mae_map = {}
    for path in existing:
        match = re.search(r'mae([\d.]+)\.pt$', path)
        if match:
            mae_map[path] = float(match.group(1))
    
    # Sort by MAE (descending) and remove worst (highest MAE)
    sorted_paths = sorted(mae_map.items(), key=lambda x: x[1], reverse=True)
    worst_path = sorted_paths[0][0]
    worst_mae = sorted_paths[0][1]
    
    os.remove(worst_path)
    print(f"  Pruned worst model: {os.path.basename(worst_path)} (MAE={worst_mae:.4f})")


# --- OPTUNA OBJECTIVE ---

def objective(trial, org_name, base_dir, device):
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    # Effective batch size (for gradient behavior) - choose from 64/128
    effective_batch_size = trial.suggest_categorical('batch_size', [64, 128])
    
    # Mini-batch size for VRAM (16 or 32 fits in 24GB)
    mini_batch_size = 16
    accum_steps = effective_batch_size // mini_batch_size  # 4 or 8
    
    optimizer_name = trial.suggest_categorical('optimizer', ['AdamW', 'RAdam'])
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True)
    dropout = trial.suggest_float('dropout', 0.1, 0.4)
    drop_path_rate = trial.suggest_categorical('drop_path_rate', [0.0, 0.1, 0.2, 0.3])  # Stochastic Depth
    freeze_ratio = trial.suggest_categorical('freeze_ratio', [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    
    # Head architecture parameters
    head_layers = trial.suggest_int('head_layers', 1, 3)
    head_hidden_dim = trial.suggest_categorical('head_hidden_dim', [512, 768, 1024])
    head_dropout = trial.suggest_float('head_dropout', 0.1, 0.5)
    
    # Loss function
    loss_type = trial.suggest_categorical('loss_type', ['MAE', 'Huber'])
    
    # Data augmentation multiplier (1x, 2x, 3x) - capped at 10000 samples
    augment_mult = trial.suggest_categorical('augment_mult', [1, 2, 3])
    
    # RandAugment
    use_randaugment = trial.suggest_categorical('use_randaugment', [True, False])
    randaugment_magnitude = trial.suggest_int('randaugment_magnitude', 5, 15) if use_randaugment else 9
    
    print(f"\nTrial {trial.number}: lr={lr:.2e}, eff_batch={effective_batch_size}, "
          f"loss={loss_type}, augment={augment_mult}x, drop_path={drop_path_rate}, randaug={use_randaugment}")
    
    model = MultiOutputEfficientNetRegression(
        'tf_efficientnetv2_s', dropout=dropout, drop_path_rate=drop_path_rate,
        head_layers=head_layers, head_hidden_dim=head_hidden_dim, head_dropout=head_dropout
    ).to(device)
    model = model.to(memory_format=torch.channels_last)
    freeze_layers(model, freeze_ratio)
    
    # Multi-GPU support with DataParallel
    global NUM_GPUS
    if NUM_GPUS > 1:
        print(f"  Using DataParallel with {NUM_GPUS} GPUs", file=sys.stderr)
        model = nn.DataParallel(model)
    
    try:
        model = torch.compile(model, mode='default')
    except Exception:
        pass
    
    if optimizer_name == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.RAdam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    global _GLOBAL_DATA_CACHE
    
    train_ds = RegressionMemoryDataset(
        _GLOBAL_DATA_CACHE['train_images'],
        _GLOBAL_DATA_CACHE['train_rain'],
        transform=get_transforms(augment=True, use_randaugment=use_randaugment, 
                                 randaugment_magnitude=randaugment_magnitude),
        repeat_factor=augment_mult,
        max_samples=10000
    )
    print(f"  Train samples: {len(_GLOBAL_DATA_CACHE['train_images'])} -> {len(train_ds)} (augment={augment_mult}x)")
    
    val_ds = RegressionMemoryDataset(
        _GLOBAL_DATA_CACHE['val_images'],
        _GLOBAL_DATA_CACHE['val_rain'],
        transform=get_transforms(augment=False)
    )
    
    num_workers = 4
    train_loader = DataLoader(train_ds, batch_size=mini_batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=True, prefetch_factor=4, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=mini_batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=True, prefetch_factor=4)
    
    criterion = get_criterion(loss_type)
    
    scaler = GradScaler()
    # Adjust steps_per_epoch for gradient accumulation
    effective_steps_per_epoch = len(train_loader) // accum_steps
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=MAX_EPOCHS,
                                              steps_per_epoch=effective_steps_per_epoch)
    
    start_epoch = 0
    best_mae = float('inf')
    patience_counter = 0
    
    # Resume
    resume_from = trial.user_attrs.get("resume_from_trial_id", None)
    if resume_from is not None:
        start_epoch, best_metric_val = load_checkpoint(resume_from, model, optimizer, scheduler, scaler)
        if start_epoch > 0:
            best_mae = best_metric_val
            print(f"  [Resume] Resuming from Epoch {start_epoch+1}")
    
    for epoch in range(start_epoch, MAX_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, accum_steps)
        val_loss, val_mae, val_rmse = validate(model, val_loader, criterion, device)
        
        print(f"  Ep {epoch+1}: Loss {train_loss:.4f} | MAE {val_mae:.4f} | RMSE {val_rmse:.4f}")
        
        save_checkpoint(trial.number, epoch+1, model, optimizer, scheduler, scaler, min(best_mae, val_mae))
        
        trial.report(val_mae, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
        
        if val_mae < best_mae:
            best_mae = val_mae
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= PATIENCE:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    # Save final best model and prune worst if needed
    save_final_model(org_name, trial.number, model, best_mae)
    prune_worst_model(org_name)
    
    del model, optimizer, train_loader, val_loader, scaler
    gc.collect()
    torch.cuda.empty_cache()
    
    return best_mae


def robust_objective(trial, org, base_dir, device):
    try:
        return objective(trial, org, base_dir, device)
    except RuntimeError as e:
        if 'out of memory' in str(e):
            print(f"Trial {trial.number} failed with OOM. Pruning.", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            raise optuna.TrialPruned()
        print(f"Trial {trial.number} failed with error: {e}", flush=True)
        raise e


def main():
    print("Starting Regression Training (V11)", file=sys.stderr, flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='my', choices=['my', 'pre'],
                        help='my=17 interval models, pre=single JMA model')
    parser.add_argument('--start', type=int, default=1, help='Start interval (1-17 for mode=my)')
    parser.add_argument('--end', type=int, default=17, help='End interval (1-17 for mode=my)')
    parser.add_argument('--trials', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--base_dir', type=str, default='/home/user/yano/workspace/M2')
    parser.add_argument('--image_data_dir', type=str, default='/home/user/yano/workspace/M2/Image_data',
                        help='Directory containing image npz files')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    global MAX_EPOCHS, NUM_GPUS, _GLOBAL_PATHS
    MAX_EPOCHS = args.epochs
    
    # Set global paths
    _GLOBAL_PATHS['base_dir'] = args.base_dir
    _GLOBAL_PATHS['image_data_dir'] = args.image_data_dir
    _GLOBAL_PATHS['output_dir'] = os.path.join(args.base_dir, 'output')
    _GLOBAL_PATHS['db_dir'] = os.path.join(args.base_dir, 'DB')
    _GLOBAL_PATHS['best_models_dir'] = os.path.join(args.base_dir, 'output', 'best_models_reg_v11')
    _GLOBAL_PATHS['checkpoints_dir'] = os.path.join(args.base_dir, 'output', 'checkpoints_reg_v11')
    
    set_seed(args.seed)
    
    os.makedirs(os.path.join(args.base_dir, 'logs'), exist_ok=True)
    os.makedirs(_GLOBAL_PATHS['db_dir'], exist_ok=True)
    os.makedirs(_GLOBAL_PATHS['best_models_dir'], exist_ok=True)
    os.makedirs(_GLOBAL_PATHS['checkpoints_dir'], exist_ok=True)
    
    # Detect GPUs
    if torch.cuda.is_available():
        NUM_GPUS = torch.cuda.device_count()
        print(f"CUDA Available: {NUM_GPUS} GPU(s) detected", file=sys.stderr, flush=True)
        for i in range(NUM_GPUS):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", file=sys.stderr, flush=True)
        device = torch.device('cuda')
    else:
        NUM_GPUS = 0
        device = torch.device('cpu')
        print("CUDA not available, using CPU", file=sys.stderr, flush=True)
    
    if args.mode == 'pre':
        # mode=pre: Single model using JMA data (all 0.5-100mm)
        run_pre_mode(args, device)
    else:
        # mode=my: Train interval-specific models
        run_my_mode(args, device)


def run_pre_mode(args, device):
    """mode=pre: Single JMA-based model for entire 0.5-100mm range."""
    print("=" * 60)
    print("MODE=PRE: Training single JMA regression model")
    print("=" * 60)
    
    # Load JMA regression data
    csv_dir = os.path.join(args.base_dir, 'dataset_v6', 'JMA', 'regression')
    train_csv = os.path.join(csv_dir, 'train.csv')
    val_csv = os.path.join(csv_dir, 'val.csv')
    
    # Load with balanced sampling: 2500 per class × 4 = 10000
    print("Loading JMA Train Data (balanced sampling)...", file=sys.stderr, flush=True)
    train_df = pd.read_csv(train_csv)
    
    # Sample 2500 per class
    sampled_dfs = []
    for cls in train_df['merged_class'].unique():
        cls_df = train_df[train_df['merged_class'] == cls]
        n_sample = min(2500, len(cls_df))
        sampled_dfs.append(cls_df.sample(n=n_sample, random_state=args.seed))
    train_df = pd.concat(sampled_dfs).sample(frac=1, random_state=args.seed)
    
    print(f"  Sampled {len(train_df)} training samples")
    
    global _GLOBAL_DATA_CACHE
    _GLOBAL_DATA_CACHE = {k: None for k in _GLOBAL_DATA_CACHE}
    gc.collect()
    
    train_imgs, train_rain = load_regression_data_from_df(train_df, args.seed)
    _GLOBAL_DATA_CACHE['train_images'] = train_imgs
    _GLOBAL_DATA_CACHE['train_rain'] = train_rain
    
    # 8:1 train:val ratio
    max_val = max(100, len(train_imgs) // 8)
    val_imgs, val_rain = load_regression_data_from_csv(val_csv, max_samples=max_val, seed=args.seed)
    _GLOBAL_DATA_CACHE['val_images'] = val_imgs
    _GLOBAL_DATA_CACHE['val_rain'] = val_rain
    
    print(f"Data Loaded: Train={len(train_imgs)}, Val={len(val_imgs)} (8:1 ratio)")
    
    # Run Optuna
    storage_url = f"sqlite:///{_GLOBAL_PATHS['db_dir']}/optuna_pre_JMA_v11_regression.db"
    study = optuna.create_study(
        study_name="study_pre_JMA_v11_regression",
        storage=storage_url,
        load_if_exists=True,
        direction='minimize',
        sampler=TPESampler(seed=args.seed),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    )
    
    # Calculate remaining trials (count ALL trials including pruned)
    total_trials = len(study.trials)
    remaining = max(0, args.trials - total_trials)
    print(f"Total trials: {total_trials}, Remaining: {remaining}")
    
    if remaining > 0:
        study.optimize(lambda t: robust_objective(t, 'JMA_pre', args.base_dir, device), n_trials=remaining)
    
    print(f"\nBest MAE: {study.best_value:.4f}")
    print(f"Best Params: {study.best_params}")


def run_my_mode(args, device):
    """mode=my: Train interval-specific models."""
    start_interval = args.start
    end_interval = args.end
    
    print("=" * 60)
    print(f"MODE=MY: Training intervals {start_interval} to {end_interval}")
    print("=" * 60)
    
    for interval_id in range(start_interval, end_interval + 1):
        if interval_id not in MY_INTERVALS:
            print(f"Warning: Interval {interval_id} not defined, skipping")
            continue
        
        interval_name, min_rain, max_rain = MY_INTERVALS[interval_id]
        
        print(f"\n{'=' * 60}")
        print(f"Training Interval {interval_id}: {interval_name} ({min_rain}~{max_rain}mm)")
        print(f"{'=' * 60}")
        
        # Collect data from all organizations that use this interval
        train_all, val_all = collect_interval_data(args.base_dir, min_rain, max_rain, args.seed)
        
        if len(train_all[0]) < 100:
            print(f"  Warning: Only {len(train_all[0])} samples, skipping interval")
            continue
        
        global _GLOBAL_DATA_CACHE
        _GLOBAL_DATA_CACHE = {k: None for k in _GLOBAL_DATA_CACHE}
        gc.collect()
        torch.cuda.empty_cache()
        
        _GLOBAL_DATA_CACHE['train_images'] = train_all[0]
        _GLOBAL_DATA_CACHE['train_rain'] = train_all[1]
        _GLOBAL_DATA_CACHE['val_images'] = val_all[0]
        _GLOBAL_DATA_CACHE['val_rain'] = val_all[1]
        
        print(f"  Data Loaded: Train={len(train_all[0])}, Val={len(val_all[0])}")
        
        # Run Optuna
        storage_url = f"sqlite:///{_GLOBAL_PATHS['db_dir']}/optuna_my_{interval_name}_v11_regression.db"
        study = optuna.create_study(
            study_name=f"study_my_{interval_name}_v11_regression",
            storage=storage_url,
            load_if_exists=True,
            direction='minimize',
            sampler=TPESampler(seed=args.seed),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5)
        )
        
        # Calculate remaining trials (count ALL trials including pruned)
        total_trials = len(study.trials)
        remaining = max(0, args.trials - total_trials)
        print(f"  Total trials: {total_trials}, Remaining: {remaining}")
        
        if remaining > 0:
            study.optimize(lambda t: robust_objective(t, f'my_{interval_name}', args.base_dir, device), 
                           n_trials=remaining)
        
        print(f"  Interval {interval_id} Best MAE: {study.best_value:.4f}")
    
    print("\n" + "=" * 60)
    print("All intervals complete!")
    print("=" * 60)


def collect_interval_data(base_dir, min_rain, max_rain, seed):
    """Collect UNIQUE data from all organizations for a specific rain interval."""
    orgs = ['WNI', 'JMA', 'Yahoo', 'JAXA', 'NOAA', 'NWS']
    
    # Collect all DataFrames first (for deduplication)
    all_train_dfs = []
    all_val_dfs = []
    
    for org in orgs:
        csv_dir = os.path.join(base_dir, 'dataset_v6', org, 'regression')
        train_csv = os.path.join(csv_dir, 'train.csv')
        val_csv = os.path.join(csv_dir, 'val.csv')
        
        if not os.path.exists(train_csv):
            continue
        
        # Load and filter by rain range
        train_df = pd.read_csv(train_csv)
        train_df = train_df[(train_df['max_rain'] >= min_rain) & (train_df['max_rain'] < max_rain)]
        if len(train_df) > 0:
            all_train_dfs.append(train_df)
        
        val_df = pd.read_csv(val_csv)
        val_df = val_df[(val_df['max_rain'] >= min_rain) & (val_df['max_rain'] < max_rain)]
        if len(val_df) > 0:
            all_val_dfs.append(val_df)
    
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
    
    return (train_imgs, train_rain), (val_imgs, val_rain)


def load_regression_data_from_df(df, seed=42):
    """Load images and rain values from a pre-filtered DataFrame."""
    # Update source_file paths to current image_data_dir
    global _GLOBAL_PATHS
    image_data_dir = _GLOBAL_PATHS.get('image_data_dir', '/home/user/yano/workspace/M2/Image_data')
    def update_path(old_path):
        filename = os.path.basename(old_path)
        return os.path.join(image_data_dir, filename)
    df = df.copy()
    df['source_file'] = df['source_file'].apply(update_path)
    
    grouped = df.groupby('source_file')
    
    all_images = []
    all_rain = []
    
    for source_file, group in tqdm(grouped, desc="Loading Images", file=sys.stderr):
        try:
            with np.load(source_file, allow_pickle=True) as data:
                images = data['images']
                for _, row in group.iterrows():
                    idx = int(row['source_index'])
                    img = images[idx]
                    rain_val = float(row['max_rain'])
                    all_images.append(img)
                    all_rain.append(rain_val)
        except Exception as e:
            print(f"  Error loading {source_file}: {e}", file=sys.stderr)
            continue
    
    return np.array(all_images), np.array(all_rain)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Script failed: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

