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

# Target column: max rain value (maximum of 9 rain columns)
# This simplifies the task to single-value regression

# --- Global cache ---
_GLOBAL_DATA_CACHE = {
    'train_images': None,
    'train_rain': None,
    'val_images': None,
    'val_rain': None,
}


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# --- CSV-BASED DATA LOADING (dataset_v6/regression) ---

def load_regression_data_from_csv(csv_path, max_samples=None, seed=42, image_data_dir=None):
    """
    Load regression data from dataset_v6 CSV file.
    Target: max_rain column (single value per image)
    Returns: images (np.array), max_rain_values (np.array, shape (N,))
    
    Args:
        csv_path: Path to CSV file
        max_samples: Maximum number of samples to load
        seed: Random seed for sampling
        image_data_dir: Override directory for image npz files (updates paths in CSV)
    """
    print(f"  Loading CSV: {csv_path}", file=sys.stderr, flush=True)
    df = pd.read_csv(csv_path)
    
    # Update source_file paths if image_data_dir is provided
    if image_data_dir is not None:
        def update_path(old_path):
            # Extract just the filename from the old path
            filename = os.path.basename(old_path)
            return os.path.join(image_data_dir, filename)
        df['source_file'] = df['source_file'].apply(update_path)
        print(f"  Updated source paths to: {image_data_dir}", file=sys.stderr, flush=True)
    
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


def get_transforms(augment=True):
    if augment:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


class MultiOutputEfficientNetRegression(nn.Module):
    def __init__(self, model_name, dropout=0.2, pretrained=True,
                 head_layers=1, head_hidden_dim=512, head_dropout=0.2):
        super().__init__()
        self.base_model = timm.create_model(model_name, pretrained=pretrained,
                                            drop_rate=dropout, num_classes=0)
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

def save_checkpoint(trial_number, epoch, model, optimizer, scheduler, scaler, best_metric, output_dir='/home/user/yano/workspace/M2/output/checkpoints_reg'):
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


def load_checkpoint(trial_number, model, optimizer, scheduler, scaler, output_dir='/home/user/yano/workspace/M2/output/checkpoints_reg'):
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

def save_final_model(org_name, trial_number, model, best_mae, output_dir='/home/user/yano/workspace/M2/output/best_models_reg'):
    """Save final best model after trial completes with MAE in filename."""
    os.makedirs(output_dir, exist_ok=True)
    path = f'{output_dir}/best_model_{org_name}_trial_{trial_number}_mae{best_mae:.4f}.pt'
    torch.save({
        'trial_number': trial_number,
        'model_state_dict': model.state_dict(),
        'best_mae': best_mae
    }, path)
    print(f"  Saved best model: {os.path.basename(path)}")
    
    # Delete temporary checkpoint
    tmp_path = f'/home/user/yano/workspace/M2/output/checkpoints_reg/trial_{trial_number}.pt'
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    
    return path


def prune_worst_model(org_name, output_dir='/home/user/yano/workspace/M2/output/best_models_reg'):
    """Keep only top K best models (lowest MAE), delete the worst if more than K exist."""
    import re
    import glob
    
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
    freeze_ratio = trial.suggest_categorical('freeze_ratio', [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    
    # Head architecture parameters
    head_layers = trial.suggest_int('head_layers', 1, 3)
    head_hidden_dim = trial.suggest_categorical('head_hidden_dim', [512, 768, 1024])
    head_dropout = trial.suggest_float('head_dropout', 0.1, 0.5)
    
    # Loss function
    loss_type = trial.suggest_categorical('loss_type', ['MAE', 'Huber'])
    
    # Data augmentation multiplier (1x, 2x, 3x) - capped at 10000 samples
    augment_mult = trial.suggest_categorical('augment_mult', [1, 2, 3])
    
    print(f"\nTrial {trial.number}: lr={lr:.2e}, eff_batch={effective_batch_size} (mini={mini_batch_size}x{accum_steps}), "
          f"loss={loss_type}, augment={augment_mult}x, head_layers={head_layers}")
    
    model = MultiOutputEfficientNetRegression(
        'tf_efficientnetv2_s', dropout=dropout,
        head_layers=head_layers, head_hidden_dim=head_hidden_dim, head_dropout=head_dropout
    ).to(device)
    model = model.to(memory_format=torch.channels_last)
    freeze_layers(model, freeze_ratio)
    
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
        transform=get_transforms(augment=True),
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


def run_single_org(org_name, args, device):
    """Run training for a single organization."""
    print(f"\n{'='*60}", file=sys.stderr, flush=True)
    print(f"Starting Regression Training: Org={org_name}", file=sys.stderr, flush=True)
    print(f"{'='*60}", file=sys.stderr, flush=True)
    
    global _GLOBAL_DATA_CACHE
    _GLOBAL_DATA_CACHE = {k: None for k in _GLOBAL_DATA_CACHE}
    gc.collect()
    
    # CSV paths for dataset_v6 regression
    csv_dir = os.path.join(args.base_dir, 'dataset_v6', org_name, 'regression')
    train_csv = os.path.join(csv_dir, 'train.csv')
    val_csv = os.path.join(csv_dir, 'val.csv')
    
    print(f"Train CSV: {train_csv}", file=sys.stderr, flush=True)
    print(f"Val CSV: {val_csv}", file=sys.stderr, flush=True)
    
    # TRAIN
    print("Loading Train Data...", file=sys.stderr, flush=True)
    train_imgs, train_rain = load_regression_data_from_csv(
        train_csv, 
        max_samples=args.max_train_samples, 
        seed=args.seed,
        image_data_dir=args.image_data_dir
    )
    _GLOBAL_DATA_CACHE['train_images'] = train_imgs
    _GLOBAL_DATA_CACHE['train_rain'] = train_rain
    print(f"Train Loaded: {len(train_imgs)} samples", file=sys.stderr, flush=True)
    
    # VAL
    print("Loading Val Data...", file=sys.stderr, flush=True)
    val_imgs, val_rain = load_regression_data_from_csv(
        val_csv, 
        max_samples=args.max_val_samples, 
        seed=args.seed,
        image_data_dir=args.image_data_dir
    )
    _GLOBAL_DATA_CACHE['val_images'] = val_imgs
    _GLOBAL_DATA_CACHE['val_rain'] = val_rain
    print(f"Val Loaded: {len(val_imgs)} samples", file=sys.stderr, flush=True)
    
    print(f"Data Loaded: Train={len(train_imgs)}, Val={len(val_imgs)}")
    
    # --- OPTUNA STUDY ---
    db_dir = os.path.join(args.base_dir, 'DB')
    os.makedirs(db_dir, exist_ok=True)
    storage_url = f"sqlite:///{db_dir}/optuna_{org_name}_v9_regression.db"
    study = optuna.create_study(
        study_name=f"study_{org_name}_v9_regression",
        storage=storage_url,
        load_if_exists=True,
        direction='minimize',  # Minimize MAE
        sampler=TPESampler(seed=args.seed),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    )
    
    study.optimize(lambda t: robust_objective(t, org_name, args.base_dir, device), n_trials=args.trials)
    
    print("\n" + "="*60)
    print(f"Optimization Complete for {org_name}!")
    print("="*60)
    print("Best Params (MAE):", study.best_params)
    print(f"Best MAE: {study.best_value:.4f}")
    
    return study.best_value


# Organization list for mode=my (interval-based training)
ORG_LIST = ['JAXA', 'JMA', 'NOAA', 'NWS', 'WNI', 'Yahoo']


def main():
    print("Starting Regression Training (V9)", file=sys.stderr, flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='pre', choices=['my', 'pre'],
                        help='my: Train on intervals (start-end), pre: Single org training')
    parser.add_argument('--start', type=int, default=1, help='Start interval (1-based) for mode=my')
    parser.add_argument('--end', type=int, default=10, help='End interval (1-based) for mode=my')
    parser.add_argument('--org', type=str, default='JMA', help='Organization for mode=pre')
    parser.add_argument('--trials', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--base_dir', type=str, default='/home/user/yano/workspace/M2')
    parser.add_argument('--image_data_dir', type=str, default='/home/user/yano/workspace/M2/Image_data',
                        help='Directory containing image npz files')
    parser.add_argument('--max_train_samples', type=int, default=None, help='Max training samples')
    parser.add_argument('--max_val_samples', type=int, default=None, help='Max validation samples')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    global MAX_EPOCHS
    MAX_EPOCHS = args.epochs
    
    set_seed(args.seed)
    
    output_dir = os.path.join(args.base_dir, 'output')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.base_dir, 'DB'), exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", file=sys.stderr, flush=True)
    print(f"Mode: {args.mode}", file=sys.stderr, flush=True)
    
    if args.mode == 'my':
        # mode=my: Train on organizations from interval start to end
        # Interval 1-6 corresponds to ORG_LIST indices 0-5
        # For intervals > 6, we cycle through or you can adjust logic as needed
        print(f"Mode=my: Training intervals {args.start} to {args.end}", file=sys.stderr, flush=True)
        
        results = {}
        for interval in range(args.start, args.end + 1):
            # Map interval to organization (1-based to 0-based)
            org_idx = (interval - 1) % len(ORG_LIST)
            org_name = ORG_LIST[org_idx]
            
            print(f"\nInterval {interval}: Training on {org_name}", file=sys.stderr, flush=True)
            best_mae = run_single_org(org_name, args, device)
            results[f"interval_{interval}_{org_name}"] = best_mae
            
            # Clear cache between organizations
            gc.collect()
            torch.cuda.empty_cache()
        
        print("\n" + "="*60)
        print("All Intervals Complete!")
        print("="*60)
        for key, val in results.items():
            print(f"  {key}: MAE={val:.4f}")
    
    else:
        # mode=pre: Single organization training (JMA by default)
        print(f"Mode=pre: Training on {args.org}", file=sys.stderr, flush=True)
        run_single_org(args.org, args, device)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Script failed: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
