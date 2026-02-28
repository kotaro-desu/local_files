#!/usr/bin/env python3
"""
Run 100-epoch trials for top5 configurations from each interval.
Uses the same objective function but with fixed hyperparameters.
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
import argparse
import json
from PIL import Image
import gc
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Import from v11
from train_optuna_v11_regression import (
    RegressionMemoryDataset, MultiOutputEfficientNetRegression, 
    train_one_epoch, validate, collect_interval_data,
    _GLOBAL_PATHS
)

# --- Configuration ---
RESOLUTION = 300
MAX_EPOCHS = 100
PATIENCE = 10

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

# 50-epoch best MAE for comparison
BASELINE_MAE = {
    '0.5_1.5': 0.05981772392988205,
    '0.5_2': 0.11801066994667053,
    '0.5_5': 0.805532693862915,
    '1.5_4': 0.1273876428604126,
}

# Interval definitions
MY_INTERVALS = {
    1: ('0.5_1.5', 0.5, 1.5),
    2: ('0.5_2', 0.5, 2.0),
    3: ('0.5_5', 0.5, 5.0),
    4: ('1.5_4', 1.5, 4.0),
}


def run_fixed_trial(config, interval_name, base_dir, device, trial_idx):
    """Run a single trial with fixed hyperparameters for 100 epochs."""
    
    # Get interval info
    interval_id = [k for k, v in MY_INTERVALS.items() if v[0] == interval_name][0]
    _, min_rain, max_rain = MY_INTERVALS[interval_id]
    
    # Load data
    train_data, val_data = collect_interval_data(base_dir, min_rain, max_rain, seed=42)
    
    if len(train_data[0]) == 0:
        print(f"  No data for interval {interval_name}")
        return None
    
    # Extract config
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
    
    print(f"\n  Config {trial_idx+1}/5 (based on trial {config['trial']}): lr={lr:.2e}, batch={batch_size}, augment={augment_mult}x")
    
    # Setup transforms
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
    
    # Create datasets
    train_dataset = RegressionMemoryDataset(train_data[0], train_data[1], transform=train_transform,
                                       repeat_factor=augment_mult)
    val_dataset = RegressionMemoryDataset(val_data[0], val_data[1], transform=val_transform)
    
    print(f"  Train samples: {len(train_data[0])} -> {len(train_dataset)} (repeat_factor={augment_mult}x)")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    
    # Model
    model = MultiOutputEfficientNetRegression(
        model_name='tf_efficientnetv2_s.in21k_ft_in1k',
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        head_layers=head_layers,
        head_hidden_dim=head_hidden_dim,
        head_dropout=head_dropout
    ).to(device)
    
    # Loss
    if loss_type == 'MSE':
        criterion = nn.MSELoss()
    elif loss_type == 'MAE':
        criterion = nn.L1Loss()
    else:  # Huber
        criterion = nn.HuberLoss(delta=1.0)
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Scheduler
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=MAX_EPOCHS,
                                               steps_per_epoch=len(train_loader))
    
    # Training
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
            
            # Save model
            save_dir = Path(base_dir) / 'output' / 'best_models_reg_v11_100ep'
            save_dir.mkdir(parents=True, exist_ok=True)
            model_path = save_dir / f'best_model_my_{interval_name}_100ep_cfg{trial_idx+1}_mae{best_mae:.4f}.pt'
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
    
    # Cleanup
    del model, train_loader, val_loader, train_dataset, val_dataset
    gc.collect()
    torch.cuda.empty_cache()
    
    return best_mae, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, default='/home/user/yano/workspace/M2')
    parser.add_argument('--interval', type=str, default=None, help='Specific interval to run (e.g., 0.5_1.5)')
    args = parser.parse_args()
    
    # Setup global paths
    _GLOBAL_PATHS['base_dir'] = args.base_dir
    _GLOBAL_PATHS['image_data_dir'] = os.path.join(args.base_dir, 'Image_data')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Results storage
    results = {}
    
    # Check existing completed models
    save_dir = Path(args.base_dir) / 'output' / 'best_models_reg_v11_100ep'
    
    def is_completed(interval_name, config_idx):
        """Check if this config has already been completed"""
        import glob
        pattern = str(save_dir / f'best_model_my_{interval_name}_100ep_cfg{config_idx+1}_mae*.pt')
        matches = glob.glob(pattern)
        return len(matches) > 0
    
    # Run for each interval
    intervals_to_run = [args.interval] if args.interval else list(TOP5_CONFIGS.keys())
    
    for interval_name in intervals_to_run:
        if interval_name not in TOP5_CONFIGS:
            print(f"Unknown interval: {interval_name}")
            continue
            
        print(f"\n{'='*60}")
        print(f"Interval: {interval_name} (50ep baseline MAE: {BASELINE_MAE[interval_name]:.4f})")
        print(f"{'='*60}")
        
        interval_results = []
        
        for idx, config in enumerate(TOP5_CONFIGS[interval_name]):
            # Skip if already completed
            if is_completed(interval_name, idx):
                print(f"\n  Config {idx+1}/5 (trial {config['trial']}): SKIPPED (already completed)")
                continue
                
            result = run_fixed_trial(config, interval_name, args.base_dir, device, idx)
            if result:
                mae, best_epoch = result
                interval_results.append({
                    'config_idx': idx + 1,
                    'original_trial': config['trial'],
                    'mae_100ep': mae,
                    'best_epoch': best_epoch,
                    'mae_50ep_baseline': BASELINE_MAE[interval_name],
                    'improvement': BASELINE_MAE[interval_name] - mae,
                })
        
        results[interval_name] = interval_results
        
        # Summary for this interval
        print(f"\n--- Interval {interval_name} Summary ---")
        print(f"50-epoch baseline MAE: {BASELINE_MAE[interval_name]:.4f}")
        for r in interval_results:
            delta = r['improvement']
            status = "↑ IMPROVED" if delta > 0.001 else ("↓ WORSE" if delta < -0.001 else "≈ SAME")
            print(f"  Config {r['config_idx']} (trial {r['original_trial']}): MAE={r['mae_100ep']:.4f} (best@ep{r['best_epoch']}) {status} ({delta:+.4f})")
    
    # Final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    
    for interval_name, interval_results in results.items():
        if interval_results:
            best_100ep = min(interval_results, key=lambda x: x['mae_100ep'])
            baseline = BASELINE_MAE[interval_name]
            print(f"\n{interval_name}:")
            print(f"  50-epoch best: {baseline:.4f}")
            print(f"  100-epoch best: {best_100ep['mae_100ep']:.4f} (config {best_100ep['config_idx']}, ep {best_100ep['best_epoch']})")
            delta = baseline - best_100ep['mae_100ep']
            if delta > 0.005:
                print(f"  -> SIGNIFICANT IMPROVEMENT: {delta:.4f} - Consider running 200 trials at 100 epochs")
            elif delta > 0.001:
                print(f"  -> Slight improvement: {delta:.4f}")
            elif delta < -0.001:
                print(f"  -> Slight degradation: {delta:.4f} - 50 epochs may be sufficient")
            else:
                print(f"  -> No significant change")


if __name__ == '__main__':
    main()
