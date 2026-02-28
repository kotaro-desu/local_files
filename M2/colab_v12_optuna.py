# V12 Optuna Distributed Search - Colab Setup
# ============================================

# Step 1: Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Step 2: Install dependencies
!pip install -q optuna sqlalchemy-cockroachdb psycopg2-binary timm

# Step 3: Setup SSL certificate for CockroachDB
import urllib.request
from pathlib import Path

cert_path = Path.home() / ".postgresql" / "root.crt"
cert_path.parent.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve(
    "https://cockroachlabs.cloud/clusters/588cf455-4a13-40fc-8a99-77705940ebd8/cert",
    cert_path
)
print(f"Certificate saved to {cert_path}")

# Step 4: Unzip the package (if needed)
import os
XRAIN_DIR = "/content/drive/MyDrive/XRAIN"

# Check if already unzipped
if not os.path.exists(f"{XRAIN_DIR}/dataset"):
    !cd {XRAIN_DIR} && unzip -o colab_package.zip
    print("Package unzipped!")
else:
    print("Package already unzipped")

# Step 5: Check connection to CockroachDB
import optuna

COCKROACH_DB_URL = (
    "cockroachdb://yano:q9eq705-rDDV12x5SiRwHQ@"
    "optuna-db-21132.j77.aws-ap-southeast-1.cockroachlabs.cloud:26257/"
    "defaultdb?sslmode=verify-full"
)

storage = optuna.storages.RDBStorage(
    url=COCKROACH_DB_URL,
    engine_kwargs={
        "connect_args": {
            "sslmode": "verify-full",
            "sslrootcert": str(cert_path),
        }
    }
)

studies = optuna.get_all_study_summaries(storage=storage)
print("\nExisting studies:")
for s in studies:
    best_val = f"{s.best_trial.value:.4f}" if s.best_trial else "N/A"
    print(f"  - {s.study_name}: {s.n_trials} trials, best={best_val}")

# Step 6: Run the distributed search
# Adjust --n-trials and --max-samples as needed
!cd {XRAIN_DIR} && python train_v12_optuna_distributed.py \
    --env colab \
    --base-dir {XRAIN_DIR} \
    --n-trials 30 \
    --max-samples 5000
