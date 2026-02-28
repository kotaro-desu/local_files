import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
import os
import json

# --- 1. 設定ブロック ---
class CFG:
    # パス設定
    BASE_PATH = Path("/home/student/e20/e205748/eff/wni_image_classification").resolve()
    DATASET_SRC_PATH = BASE_PATH / "dataset"
    OUTPUT_DIR = BASE_PATH / "results_tf"

    # モデルと学習のパラメータ
    MODEL_NAME = "EfficientNetV2S"
    IMAGE_SIZE = 384
    BATCH_SIZE = 16 # GPUのVRAMサイズに応じて調整
    EPOCHS = 20
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # データ分割比率 (train, validation, test)
    SPLIT_RATIOS = (0.7, 0.15, 0.15)
    
    # その他
    SEED = 42
    AUTOTUNE = tf.data.AUTOTUNE

# --- 2. データ準備 ---
def prepare_dataframe():
    """
    データセットフォルダをスキャンし、画像ファイルの絶対パスとラベルを持つDataFrameを作成する。
    空のディレクトリやサンプル数が指定数未満のクラスはスキップする。
    """
    print("--- Step 1: データ準備開始 ---")
    CFG.OUTPUT_DIR.mkdir(exist_ok=True)
    
    image_paths = []
    labels = []
    
    if not CFG.DATASET_SRC_PATH.is_dir():
        raise FileNotFoundError(f"データセットフォルダ '{CFG.DATASET_SRC_PATH}' が見つかりません。")

    class_dirs = sorted([d for d in CFG.DATASET_SRC_PATH.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"データセットフォルダ '{CFG.DATASET_SRC_PATH}' にクラスディレクトリが見つかりません。")

    print(f"{len(class_dirs)}個のクラスディレクトリを検出しました。")

    for class_dir in class_dirs:
        files = list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
        
        if not files:
            print(f"警告: ディレクトリ '{class_dir.name}' には画像がありません。スキップします。")
            continue
            
        for img_path in files:
            image_paths.append(str(img_path.resolve())) # 文字列として保存
            labels.append(class_dir.name)

    if not image_paths:
        raise FileNotFoundError("処理できる画像が1枚も見つかりませんでした。")

    df = pd.DataFrame({'filepath': image_paths, 'label': labels})
    
    # === 修正箇所 ===
    # 各クラスのサンプル数を計算
    class_counts = df['label'].value_counts()
    
    # サンプル数が100枚未満のクラスを特定
    MIN_SAMPLES = 100 
    classes_to_remove = class_counts[class_counts < MIN_SAMPLES].index.tolist()
    
    if classes_to_remove:
        print(f"\n警告: 以下のクラスはサンプル数が{MIN_SAMPLES}枚未満のため、データセットから除外されます:")
        # 除外するクラスが多すぎる場合、一部のみ表示
        if len(classes_to_remove) > 20:
            print(classes_to_remove[:20])
            print(f"...他{len(classes_to_remove) - 20}クラス")
        else:
            print(classes_to_remove)
        
        # サンプル数がMIN_SAMPLES以上のクラスのみを保持
        df = df[~df['label'].isin(classes_to_remove)].reset_index(drop=True)

    if len(df) < 1:
        raise ValueError("フィルタリング後、処理できる画像が残っていません。")
    # === 修正ここまで ===

    class_to_idx = {name: i for i, name in enumerate(sorted(df['label'].unique()))}
    idx_to_class = {i: name for name, i in class_to_idx.items()}
    
    with open(CFG.OUTPUT_DIR / 'class_map.json', 'w') as f:
        json.dump(idx_to_class, f, indent=4)
        
    df['label_idx'] = df['label'].map(class_to_idx)
    
    # データ分割前に、フィルタリングによって1サンプルしか残らなかったクラスがないか再チェック
    final_class_counts = df['label'].value_counts()
    if (final_class_counts < 3).any():
        print("\n警告: 100枚フィルタ適用後、サンプル数が3未満になったクラスが存在します。これらも除外します。")
        classes_to_remove_again = final_class_counts[final_class_counts < 3].index.tolist()
        print(classes_to_remove_again)
        df = df[~df['label'].isin(classes_to_remove_again)].reset_index(drop=True)
        # マッピングを再作成
        class_to_idx = {name: i for i, name in enumerate(sorted(df['label'].unique()))}
        idx_to_class = {i: name for name, i in class_to_idx.items()}
        with open(CFG.OUTPUT_DIR / 'class_map.json', 'w') as f:
            json.dump(idx_to_class, f, indent=4)
        df['label_idx'] = df['label'].map(class_to_idx)

    if len(df) < 1:
        raise ValueError("最終フィルタリング後、処理できる画像が残っていません。")

    train_val_df, test_df = train_test_split(
        df, test_size=CFG.SPLIT_RATIOS[2], random_state=CFG.SEED, stratify=df['label_idx']
    )
    val_size = CFG.SPLIT_RATIOS[1] / (CFG.SPLIT_RATIOS[0] + CFG.SPLIT_RATIOS[1])
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_size, random_state=CFG.SEED, stratify=train_val_df['label_idx']
    )
    
    print(f"\nデータ分割完了: Train={len(train_df)}, Validation={len(val_df)}, Test={len(test_df)}")
    print(f"有効なクラス数: {len(class_to_idx)}")
    print("-----------------------------\n")
    return train_df, val_df, test_df, len(class_to_idx)

# --- 3. tf.data パイプライン ---
def get_data_augmentation_model():
    """データ拡張を行うKerasモデルを作成"""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="data_augmentation")

def parse_image(filepath, label):
    """ファイルパスから画像を読み込みデコードする"""
    image = tf.io.read_file(filepath)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [CFG.IMAGE_SIZE, CFG.IMAGE_SIZE])
    return image, label

def create_dataset(df, is_training=True):
    """DataFrameからtf.data.Datasetを作成する"""
    dataset = tf.data.Dataset.from_tensor_slices((df['filepath'].values, df['label_idx'].values))
    dataset = dataset.map(parse_image, num_parallel_calls=CFG.AUTOTUNE)
    
    if is_training:
        data_augmentation = get_data_augmentation_model()
        dataset = dataset.shuffle(buffer_size=len(df), seed=CFG.SEED)
        dataset = dataset.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=CFG.AUTOTUNE)

    dataset = dataset.batch(CFG.BATCH_SIZE)
    dataset = dataset.prefetch(buffer_size=CFG.AUTOTUNE)
    return dataset

# --- 4. モデル定義 ---
def get_model(num_classes):
    """事前学習済みモデルをロードし、ファインチューニング用にヘッドを交換"""
    print("--- Step 3: モデル構築 ---")
    
    # ベースモデルのロード
    base_model = applications.EfficientNetV2S(
        include_top=False,
        weights='imagenet',
        input_shape=(CFG.IMAGE_SIZE, CFG.IMAGE_SIZE, 3)
    )
    
    # ベースモデルの大部分を凍結
    base_model.trainable = False
    
    # 最後の20層のみファインチューニング対象とする
    for layer in base_model.layers[-20:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    # 新しいヘッドの追加
    inputs = keras.Input(shape=(CFG.IMAGE_SIZE, CFG.IMAGE_SIZE, 3))
    # EfficientNetV2には入力のスケーリング層が含まれている
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = keras.Model(inputs, outputs)
    
    print(f"モデル '{CFG.MODEL_NAME}' をロードし、ファインチューニング用に設定しました。")
    print("-----------------------------\n")
    return model

# --- 5. 結果の保存 ---
def save_results(history, test_labels, test_preds, class_names):
    print("\n--- Step 5: 結果の保存 ---")
    
    # 1. 学習曲線のプロット
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()
    
    plot_path = CFG.OUTPUT_DIR / "learning_curves_tf.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"学習曲線のプロットを保存しました: {plot_path}")
    
    # 2. 分類レポートの保存
    report = classification_report(test_labels, test_preds, target_names=class_names, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    report_path = CFG.OUTPUT_DIR / "classification_report_tf.csv"
    report_df.to_csv(report_path)
    print(f"分類レポートを保存しました: {report_path}")
    
    # 3. 混同行列のプロット
    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(max(12, len(class_names)//2), max(10, len(class_names)//2)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    cm_path = CFG.OUTPUT_DIR / "confusion_matrix_tf.png"
    plt.savefig(cm_path)
    plt.close()
    print(f"混同行列を保存しました: {cm_path}")
    print("---------------------------\n")

# --- 6. メイン実行ブロック ---
def main():
    tf.random.set_seed(CFG.SEED)
    np.random.seed(CFG.SEED)
    
    # Step 1 & 2
    train_df, val_df, test_df, num_classes = prepare_dataframe()
    
    if num_classes == 0:
        print("学習対象となるクラスがありません。処理を終了します。")
        return

    print("--- Step 2: tf.data.Dataset作成 ---")
    train_ds = create_dataset(train_df, is_training=True)
    val_ds = create_dataset(val_df, is_training=False)
    test_ds = create_dataset(test_df, is_training=False)
    print("----------------------------------\n")

    # Step 3
    model = get_model(num_classes)
    
    # Step 4: 学習の準備と実行
    print("--- Step 4: 学習プロセス開始 ---")
    
    # 学習率スケジューラ
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=CFG.LEARNING_RATE,
        decay_steps=len(train_ds) * CFG.EPOCHS if len(train_ds) > 0 else 1
    )
    
    # モデルのコンパイル
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=CFG.WEIGHT_DECAY),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # コールバック
    model_checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=str(CFG.OUTPUT_DIR / "best_model_tf.keras"),
        save_best_only=True,
        monitor='val_accuracy',
        mode='max'
    )
    
    # 学習実行
    history = model.fit(
        train_ds,
        epochs=CFG.EPOCHS,
        validation_data=val_ds,
        callbacks=[model_checkpoint_cb]
    )
    
    # 最高のモデルをロードしてテスト
    print("\n--- テストプロセス開始 ---")
    best_model = keras.models.load_model(str(CFG.OUTPUT_DIR / "best_model_tf.keras"))
    
    # 予測
    test_preds_proba = best_model.predict(test_ds)
    test_preds = np.argmax(test_preds_proba, axis=1)
    
    # 正解ラベルの取得
    test_labels = np.concatenate([y for x, y in test_ds], axis=0)
    
    # 結果の保存
    with open(CFG.OUTPUT_DIR / 'class_map.json', 'r') as f:
        idx_to_class = json.load(f)
        class_names = [idx_to_class[str(i)] for i in range(len(idx_to_class))]
        
    save_results(history, test_labels, test_preds, class_names)
    print("全てのプロセスが完了しました。")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
