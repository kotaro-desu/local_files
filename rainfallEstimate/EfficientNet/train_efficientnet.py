"""
train_efficientnet.py — EfficientNet による降雨強度推定（分類タスク）

モード:
  - v1: EfficientNetB0（ImageNet転移学習）— npy形式のTrain/Vali/Testデータ使用
  - v2: EfficientNetV2B0（全層学習/転移学習）— StratifiedKFold, データ拡張対応

旧 efficientnet.py と TEST.py を統合。
"""

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
import numpy as np
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from PIL import Image
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error
import seaborn as sns
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications.efficientnet import EfficientNetB0
from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2B0
from sklearn import utils
import keras
from keras.preprocessing.image import ImageDataGenerator
from keras import backend as K
import gc
import argparse
import os


# ============================================================
# モデル定義
# ============================================================

def build_efficientnet_b0(input_shape=(224, 224, 3), num_classes=8):
    """EfficientNetB0（ImageNet転移学習、最後250層凍結）"""
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=output)

    for layer in base_model.layers[:250]:
        layer.trainable = False

    return model


def build_efficientnet_v2(input_shape, num_classes, mode='all'):
    """EfficientNetV2B0（全層学習 or 転移学習）"""
    if mode == 'all':
        base_model = EfficientNetV2B0(weights=None, include_top=False, input_shape=input_shape)
    else:
        base_model = EfficientNetV2B0(weights='imagenet', include_top=False, input_shape=input_shape)

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=output)

    for layer in base_model.layers:
        layer.trainable = (mode == 'all')

    return model


# ============================================================
# 学習・評価の共通関数
# ============================================================

def plot_history(hist, save_path):
    """学習曲線を保存"""
    x_arr = np.arange(len(hist['loss'])) + 1

    fig = plt.figure(figsize=(12, 4))
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(x_arr, hist['loss'], '-o', label='Train loss')
    ax.plot(x_arr, hist['val_loss'], '--<', label='Validation loss')
    ax.legend(fontsize=15)
    ax.set_xlabel('Epoch', size=15)
    ax.set_ylabel('Loss', size=15)

    ax = fig.add_subplot(1, 2, 2)
    ax.plot(x_arr, hist['accuracy'], '-o', label='Train acc.')
    ax.plot(x_arr, hist['val_accuracy'], '--<', label='Validation acc.')
    ax.legend(fontsize=15)
    ax.set_xlabel('Epoch', size=15)
    ax.set_ylabel('Accuracy', size=15)

    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path):
    """混同行列を保存"""
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure()
    sns.heatmap(cm, square=True, cbar=True, annot=True, cmap='Blues')
    plt.savefig(save_path)
    plt.close()


# ============================================================
# V1: EfficientNetB0 シンプル学習
# ============================================================

def train_v1(data_dir='.', result_dir='./Image', result_csv='trainableFalse_rot_30_result.csv'):
    """EfficientNetB0 を使ったシンプルな学習（5回繰り返し）"""
    Train_image = np.load(os.path.join(data_dir, 'Train_image_rot30.npy'))
    Train_label = np.load(os.path.join(data_dir, 'Train_label_rot30.npy'))
    Vali_image = np.load(os.path.join(data_dir, 'base_Vali_image.npy'))
    Vali_label = np.load(os.path.join(data_dir, 'base_Vali_label.npy'))
    Test_image = np.load(os.path.join(data_dir, 'base_Test_image.npy'))
    Test_label = np.load(os.path.join(data_dir, 'base_Test_label.npy'))

    batch_sizes = [10, 16, 32, 64, 128]
    opt_list = [[tf.keras.optimizers.legacy.Adam(learning_rate=0.001), 'Adam']]

    os.makedirs(result_dir, exist_ok=True)

    with open(result_csv, 'a') as f:
        writer = csv.writer(f)
        for op, name in opt_list:
            for ba in batch_sizes:
                valid_scores = []
                valid_losses = []
                for i in range(5):
                    model = build_efficientnet_b0()
                    model.compile(optimizer=op,
                                  loss='sparse_categorical_crossentropy',
                                  metrics=['accuracy'])
                    history = model.fit(Train_image, Train_label,
                                        validation_data=(Vali_image, Vali_label),
                                        epochs=50, batch_size=ba, verbose=1)
                    result = model.evaluate(Test_image, Test_label, verbose=0)

                    valid_losses.append(result[0])
                    valid_scores.append(result[1])
                    writer.writerow([name, ba, i, result])

                    plot_history(history.history,
                                os.path.join(result_dir, f'{name}_{ba}_{i}.png'))
                    pred = np.argmax(model.predict(Test_image), axis=1)
                    plot_confusion_matrix(Test_label, pred,
                                          os.path.join(result_dir, f'confusion_matrix_{name}_{ba}_{i}.png'))

                cv_loss = np.mean(valid_losses)
                cv_score = np.mean(valid_scores)
                writer.writerow([name, ba, cv_loss, cv_score])


# ============================================================
# V2: EfficientNetV2B0 StratifiedKFold + データ拡張
# ============================================================

def train_v2(kinds='wni', data_dir='/home/student/e20/e205748/eff/205748/Data',
             result_dir='/home/student/e20/e205748/eff/205748/Result'):
    """EfficientNetV2B0 を使った学習（StratifiedKFold + データ拡張）"""
    image_path = os.path.join(data_dir, kinds, f'{kinds}_image.npy')
    label_path = os.path.join(data_dir, kinds, f'{kinds}_label.npy')

    X = np.load(image_path)
    y = np.load(label_path)

    datagen = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True
    )

    kf = StratifiedKFold(n_splits=5)
    opt = [
        [tf.keras.optimizers.legacy.Adadelta(learning_rate=0.001), 'Adadelta'],
        [tf.keras.optimizers.legacy.Adam(learning_rate=0.001), 'Adam'],
        [tf.keras.optimizers.legacy.Adagrad(learning_rate=0.001), 'Adagrad'],
        [tf.keras.optimizers.legacy.Adamax(learning_rate=0.001), 'Adamax']
    ]
    learn_modes = ['all', 'transfer']

    csv_path = os.path.join(result_dir, kinds, 'classification', 'result.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    with open(csv_path, 'a') as f:
        writer = csv.writer(f)
        for mode in learn_modes:
            batch_sizes = [10, 16, 32, 64]
            save_dir = os.path.join(result_dir, kinds, 'classification', mode)
            os.makedirs(save_dir, exist_ok=True)

            for op, name in opt:
                for ba in batch_sizes:
                    valid_scores, valid_losses, top3_list, MSE_list = [], [], [], []
                    i = 0
                    for train_idx, val_idx in kf.split(X, y):
                        X_train, X_valid = X[train_idx], X[val_idx]
                        y_train, y_valid = y[train_idx], y[val_idx]
                        origin_len = len(y_train)

                        sheet, height, width, channel = X_train.shape
                        pieces = len(np.unique(y_train))

                        model = build_efficientnet_v2(
                            input_shape=(height, width, channel),
                            num_classes=pieces,
                            mode=mode
                        )

                        # データ拡張（各クラス最低100枚）
                        datagen.fit(X_train)
                        X_aug, y_aug = None, None
                        for class_index in np.unique(y_train):
                            X_cls = X_train[y_train == class_index]
                            while len(X_cls) < 100:
                                X_cls = np.concatenate((X_cls, datagen.flow(X_cls, batch_size=1)[0]))
                            if X_aug is None:
                                X_aug = X_cls
                                y_aug = np.full(len(X_cls), class_index)
                            else:
                                X_aug = np.concatenate((X_aug, X_cls))
                                y_aug = np.concatenate((y_aug, np.full(len(X_cls), class_index)))

                        model.compile(optimizer=op,
                                      loss='sparse_categorical_crossentropy',
                                      metrics=['accuracy'])
                        callback = keras.callbacks.EarlyStopping(monitor='val_loss', patience=15)
                        history = model.fit(
                            datagen.flow(X_aug, y_aug, batch_size=ba),
                            steps_per_epoch=len(X_aug) / ba,
                            epochs=50, verbose=1, callbacks=[callback]
                        )

                        result = model.evaluate(X_valid, y_valid, verbose=0)
                        valid_losses.append(result[0])
                        valid_scores.append(result[1])

                        prediction = np.argmax(model.predict(X_valid), axis=1)
                        mse = mean_squared_error(y_valid, prediction)
                        MSE_list.append(mse)

                        # ±1クラスの許容精度
                        top3_accuracy = 0
                        for j in range(len(y_valid)):
                            allowed = [y_valid[j]]
                            if y_valid[j] - 1 >= 0:
                                allowed.append(y_valid[j] - 1)
                            if y_valid[j] + 1 < 5:
                                allowed.append(y_valid[j] + 1)
                            if prediction[j] in allowed:
                                top3_accuracy += 1
                        top3_accuracy /= len(prediction)
                        top3_list.append(top3_accuracy)

                        writer.writerow([mode, name, ba, i, result, top3_accuracy, origin_len, len(y_aug)])

                        plot_history(history.history, os.path.join(save_dir, f'{name}_{ba}_{i}.png'))
                        plot_confusion_matrix(y_valid, prediction,
                                              os.path.join(save_dir, f'confusion_matrix_{name}_{ba}_{i}.png'))

                        i += 1
                        K.clear_session()
                        del model
                        gc.collect()

                    writer.writerow([mode, name, ba, np.mean(valid_losses), np.mean(valid_scores), np.mean(top3_list)])


# ============================================================
# メイン
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='EfficientNet 降雨強度推定')
    parser.add_argument('version', choices=['v1', 'v2'], help='v1: B0 simple, v2: V2B0 + KFold + augmentation')
    parser.add_argument('--kinds', default='wni', help='データ種別（v2用）')
    parser.add_argument('--data-dir', default='.', help='データディレクトリ')
    parser.add_argument('--result-dir', default='./Image', help='結果出力ディレクトリ')
    args = parser.parse_args()

    if args.version == 'v1':
        train_v1(data_dir=args.data_dir, result_dir=args.result_dir)
    elif args.version == 'v2':
        train_v2(kinds=args.kinds, data_dir=args.data_dir, result_dir=args.result_dir)
