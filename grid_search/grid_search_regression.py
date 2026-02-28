from sklearn.model_selection import ParameterGrid
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
import numpy as np
from sklearn.model_selection import train_test_split
from PIL import Image
import glob
import matplotlib.pyplot as plt
import csv
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Flatten, BatchNormalization
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2B0
from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2B1
from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2B2
from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2B3
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from sklearn import utils
import keras
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras import backend as K
import gc
from collections import Counter
import os

# データ拡張と保存用の関数
def augment_and_save_data(X_train, y_train, augmentation_count, level, fold_index):
    datagen = ImageDataGenerator(
        rotation_range=30, 
        width_shift_range=0.1, 
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True
    )
    datagen.fit(X_train)
    X_augmented, y_augmented = X_train, y_train

    while len(y_augmented) < augmentation_count:
        augmented_image, augmented_label = datagen.flow(X_train, y_train, batch_size=1).__next__()
        X_augmented = np.concatenate((X_augmented, augmented_image))
        y_augmented = np.concatenate((y_augmented, augmented_label))

    X_augmented, y_augmented = utils.shuffle(X_augmented, y_augmented)

    data[f"data_augmented/level_{level}_fold_{fold_index}_aug_{augmentation_count}_X.npy"] = X_augmented
    data[f"data_augmented/level_{level}_fold_{fold_index}_aug_{augmentation_count}_y.npy"] = y_augmented

    # データを保存
    #np.save(f"data_augmented/level_{level}_fold_{fold_index}_aug_{augmentation_count}_X.npy", X_augmented)
    #np.save(f"data_augmented/level_{level}_fold_{fold_index}_aug_{augmentation_count}_y.npy", y_augmented)

def EfficientNet_all(input_shape, num_classes):
    base_model = EfficientNetV2B0(weights=None, include_top=False, input_shape=input_shape)

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1)(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=output)

    num_layers = len(base_model.layers)

    for layer in base_model.layers[:num_layers]:
        layer.trainable = True

    #for layer in base_model.layers[200:250]:
        #layer.trainable = True

    return model

def EfficientNet_transfer(input_shape, num_classes):
    base_model = EfficientNetV2B0(weights='imagenet', include_top=False, input_shape=input_shape)

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1)(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=output)

    num_layers = len(base_model.layers)

    for layer in base_model.layers[:num_layers]:
        layer.trainable = False

    return model

# Define grid search parameters
param_grid = {
    "batch_size": [10, 16, 32],
    "learning_rate": [1e-3],
    "optimizer": ["adam", "Adagrad", "Adamax"],
    "mode": ["all", "transfer"],
}

# Initialize results tracking variables
best_accuracy = 0
best_params = None

kinds = "jaxa"

if kinds=="nws":
    class_num = 3
    lon=5
    original_image_counts = [590,	86,	63]
elif kinds=="jma":
    class_num = 4
    lon=1
    original_image_counts = [275,	304,	68,	63]
elif kinds=="wni":
    class_num=5
    lon=0
    original_image_counts = [275,	133,	140,	79,	84]
elif kinds=="yahoo":
    class_num=6
    lon=2
    original_image_counts = [275,	133,	140,	53,	46,	63]
elif kinds=="jaxa":
    class_num=7
    lon=3
    original_image_counts = [135,	140,	133,	89,	81,	68,	63]
elif kinds=="noaa":
    class_num=13
    lon=4
    original_image_counts = [44,	91,	96,	43,	79,	53,	53,	35,	50,	31,	22,	46,	63]

# 元の画像数を各レベルごとに設定（例としての数値）
augmentation_factors = [2, 3, 4]

#[275,	133,	140,	79,	84] 5
#[275,	304,	68,	63] 4
#[275,	133,	140,	53,	46,	63] 6
#[135,	140,	133,	89,	81,	68,	63] 7
#[44,	91,	96,	43,	79,	53,	53,	35,	50,	31,	22,	46,	63] 13
#[590,	86,	63] 3

data = {}
# データの準備と保存
for level in range(1, class_num + 1):
    original_image_count = original_image_counts[level - 1]
    augmentation_counts = [original_image_count * factor for factor in augmentation_factors]

    for fold_index in range(1, 3):  # 2回のデータ分割
        # データの読み込み
        X_train = np.load(f"/home/student/e20/e205748/eff/2024/Data/split/data{fold_index}_X_train.npy")
        y_train = np.load(f"/home/student/e20/e205748/eff/2024/Data/split/data{fold_index}_y_train.npy")
        # クラスごとのデータのみ抽出
        ten_image = []
        ten_label = []


        for im, la in zip(X_train, y_train):
            if kinds=="nws":
                if level==1:
                    if float(la[6])>0.0 and float(la[6])<5.0:
                        ten_image.append(im)
                        ten_label.append(la[6])
                elif level==2:
                    if float(la[6])>=5.0 and float(la[6])<10.0:
                        ten_image.append(im)
                        ten_label.append(la[6])
                elif level==3:
                    if float(la[6])>=10.0:
                        ten_image.append(im)
                        ten_label.append(la[6])
            else:
                if la[lon]==level:
                    ten_image.append(im)
                    ten_label.append(la[6])

        X_train = np.array(ten_image)
        y_train = np.array(ten_label)

        X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, test_size=0.125, shuffle=True, random_state=42)

        X_test = np.load(f"/home/student/e20/e205748/eff/2024/Data/split/data{fold_index}_X_test.npy")
        y_test = np.load(f"/home/student/e20/e205748/eff/2024/Data/split/data{fold_index}_y_test.npy")

        ten_image = []
        ten_label = []

        for im, la in zip(X_test, y_test):
            if kinds=="nws":
                if level==1:
                    if float(la[6])>0.0 and float(la[6])<5.0:
                        ten_image.append(im)
                        ten_label.append(la[6])
                elif level==2:
                    if float(la[6])>=5.0 and float(la[6])<10.0:
                        ten_image.append(im)
                        ten_label.append(la[6])
                elif level==3:
                    if float(la[6])>=10.0:
                        ten_image.append(im)
                        ten_label.append(la[6])
            else:
                if la[lon]==level:
                    ten_image.append(im)
                    ten_label.append(la[6])

        X_test = np.array(ten_image)
        y_test = np.array(ten_label)

        print(y_valid.shape)
        print(y_valid)


        # 拡張データの生成と保存
        for aug_count in augmentation_counts:
            augment_and_save_data(X_train, y_train, aug_count, level, fold_index)

        data[f"data_augmented/level_{level}_fold_{fold_index}_X_valid.npy"] = X_valid
        data[f"data_augmented/level_{level}_fold_{fold_index}_y_valid.npy"] = y_valid 
        data[f"data_augmented/level_{level}_fold_{fold_index}_X_test.npy"] = X_test
        data[f"data_augmented/level_{level}_fold_{fold_index}_y_test.npy"] = y_test
        #np.save(f"data_augmented/level_{level}_fold_{fold_index}_X_valid.npy", X_valid)
        #np.save(f"data_augmented/level_{level}_fold_{fold_index}_y_valid.npy", y_valid)
        print(f"lebel_{level},   fold_{fold_index}")

all_model_template = EfficientNet_all(input_shape=(224, 224, 3), num_classes=1)
transfer_model_template = EfficientNet_transfer(input_shape=(224, 224, 3), num_classes=1)


# Iterate over each class (assuming 5-class classification in this example)
for level in range(1, class_num+1):
    original_image_count = original_image_counts[level - 1]

    # Augmentation count variations for this level
    param_grid["augmentation_count"] = [original_image_count * factor for factor in augmentation_factors]

    best_mse = 0.0

    if level>=1 and level<=4:
        continue
    else:
        # Grid search over all parameter combinations
        with open(f'/home/student/e20/e205748/eff/grid_search/regression/{kinds}_{level}_grid_result.csv', 'a') as f:
            writer = csv.writer(f)

            for params in ParameterGrid(param_grid):
                print(f"Testing configuration for Level {level}: {params}")

                # Set batch size, learning rate, optimizer, etc.
                batch_size = params["batch_size"]
                learning_rate = params["learning_rate"]
                optimizer_name = params["optimizer"]
                mode = params["mode"]
                augmentation_count = params["augmentation_count"]

                # Track metrics over 2-fold evaluation
                fold_mses = []
                fold_maes = []

                for fold_index in range(2):  # Use only the first 2 folds
                    fold_index += 1
                    X_train_augmented = data[f"data_augmented/level_{level}_fold_{fold_index}_aug_{augmentation_count}_X.npy"]
                    y_train_augmented = data[f"data_augmented/level_{level}_fold_{fold_index}_aug_{augmentation_count}_y.npy"]
                    X_valid_fold = data[f"data_augmented/level_{level}_fold_{fold_index}_X_valid.npy"]
                    y_valid_fold = data[f"data_augmented/level_{level}_fold_{fold_index}_y_valid.npy"]
                    X_test_fold = data[f"data_augmented/level_{level}_fold_{fold_index}_X_test.npy"]
                    y_test_fold = data[f"data_augmented/level_{level}_fold_{fold_index}_y_test.npy"]

                    if mode == "all":
                        model = keras.models.clone_model(all_model_template)
                        model.set_weights(all_model_template.get_weights())
                    elif mode == "transfer":
                        model = keras.models.clone_model(transfer_model_template)
                        model.set_weights(transfer_model_template.get_weights())
                    

                    optimizer = None
                    # Initialize the optimizer
                    if optimizer_name == "adam":
                        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
                    elif optimizer_name == "Adagrad":
                        optimizer = tf.keras.optimizers.Adagrad(learning_rate=learning_rate)
                    elif optimizer_name == "Adamax":
                        optimizer = tf.keras.optimizers.Adamax(learning_rate=learning_rate)

                    # Compile the model for regression
                    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

                    # Train the model
                    callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)
                    history = model.fit(X_train_augmented, y_train_augmented,
                                        batch_size=batch_size, epochs=50,
                                        validation_data=(X_valid_fold, y_valid_fold),
                                        callbacks=[callback],
                                        verbose=0)

                    # Evaluate the model on validation fold
                    result = model.evaluate(X_test_fold, y_test_fold, verbose=0)
                    val_loss, val_mae = result[0], result[1]
                    fold_mses.append(val_loss)
                    fold_maes.append(val_mae)

                # Calculate the average metrics across the 2 folds
                avg_mse = np.mean(fold_mses)
                avg_mae = np.mean(fold_maes)

                # Track the best model based on MSE
                if avg_mse < best_mse:
                    best_mse = avg_mse
                    best_params = params

                # Log results
                writer.writerow([params, avg_mse, avg_mae])

                # Clear model to release memory
                K.clear_session()
                del model
                gc.collect()

# Save best parameters and score
with open(f'/home/student/e20/e205748/eff/grid_search/regression/{kinds}_best_params.txt', 'a') as final_score:
    final_score.write(f"Best parameters for Level {level}: {best_params}\n")
    final_score.write(f"Best validation MSE for Level {level}: {best_mse}\n")

print(f"Best parameters for Level {level}: {best_params}")
print(f"Best validation MSE for Level {level}: {best_mse}")