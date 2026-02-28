"""
process_radar.py — 気象庁1kmメッシュレーダーデータ処理

機能:
  1. generate_images: GRIB2バイナリ → 地図画像生成 + CSV出力（旧 Ggis1km_image_generator.py）
  2. extract_rainfall: GRIB2バイナリ → 特定座標の降雨強度抽出（旧 Re_rainfall_get.py）
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import os
from pathlib import Path
import re
import subprocess
import configparser
import datetime
import csv
import multiprocessing as mp
import glob
import sys

# PROJ4環境変数設定（conda環境用）
try:
    import conda
    conda_file_dir = conda.__file__
    conda_dir = conda_file_dir.split('lib')[0]
    proj_lib = os.path.join(os.path.join(conda_dir, 'share'), 'proj')
    os.environ["PROJ_LIB"] = proj_lib
except ImportError:
    pass

from mpl_toolkits.basemap import Basemap

# 設定読み込み
inifile = configparser.ConfigParser()
inifile.read('./config.ini', 'UTF-8')


# ============================================================
# 共通関数
# ============================================================

def convert_rep_to_level(intensity):
    """
    データ代表値をレベル値(mm/h)に変換する
    https://www.data.jma.go.jp/add/suishin/catalogue/format/ObdObs001_format.pdf
    ※3 1kmメッシュ気象庁レーダー全国合成のレベル値(0~251)に沿って変換する
    """
    intensity_level = np.zeros_like(intensity)
    intensity_level[intensity == 9.999e+20] = 0  # レーダー外の値
    intensity_level[intensity == 0.1] = 0
    intensity_level[intensity == 260] = 255

    step_list = [0.1, 0.25, 0.5, 1.0, 2]
    block_first = [0.25, 2.13, 5.25, 10.5, 181]
    data_num = [18, 12, 10, 170, 38]

    for i, step in enumerate(step_list):
        rep = block_first[i] - step
        for j in range(data_num[i]):
            rep = round(rep + step, 2)
            mmh = round((rep * 2 - step) / 2, 2)
            intensity_level[intensity == rep] = mmh

    return intensity_level


def read_grib2(filepath):
    """GRIB2 binファイルを wgrib2 で読み込み、降雨強度の2Dグリッドを返す"""
    result = subprocess.run(
        ['wgrib2', filepath, '-order', 'we:ns', '-no_header', '-bin', './wgrib2_temp.bin']
    )
    if result.returncode != 0:
        print(f"wgrib2 command failed for {filepath}")
        return None

    if not os.path.exists('./wgrib2_temp.bin'):
        print(f"Temporary file not created for {filepath}")
        return None

    try:
        with open('./wgrib2_temp.bin', mode='rb') as f:
            intensity = np.fromfile(f, dtype='float32')
            if intensity.size != 3360 * 2560:
                raise ValueError(f"File size mismatch: expected {3360 * 2560}, got {intensity.size}")
            intensity = intensity.reshape(3360, 2560)
    except Exception as e:
        print(f"Error reading file {filepath}: {e}")
        return None

    return convert_rep_to_level(intensity)


def make_latlon_grids():
    """全国グリッドの緯度・経度配列を作成する"""
    grid_shape = (3360, 2560)
    lat_step = (48 - 20) / grid_shape[0]
    lon_step = (150 - 118) / grid_shape[1]

    lats = np.zeros((grid_shape[0], 1))
    lons = np.zeros((1, grid_shape[1]))

    for i in range(grid_shape[0]):
        lats[i][0] = 48 - i * lat_step
    for i in range(grid_shape[1]):
        lons[0][i] = 118 + i * lon_step

    lats = np.tile(lats, (1, grid_shape[1]))
    lons = np.tile(lons, (grid_shape[0], 1))

    return lats, lons


# ============================================================
# モード1: 地図画像生成（旧 Ggis1km_image_generator.py）
# ============================================================

def crop_latlon(intensity, city, d):
    """指定座標の周辺を切り出す"""
    lats, lons = make_latlon_grids()

    n = np.where(lats[:, 0] < city[0] + 0.1)[0][0]
    s = np.where(city[0] - 0.1 < lats[:, 0])[0][-1]
    e = np.where(city[1] - 0.1 < lons[0, :])[0][0]
    w = np.where(lons[0, :] < city[1] + 0.1)[0][-1]

    return intensity[n:s, e:w], lats[n:s, e:w], lons[n:s, e:w]


def draw_map_image(nowtime, intensity, city, writer, save_file_path=None):
    """地図上にレーダーデータを描画し、CSV行を書き出す"""
    d = inifile.getint('area', 'd')
    intensity_city, lats_city, lons_city = crop_latlon(intensity, city, d)
    print(nowtime)
    writer.writerow([nowtime, intensity_city[11][7], intensity_city[11][6], intensity_city[10][5]])


def generate_image(nowtime, filepath, writer, save_path=None):
    """GRIB2 → 画像生成 + CSV出力"""
    timestamp = re.findall(r'\d{14}', filepath)[0]
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        save_file_path = os.path.join(save_path, f'{timestamp}.png')
        if os.path.exists(save_file_path):
            return
    else:
        save_file_path = None

    intensity_level = read_grib2(filepath)
    if intensity_level is None:
        return

    city = (inifile.getfloat('center_location', 'latitude'),
            inifile.getfloat('center_location', 'longitude'))

    draw_map_image(nowtime, intensity_level, city, writer, save_file_path=save_file_path)


# ============================================================
# モード2: 特定座標の降雨強度抽出（旧 Re_rainfall_get.py）
# ============================================================

def find_nearest(array, value):
    """配列中の最近傍値のインデックスを返す"""
    return (np.abs(array - value)).argmin()


def get_intensity_at_coords(intensity, lats, lons, coords):
    """指定座標群の降雨強度を抽出する"""
    results = {}
    for key, (lat, lon) in coords.items():
        lat_idx = find_nearest(lats[:, 0], lat)
        lon_idx = find_nearest(lons[0, :], lon)
        results[key] = intensity[lat_idx, lon_idx]
    return results


def extract_rainfall(nowtime, filepath, writer, coords, save_path=None):
    """GRIB2 → 特定座標の降雨強度をCSV出力"""
    timestamp = re.findall(r'\d{14}', filepath)[0]
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        save_file_path = os.path.join(save_path, f'{timestamp}.png')
        if os.path.exists(save_file_path):
            return

    intensity_level = read_grib2(filepath)
    if intensity_level is None:
        return

    lats, lons = make_latlon_grids()
    intensity_at_coords = get_intensity_at_coords(intensity_level, lats, lons, coords)
    row = [nowtime] + [intensity_at_coords[key] for key in coords.keys()]
    writer.writerow(row)


def process_file_extract(filepath, coords, save_path):
    """マルチプロセス用のワーカー関数（降雨強度抽出）"""
    filepath = str(filepath)
    base_time = datetime.datetime(
        int(filepath[19:23]), int(filepath[23:25]), int(filepath[25:27]),
        int(filepath[27:29]), int(filepath[29:31])
    )
    time = base_time + datetime.timedelta(hours=9)
    year, month, day, hour = time.year, time.month, time.day, time.hour

    with open(f'./temp_csv/{os.getpid()}.csv', 'a') as f:
        writer = csv.writer(f)
        if (year == 2023 and month == 12 and day >= 7 and 6 <= hour <= 19) or \
           (year == 2024 and 6 <= hour <= 19):
            extract_rainfall(time, filepath, writer, coords, save_path)


# ============================================================
# メイン
# ============================================================

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'extract'
    bin_path = Path(inifile.get('generate_path', 'bin_path'))
    save_path = inifile.get('generate_path', 'img_path')

    if mode == 'generate':
        # 地図画像生成モード
        with open('./mitako_rainfall_cband.csv', 'a') as f:
            writer = csv.writer(f)
            for filepath in sorted(bin_path.glob('**/*.bin')):
                filepath = str(filepath)
                base_time = datetime.datetime(
                    int(filepath[19:23]), int(filepath[23:25]), int(filepath[25:27]),
                    int(filepath[27:29]), int(filepath[29:31])
                )
                time = base_time + datetime.timedelta(hours=9)
                year, hour = time.year, time.hour
                if (year == 2023 and 6 <= hour <= 19) or (year == 2024 and 6 <= hour <= 19):
                    generate_image(time, filepath, writer, save_path)

    elif mode == 'extract':
        # 座標別降雨強度抽出モード（マルチプロセス）
        coords = {
            "地点A": (26.275, 127.75),
            "地点B": (24.841666666667983, 125.13750000000162),
            "地点C": (26.658333333334546, 127.88750000000225)
        }
        os.makedirs('./temp_csv', exist_ok=True)
        with mp.Pool(mp.cpu_count()) as pool:
            pool.starmap(
                process_file_extract,
                [(fp, coords, save_path) for fp in sorted(bin_path.glob('**/*.bin'))]
            )
        # CSVファイルを結合
        with open('./motobu_wood_rainfall_cBand.csv', 'a') as outfile:
            for filename in glob.glob('./temp_csv/*.csv'):
                with open(filename, 'r') as readfile:
                    outfile.write(readfile.read())
    else:
        print(f'Unknown mode: {mode}')
        print('Usage: python process_radar.py [generate|extract]')
        print('  generate - 地図画像生成 + CSV出力')
        print('  extract  - 特定座標の降雨強度抽出（マルチプロセス）')
