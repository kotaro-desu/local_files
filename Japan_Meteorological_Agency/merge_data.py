"""
merge_data.py — 本部（motobu）の降雨量データ統合スクリプト

機能:
  1. merge_csv(): motobu/ 内の分割CSVファイルを motobu_cband.csv に結合
  2. merge_rainfall(): 木造雨量計データと Cバンドレーダーデータを時刻ベースで最近傍結合
"""

import csv
import glob
import pandas as pd
import os


def merge_csv(input_dir='./motobu', output_file='./motobu_cband.csv'):
    """motobu/ 内の複数CSVファイルを1つのCSVに結合する"""
    files = glob.glob(f'{input_dir}/*.csv')
    with open(output_file, 'a') as f:
        writer = csv.writer(f)
        for path in files:
            with open(path, 'r') as h:
                reader = csv.reader(h)
                for row in reader:
                    writer.writerow(row)
    print(f'Merged {len(files)} files into {output_file}')


def merge_rainfall(
    wood_file='motobu_wood_rainfall.csv',
    cband_file='motobu_cband.csv',
    output_file='./motobu_wood_20231204-20240502.csv'
):
    """木造雨量計データとCバンドレーダーデータを時刻で最近傍結合する"""
    name1 = ['time', 'max', 'most']
    name2 = ['time', 'p1', 'p2', 'p3']

    df1 = pd.read_csv(wood_file, header=None, names=name1)
    df1['time'] = df1['time'].apply(lambda x: os.path.basename(x))
    df1['time'] = df1['time'].apply(lambda x: x[17:36])

    df2 = pd.read_csv(cband_file, header=None, names=name2)

    df1 = df1.sort_values('time')
    df2 = df2.sort_values('time')

    df1['time'] = pd.to_datetime(df1['time'])
    df2['time'] = pd.to_datetime(df2['time'])

    merged_df = pd.merge_asof(
        df1, df2, on='time',
        direction='nearest',
        tolerance=pd.Timedelta(seconds=130)
    )

    merged_df.to_csv(output_file)
    print(f'Merged result saved to {output_file}')
    print(merged_df.head())


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == 'merge_csv':
            merge_csv()
        elif cmd == 'merge_rainfall':
            merge_rainfall()
        else:
            print(f'Unknown command: {cmd}')
            print('Usage: python merge_data.py [merge_csv|merge_rainfall]')
    else:
        print('Usage: python merge_data.py [merge_csv|merge_rainfall]')
        print('  merge_csv      - motobu/ 内のCSVを結合')
        print('  merge_rainfall - 雨量計とCバンドデータを結合')
