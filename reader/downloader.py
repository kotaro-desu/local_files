"""
downloader.py — 気象庁1kmメッシュレーダーデータ ダウンローダー

京都大学 RISHアーカイブから GRIB2 バイナリデータをダウンロード。

モード:
  - direct: binファイルを直接ダウンロード（Ggis1km_Prr05lv）
  - tar:    tarアーカイブからGgis1km binを展開（Ggis1km_Prr10lv）
"""

import os
import datetime
import subprocess
import re
import configparser
import sys


class Downloader:
    def __init__(self, tar_path, bin_path):
        self.tar_path = tar_path
        self.bin_path = bin_path
        subprocess.run(['mkdir', '-p', self.tar_path])
        subprocess.run(['mkdir', '-p', self.bin_path])

    def set_date(self, dt, mode='direct'):
        """URLとパスを設定する"""
        directory = 'http://database.rish.kyoto-u.ac.jp/arch/jmadata/data/jma-radar/synthetic/original'
        date = dt.strftime('%Y/%m/%d')
        self.timestamp = dt.strftime('%Y%m%d%H%M%S')
        self.mode = mode

        if mode == 'direct':
            filename = f'Z__C_RJTD_{self.timestamp}_RDR_JMAGPV_Ggis1km_Prr05lv_ANAL_grib2.bin'
            self.URL = f'{directory}/{date}/{filename}'
        else:  # tar mode
            filename = f'Z__C_RJTD_{self.timestamp}_RDR_JMAGPV__grib2.tar'
            self.URL = f'{directory}/{date}/{filename}'

        self.tar_file_path = f'{self.tar_path}/{filename}'
        self.bin_path_year = f'{self.bin_path}/{dt.strftime("%Y")}'
        subprocess.run(['mkdir', '-p', self.bin_path_year])

    def get_bin_file(self):
        """binファイルをダウンロードする"""
        if self.mode == 'direct':
            bin_file_path = f'{self.bin_path_year}/Z__C_RJTD_{self.timestamp}_RDR_JMAGPV_Ggis1km_Prr05lv_ANAL_grib2.bin'
            if os.path.exists(bin_file_path):
                print(f'already exist: {bin_file_path}')
                return
            wget_result = subprocess.getstatusoutput(
                f'wget -nc -P {self.bin_path_year} {self.URL}'
            )
            if wget_result[0] != 0:
                error_detail = re.findall(r'エラー.*', wget_result[1])
                self.out_error_URL('download', error_detail[0] if error_detail else 'unknown')
        else:  # tar mode
            bin_file_path = f'{self.bin_path_year}/Z__C_RJTD_{self.timestamp}_RDR_JMAGPV_Ggis1km_Prr10lv_ANAL_grib2.bin'
            if os.path.exists(bin_file_path):
                print(f'already exist: {bin_file_path}')
                return
            wget_result = subprocess.getstatusoutput(
                f'wget -nc -P {self.tar_path} {self.URL}'
            )
            if wget_result[0] != 0:
                error_detail = re.findall(r'エラー.*', wget_result[1])
                self.out_error_URL('download', error_detail[0] if error_detail else 'unknown')
            else:
                # tarファイルから1kmメッシュデータのみを取り出す
                filelist = subprocess.getstatusoutput(f'tar -tf {self.tar_file_path}')[1].split('\n')
                ggis_name = [s for s in filelist if 'Ggis1km' in s]
                if ggis_name:
                    ggis_name = ggis_name[0]
                    subprocess.run(['tar', '-C', self.bin_path_year, '-xvf', self.tar_file_path, ggis_name])
                    subprocess.run(['rm', self.tar_file_path])
                    self.out_available(1)
                else:
                    self.out_error_URL('tarfile', 'no file')

    def out_error_URL(self, error_type, error_detail):
        print(f'{error_type}: {self.URL}')
        with open(f'{self.bin_path}/error_URL_{self.timestamp[:4]}.csv', 'a', encoding='utf_8_sig') as f:
            f.write(f'{error_type},{error_detail},{self.URL}\n')
        self.out_available(0)

    def out_available(self, n):
        """1なら存在する、0なら存在しない"""
        with open(f'{self.bin_path}/available_{self.timestamp[:4]}.csv', 'a', encoding='utf_8_sig') as f:
            f.write(f'{self.timestamp},{n}\n')


if __name__ == '__main__':
    inifile = configparser.ConfigParser()
    inifile.read('./config.ini', 'UTF-8')

    start = inifile.get('period', 'start')
    end = inifile.get('period', 'end')
    num = inifile.get('interval', 'num')
    timescale = inifile.get('interval', 'timescale')
    tar_path = inifile.get('download_path', 'tar_path')
    bin_path = inifile.get('download_path', 'bin_path')

    # モード選択: direct（bin直接DL）or tar（tar展開）
    mode = sys.argv[1] if len(sys.argv) > 1 else 'direct'
    print(f'Download mode: {mode}')

    dt = datetime.datetime.strptime(start, '%Y/%m/%d %H:%M:%S')
    dt_limit = datetime.datetime.strptime(end, '%Y/%m/%d %H:%M:%S')

    downloader = Downloader(tar_path, bin_path)
    while dt < dt_limit:
        downloader.set_date(dt, mode=mode)
        downloader.get_bin_file()
        dt = dt + eval('datetime.timedelta(' + timescale + '=' + num + ')')
