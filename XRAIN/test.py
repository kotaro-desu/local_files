import struct
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from datetime import datetime
# [修正] contextilyの代わりにcartopyを使用
import cartopy.crs as ccrs
import cartopy.feature as cfeature

class XRAINReader:
    """
    国土交通省 XRAIN のバイナリデータを読み込み、解析するためのクラス。
    データフォーマットは「国土交通省 MP レーダデータフォーマット仕様(案) Ver. 1.4」に基づく。
    """

    def __init__(self, file_path):
        """
        コンストラクタ。ファイルを読み込み、ヘッダとデータを解析する。
        
        Args:
            file_path (str): XRAINデータファイルへのパス。
        """
        self.file_path = file_path
        self.header = {}
        self.rainfall_data = []
        self.grid = None
        self.lat_min, self.lat_max = None, None
        self.lon_min, self.lon_max = None, None

        try:
            with open(self.file_path, 'rb') as f:
                self.raw_data = f.read()
            print(f"Successfully read {len(self.raw_data)} bytes from {self.file_path}")
            self._parse()
        except FileNotFoundError:
            print(f"エラー: ファイルが見つかりません: {self.file_path}")
            raise
        except Exception as e:
            print(f"ファイルの読み込みまたは解析中にエラーが発生しました: {e}")
            raise

    def _parse(self):
        """
        バイナリデータを解析し、ヘッダ情報と雨量データを抽出する。
        """
        self._parse_header()
        self._parse_data_blocks()
        self._create_grid()

    def _parse_header(self):
        """
        64バイトのレーダデータヘッダ部を解析する。
        """
        header_format = '< B B B B 2s B B 16s 8s 8x B B H I 2s 2s 10x 2s'
        header_size = struct.calcsize(header_format)
        
        if len(self.raw_data) < header_size:
            raise ValueError("データがヘッダサイズより小さいです。")

        header_tuple = struct.unpack(header_format, self.raw_data[:header_size])
        
        self.header = {
            'start_id': header_tuple[0],
            'region_code': header_tuple[1],
            'data_type1': header_tuple[2],
            'data_type2': header_tuple[3],
            'data_type3': header_tuple[4],
            'header_type': header_tuple[5],
            'observation_type': header_tuple[6],
            'observation_time_str': header_tuple[7].decode('ascii').strip('\x00'),
            'system_status': header_tuple[8],
            'device_no': header_tuple[9],
            'response_status': header_tuple[10],
            'block_count': header_tuple[11],
            'data_size': header_tuple[12],
            'sw_mesh_code': header_tuple[13],
            'ne_mesh_code': header_tuple[14],
            'data_status': header_tuple[15],
        }

        try:
            self.header['observation_time'] = datetime.strptime(
                self.header['observation_time_str'], '%Y.%m.%d.%H.%M'
            )
        except (ValueError, IndexError):
            self.header['observation_time'] = None
        
        print("--- Header Information ---")
        for key, value in self.header.items():
            print(f"{key}: {value}")
        print("--------------------------")

    def _parse_data_blocks(self):
        """
        データ部を解析し、ブロックヘッダと雨量データを抽出する。
        """
        offset = 64
        file_size = len(self.raw_data)
        
        if not (self.header['data_type1'] == 128 and self.header['data_type2'] == 1):
            print("警告: このファイルは「1/4倍3次合成レーダ雨量データ」ではない可能性があります。")

        if self.header['observation_type'] != 5:
            raise NotImplementedError(f"このパーサーは観測値識別#05のみに対応しています。(実際の値: {self.header['observation_type']})")

        while offset < file_size:
            block_header_format = '<BBBB'
            block_header_size = struct.calcsize(block_header_format)
            
            if offset + block_header_size > file_size:
                break

            lat_raw, lon_raw, mesh_code, cell_count = struct.unpack(
                block_header_format, self.raw_data[offset:offset + block_header_size]
            )
            offset += block_header_size

            base_lat = lat_raw / 1.5
            base_lon = lon_raw + 100.0
            mesh_lat_offset = (mesh_code >> 4) * (5/60)
            mesh_lon_offset = (mesh_code & 0x0F) * (7.5/60)
            
            sw_lat = base_lat + mesh_lat_offset
            
            for i in range(cell_count):
                sw_lon = base_lon + mesh_lon_offset + i * (7.5/60)
                cell_data_size = 40 * 40 * 2
                
                if offset + cell_data_size > file_size:
                    return

                cell_data_raw = self.raw_data[offset : offset + cell_data_size]
                offset += cell_data_size

                rainfall_values = struct.unpack('<' + 'H' * 1600, cell_data_raw)
                rainfall_grid = np.array(rainfall_values).reshape(40, 40)

                self.rainfall_data.append({'sw_lat': sw_lat, 'sw_lon': sw_lon, 'grid': rainfall_grid})

    def _decode_rainfall(self, value):
        if value == 0xFFB: return np.nan
        if value == 0xFFC: return np.nan
        rainfall_raw = value & 0x0FFF
        return 409.0 if rainfall_raw >= 4090 else rainfall_raw * 0.1

    def _create_grid(self):
        if not self.rainfall_data:
            print("雨量データがありません。グリッドを生成できません。")
            return

        lat_step = (5/60) / 40
        lon_step = (7.5/60) / 40

        all_lats = [d['sw_lat'] for d in self.rainfall_data]
        all_lons = [d['sw_lon'] for d in self.rainfall_data]
        
        self.lat_min = min(all_lats)
        self.lon_min = min(all_lons)
        self.lat_max = max(lat + 40 * lat_step for lat in all_lats)
        self.lon_max = max(lon + 40 * lon_step for lon in all_lons)

        grid_height = int(round((self.lat_max - self.lat_min) / lat_step))
        grid_width = int(round((self.lon_max - self.lon_min) / lon_step))
        
        print(f"Creating grid with size: ({grid_height}, {grid_width})")
        self.grid = np.full((grid_height, grid_width), np.nan, dtype=float)

        decode_func_vec = np.vectorize(self._decode_rainfall)

        for data_block in self.rainfall_data:
            decoded_grid = decode_func_vec(data_block['grid'])
            y_start = int(round((data_block['sw_lat'] - self.lat_min) / lat_step))
            x_start = int(round((data_block['sw_lon'] - self.lon_min) / lon_step))
            block_grid_flipped = np.flipud(decoded_grid)
            y_end, x_end = y_start + 40, x_start + 40
            
            if y_end <= grid_height and x_end <= grid_width:
                 self.grid[y_start:y_end, x_start:x_end] = block_grid_flipped

    def plot(self, output_path='radar_image.png'):
        if self.grid is None or self.grid.size == 0:
            print("グリッドデータが生成されていないか、空です。プロットできません。")
            return

        # [修正] Cartopyを使って地図を作成
        fig = plt.figure(figsize=(10, 10 * (self.lat_max - self.lat_min) / (self.lon_max - self.lon_min)))
        # PlateCarreeは緯度経度をそのまま扱う最も基本的な投影法
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        
        # 表示範囲をデータに合わせる
        ax.set_extent([self.lon_min, self.lon_max, self.lat_min, self.lat_max], crs=ccrs.PlateCarree())

        # [修正] 地図の要素を追加
        ax.add_feature(cfeature.LAND)
        ax.add_feature(cfeature.OCEAN)
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, linestyle=':')
        ax.add_feature(cfeature.LAKES, alpha=0.5)
        ax.add_feature(cfeature.RIVERS)

        # 緯度経度のグリッド線を追加
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                          linewidth=1, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False

        levels = [0.1, 1, 5, 10, 20, 30, 50, 80]
        colors = ['#f2f2ff', '#a0d2ff', '#218cff', '#0041ff', '#faf500', '#ff9900', '#ff2b00', '#b40068']
        cmap = mcolors.ListedColormap(colors)
        norm = mcolors.BoundaryNorm(levels, cmap.N)
        cmap.set_bad(color='lightgray', alpha=0.0)
        
        # [修正] 雨量データを地図上にプロット
        im = ax.imshow(self.grid, cmap=cmap, norm=norm, origin='lower', 
                       extent=[self.lon_min, self.lon_max, self.lat_min, self.lat_max],
                       alpha=0.6, transform=ccrs.PlateCarree())

        cbar = fig.colorbar(im, ax=ax, orientation='vertical', ticks=levels, spacing='proportional', shrink=0.8)
        cbar.set_label('Rainfall Intensity (mm/h)')

        obs_time_str = self.header.get('observation_time', datetime.now()).strftime('%Y-%m-%d %H:%M:%S')
        ax.set_title(f'XRAIN Radar Rainfall\n{obs_time_str}')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        print(f"画像を保存しました: {output_path}")
        plt.show()

# --- ここから実行 ---
if __name__ == '__main__':
    file_to_process = '/home/user/yano/workspace/XRAIN/OKINAWA001-20250701-1600-G000-EL000000'

    try:
        reader = XRAINReader(file_to_process)
        output_filename = f"{file_to_process}.png"
        reader.plot(output_path=output_filename)

    except FileNotFoundError:
        print(f"\n指定されたファイル '{file_to_process}' が見つかりませんでした。")
    except Exception as e:
        print(f"\n処理中に予期せぬエラーが発生しました: {e}")

