import matplotlib.pyplot as plt
import numpy as np

# --- 設定項目 ---
# カメラのパラメータ
camera_position = (50, 10)  # カメラの (x, y) 座標
horizontal_angle_deg = 102  # 水平画角（度）
viewing_distance = 15       # 撮影距離（メートル）
# カメラの向き（北向き = 90度）
camera_direction_deg = 90

# --- 計算 ---
# 角度をラジアンに変換
half_angle_rad = np.deg2rad(horizontal_angle_deg / 2)
direction_rad = np.deg2rad(camera_direction_deg)

# 視野の左右の線の角度を計算
left_angle_rad = direction_rad + half_angle_rad
right_angle_rad = direction_rad - half_angle_rad

# 視野の端点の座標を計算
cam_x, cam_y = camera_position
left_point = (
    cam_x + viewing_distance * np.cos(left_angle_rad),
    cam_y + viewing_distance * np.sin(left_angle_rad)
)
right_point = (
    cam_x + viewing_distance * np.cos(right_angle_rad),
    cam_y + viewing_distance * np.sin(right_angle_rad)
)

# --- 描画 ---
fig, ax = plt.subplots(figsize=(10, 10))

# カメラの位置をプロット
ax.plot(cam_x, cam_y, 'ro', markersize=10, label='Camera Position')

# 撮影範囲の三角形の頂点を定義
triangle_points = np.array([camera_position, left_point, right_point])

# 撮影範囲を線で描画
ax.plot([cam_x, left_point[0]], [cam_y, left_point[1]], 'b-')
ax.plot([cam_x, right_point[0]], [cam_y, right_point[1]], 'b-')

# 撮影範囲を塗りつぶし
ax.fill(triangle_points[:, 0], triangle_points[:, 1], 'blue', alpha=0.2, label=f'Field of View ({horizontal_angle_deg}°)')

# グラフの設定
ax.set_title('Camera Field of View on Grid (Facing North)')
ax.set_xlabel('X-coordinate (meters)')
ax.set_ylabel('Y-coordinate (meters)')
ax.set_aspect('equal', adjustable='box') # 角度が正しく表示されるようにアスペクト比を1:1に
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend()

# 表示範囲を調整
ax.set_xlim(0, 100)
ax.set_ylim(0, 50)

# グラフを表示
plt.show()