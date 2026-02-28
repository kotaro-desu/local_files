import cv2
import matplotlib.pyplot as plt

# 1. 画像の読み込み（パスを適宜変更してください）
image = cv2.imread('image/test1.png')
# OpenCV は BGR 形式なので、RGB に変換
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. サリエンシーマップの計算
saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
success, sal_map = saliency.computeSaliency(image)

# 3. 元画像の表示
plt.figure()
plt.imshow(image_rgb)
plt.title('Original Image')
plt.axis('off')

# 4. サリエンシーマップの表示
plt.figure()
plt.imshow(sal_map)
plt.title('Saliency Map')
plt.axis('off')

plt.show()
