import os
import requests
from ultralytics import YOLO
import cv2
import torch
from PIL import Image

# 检查是否有GPU，没有就用CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"正在使用设备: {device}")

# 准备一张测试图片
image_path = "test_img.jpg" 

# 修复后的图片下载逻辑：如果本地没有图片，就自动下载一张
if not os.path.exists(image_path):
    print("本地未找到图片，正在下载测试图...")
    url = "https://ultralytics.com/images/bus.jpg"
    try:
        response = requests.get(url)
        with open(image_path, 'wb') as f:
            f.write(response.content)
        print("下载完成！")
    except Exception as e:
        print(f"下载失败: {e}")
        print("请手动在代码目录下放一张名为 test_img.jpg 的图片")
        exit()

print(f"正在处理图片: {image_path} ...")

# ==========================================
# 1. YOLOv8 (2023 Baseline)
# ==========================================
print("\n--- 1. Running YOLOv8n (Baseline) ---")
model_v8 = YOLO('yolov8n.pt')  
results_v8 = model_v8(image_path, device=device)
results_v8[0].save(filename='result_yolov8.jpg')
print("YOLOv8 结果已保存为 result_yolov8.jpg")

# ==========================================
# 2. YOLOv10 (2024 New SOTA)
# ==========================================
print("\n--- 2. Running YOLOv10n (2024 End-to-End) ---")
try:
    # 只要 ultralytics 是最新版，会自动处理 v10 下载
    model_v10 = YOLO('yolov10n.pt') 
    results_v10 = model_v10(image_path, device=device)
    results_v10[0].save(filename='result_yolov10.jpg')
    print("YOLOv10 结果已保存为 result_yolov10.jpg")
except Exception as e:
    print(f"YOLOv10 运行出错 (可能是网络问题下载失败): {e}")

# ==========================================
# 3. YOLO-World (2024 Open-Vocabulary - 核心加分项)
# ==========================================
print("\n--- 3. Running YOLO-World (Open Vocabulary) ---")
try:
    model_world = YOLO('yolov8s-world.pt') 

    # --- 关键修改点：在这里定义你想找什么 ---
    # 如果用的是默认的 bus.jpg，我们可以找 "bus", "person", "window"
    # 如果你换了自己的图，记得改这里！
    custom_classes = ["bus", "person", "window", "wheel"]
    
    model_world.set_classes(custom_classes)

    results_world = model_world(image_path, device=device)
    results_world[0].save(filename='result_yolo_world.jpg')
    print(f"YOLO-World (自定义类别: {custom_classes}) 结果已保存为 result_yolo_world.jpg")

except Exception as e:
    print(f"YOLO-World 运行出错: {e}")

print("\n全部完成！请查看生成的 jpg 图片。")
