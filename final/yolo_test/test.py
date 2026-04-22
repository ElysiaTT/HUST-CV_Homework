import torch
import torchvision
from torchvision.utils import draw_bounding_boxes
from torchvision.io import read_image
import matplotlib.pyplot as plt
import time
from ultralytics import YOLO
import cv2
import numpy as np

# 设置设备
device = torch.device('cpu')
print(f"Running on: {device}")

# 定义测试图片列表
test_images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
models_stats = {'YOLOv8n': [], 'FasterRCNN': [], 'SSD300': []}

# COCO 数据集的类别名称（为了让画出来的框显示名字而不是数字）
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# 辅助函数：处理 torchvision 模型的输出并保存图片
def save_torch_result(img_tensor, prediction, img_name, model_name, threshold=0.5):
    # 获取预测结果
    boxes = prediction[0]['boxes']
    scores = prediction[0]['scores']
    labels = prediction[0]['labels']

    # 筛选置信度 > 0.5 的框
    keep = scores > threshold
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    
    # 将数字标签转换为文字标签
    pred_labels = [f"{COCO_INSTANCE_CATEGORY_NAMES[i]}: {s:.2f}" for i, s in zip(labels, scores)]

    if len(boxes) > 0:
        # 画框 (draw_bounding_boxes 需要 uint8 类型)
        res_img = draw_bounding_boxes(img_tensor, boxes, labels=pred_labels, width=3, colors='red')
        
        # 转换格式保存: Tensor(C,H,W) -> Numpy(H,W,C) -> BGR(for OpenCV)
        res_img_np = res_img.permute(1, 2, 0).numpy()
        res_img_cv2 = cv2.cvtColor(res_img_np, cv2.COLOR_RGB2BGR)
        
        save_name = f'res_{img_name}_{model_name}.jpg'
        cv2.imwrite(save_name, res_img_cv2)
        print(f"  -> Saved {save_name}")
    else:
        print(f"  -> {model_name} detected nothing in {img_name}")

# ==================== 模型加载区 ====================
print("Loading Models...")
# 1. YOLO
yolo_model = YOLO('yolov8n.pt')

# 2. Faster R-CNN
weights_frcnn = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
frcnn_model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights_frcnn).to(device)
frcnn_model.eval()
preprocess_frcnn = weights_frcnn.transforms()

# 3. SSD
weights_ssd = torchvision.models.detection.SSD300_VGG16_Weights.DEFAULT
ssd_model = torchvision.models.detection.ssd300_vgg16(weights=weights_ssd).to(device)
ssd_model.eval()
preprocess_ssd = weights_ssd.transforms()

# ==================== 实验循环区 ====================
for img_name in test_images:
    print(f"\nProcessing {img_name}...")
    # 读取图片 (Tensor格式用于torchvision, CV2格式用于YOLO保存)
    img_tensor = read_image(img_name)
    
    # --- Task 1: YOLO ---
    t0 = time.time()
    res_yolo = yolo_model(img_name, verbose=False)
    t_yolo = time.time() - t0
    models_stats['YOLOv8n'].append(t_yolo)
    res_yolo[0].save(filename=f'res_{img_name}_yolo.jpg') # YOLO自带保存
    print(f"  -> Saved res_{img_name}_yolo.jpg")

    # --- Task 2: Faster R-CNN ---
    batch = [preprocess_frcnn(img_tensor).to(device)]
    t0 = time.time()
    with torch.no_grad():
        pred = frcnn_model(batch)
    t_frcnn = time.time() - t0
    models_stats['FasterRCNN'].append(t_frcnn)
    # 调用函数保存结果
    save_torch_result(img_tensor, pred, img_name, "FasterRCNN")

    # --- Task 3: SSD ---
    batch_ssd = [preprocess_ssd(img_tensor).to(device)]
    t0 = time.time()
    with torch.no_grad():
        pred = ssd_model(batch_ssd)
    t_ssd = time.time() - t0
    models_stats['SSD300'].append(t_ssd)
    # 调用函数保存结果
    save_torch_result(img_tensor, pred, img_name, "SSD300")

# ==================== 数据分析与绘图区 ====================
print("\nGenerating Analysis Charts...")
avg_times = {k: np.mean(v) for k, v in models_stats.items()}

plt.figure(figsize=(10, 6))
bars = plt.bar(avg_times.keys(), avg_times.values(), color=['#FF9999', '#66B2FF', '#99FF99'])
plt.ylabel('Inference Time (seconds)')
plt.title('CPU Inference Speed Comparison (Lower is Better)')
plt.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.4f}s', ha='center', va='bottom')

plt.savefig('experiment_benchmark.png')
print("All Done! Check your folder.")
