import torch
import torchvision
from torchvision.io import read_image
import matplotlib.pyplot as plt
import seaborn as sns
import time
import cv2
import numpy as np
import psutil
import os
import pandas as pd
from abc import ABC, abstractmethod
from ultralytics import YOLO
from math import pi


CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'iou_threshold': 0.5,
    'score_threshold': 0.5,
    'test_images': ['img1.jpg', 'img2.jpg', 'img3.jpg'], # 确保当前目录下有这些图片
    'test_video': 'test_video.mp4',
    'output_dir': './benchmark_results'
}

# 设置绘图风格
sns.set_theme(style="whitegrid")
plt.rcParams['axes.unicode_minus'] = False
# 如果中文乱码，尝试解开下面这行，或者使用英文字符
# plt.rcParams['font.sans-serif'] = ['SimHei'] 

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

if not os.path.exists(CONFIG['output_dir']):
    os.makedirs(CONFIG['output_dir'])

class SystemMonitor:
    def __init__(self):
        self.cpu_usage = []
        self.mem_usage = []

    def sample(self):
        self.cpu_usage.append(psutil.cpu_percent())
        self.mem_usage.append(psutil.virtual_memory().percent)

    def get_avg(self):
        return np.mean(self.cpu_usage) if self.cpu_usage else 0, \
               np.mean(self.mem_usage) if self.mem_usage else 0

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    return interArea / float(boxAArea + boxBArea - interArea)



class DetectorBase(ABC):
    def __init__(self, name):
        self.name = name
        self.device = torch.device(CONFIG['device'])
        self.load_model()

    @abstractmethod
    def load_model(self):
        pass

    @abstractmethod
    def detect(self, img_path):
        pass

class TraditionalWrapper(DetectorBase):
    """传统算法：HOG + SVM"""
    def load_model(self):
        print(f"[{self.name}] Loading HOG + SVM...")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, img_path):
        img = cv2.imread(img_path)
        if img is None: return []
        # 传统算法只用CPU，且速度较慢
        (rects, weights) = self.hog.detectMultiScale(img, winStride=(4, 4), padding=(8, 8), scale=1.05)
        detections = []
        for (x, y, w, h), score in zip(rects, weights):
            detections.append({'box': [x, y, x+w, y+h], 'label': 'person', 'score': float(score)})
        return detections

class YOLOv8Wrapper(DetectorBase):
    def load_model(self):
        print(f"[{self.name}] Loading YOLOv8n...")
        self.model = YOLO('yolov8n.pt')

    def detect(self, img_path):
        results = self.model(img_path, verbose=False)
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                b = box.xyxy[0].cpu().numpy()
                c = int(box.cls)
                s = float(box.conf)
                if s > CONFIG['score_threshold']:
                    detections.append({'box': b, 'label': self.model.names[c], 'score': s})
        return detections

class TorchVisionWrapper(DetectorBase):
    def __init__(self, name, model_type='frcnn'):
        self.model_type = model_type
        super().__init__(name)

    def load_model(self):
        print(f"[{self.name}] Loading Torchvision Model...")
        if self.model_type == 'frcnn':
            weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
            self.model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights)
            self.preprocess = weights.transforms()
        elif self.model_type == 'ssd':
            weights = torchvision.models.detection.SSD300_VGG16_Weights.DEFAULT
            self.model = torchvision.models.detection.ssd300_vgg16(weights=weights)
            self.preprocess = weights.transforms()
        self.model.to(self.device)
        self.model.eval()

    def detect(self, img_path):
        img_tensor = read_image(img_path)
        batch = [self.preprocess(img_tensor).to(self.device)]
        with torch.no_grad():
            prediction = self.model(batch)[0]
        detections = []
        boxes = prediction['boxes'].cpu().numpy()
        scores = prediction['scores'].cpu().numpy()
        labels = prediction['labels'].cpu().numpy()
        for i in range(len(scores)):
            if scores[i] > CONFIG['score_threshold']:
                lbl_id = labels[i]
                lbl_name = COCO_INSTANCE_CATEGORY_NAMES[lbl_id] if lbl_id < len(COCO_INSTANCE_CATEGORY_NAMES) else str(lbl_id)
                detections.append({'box': boxes[i], 'label': lbl_name, 'score': float(scores[i])})
        return detections


class BenchmarkEngine:
    def __init__(self):
        self.models = [
            TraditionalWrapper("Traditional_HOG"),
            TorchVisionWrapper("FasterRCNN", "frcnn"),
            TorchVisionWrapper("SSD300", "ssd"),
            YOLOv8Wrapper("YOLOv8n")
        ]
        self.results_log = []
        self.monitor = SystemMonitor()

    def draw_detections(self, img_path, detections, model_name):
        img = cv2.imread(img_path)
        if img is None: return
        for det in detections:
            x1, y1, x2, y2 = map(int, det['box'])
            label = f"{det['label']} {det['score']:.2f}"
            # 颜色区分
            if "YOLO" in model_name: color = (0, 255, 0)
            elif "Faster" in model_name: color = (255, 0, 0)
            elif "SSD" in model_name: color = (0, 165, 255)
            else: color = (0, 0, 255)
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        base_name = os.path.basename(img_path)
        cv2.imwrite(os.path.join(CONFIG['output_dir'], f"res_{base_name}_{model_name}.jpg"), img)

    def run_image_benchmark(self):
        print("\n>>> Starting Image Benchmark...")
        for img_path in CONFIG['test_images']:
            if not os.path.exists(img_path):
                print(f"Skipping {img_path} (Not Found)")
                continue
            print(f"Processing {img_path}...")
            for model in self.models:
                self.monitor.sample()
                t0 = time.time()
                dets = model.detect(img_path)
                t_infer = time.time() - t0
                self.monitor.sample()
                
                self.results_log.append({
                    'Image': img_path,
                    'Model': model.name,
                    'Time': t_infer,
                    'Objects_Count': len(dets),
                    'CPU_Load': self.monitor.get_avg()[0]
                })
                self.draw_detections(img_path, dets, model.name)

    def save_results(self):
        df = pd.DataFrame(self.results_log)
        csv_path = os.path.join(CONFIG['output_dir'], 'benchmark_data.csv')
        df.to_csv(csv_path, index=False)
        return df


class ResultVisualizer:
    # 负责读取数据并生成对比图表
    def __init__(self, df):
        self.df = df
        self.output_dir = CONFIG['output_dir']

    def plot_all(self):
        if self.df.empty:
            print("No data to plot.")
            return
        print("\n>>> Generating Charts...")
        self.plot_inference_time()
        self.plot_sensitivity()
        self.plot_radar()
        print(">>> Charts saved.")

    def plot_inference_time(self):
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Model', y='Time', data=self.df, palette='viridis', errorbar='sd')
        plt.title('Inference Time Comparison (Lower is Better)')
        plt.ylabel('Time (seconds)')
        plt.savefig(os.path.join(self.output_dir, 'chart_inference_time.png'), dpi=300)
        plt.close()

    def plot_sensitivity(self):
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='Model', y='Objects_Count', data=self.df, palette='Set2')
        plt.title('Detection Sensitivity (Object Count Distribution)')
        plt.ylabel('Count')
        plt.savefig(os.path.join(self.output_dir, 'chart_sensitivity.png'), dpi=300)
        plt.close()

    def plot_radar(self):
        # 聚合数据
        summary = self.df.groupby('Model').mean(numeric_only=True).reset_index()
        
        # 归一化数据 (0-1)
        t_min, t_max = summary['Time'].min(), summary['Time'].max()
        summary['Score_Speed'] = 1 - (summary['Time'] - t_min) / (t_max - t_min + 1e-6)
        
        c_min, c_max = summary['CPU_Load'].min(), summary['CPU_Load'].max()
        summary['Score_Efficiency'] = 1 - (summary['CPU_Load'] - c_min) / (c_max - c_min + 1e-6)
        
        o_min, o_max = summary['Objects_Count'].min(), summary['Objects_Count'].max()
        summary['Score_Sensitivity'] = (summary['Objects_Count'] - o_min) / (o_max - o_min + 1e-6)
        
        categories = ['Speed', 'Efficiency', 'Sensitivity']
        N = len(categories)
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]
        
        plt.figure(figsize=(8, 8))
        ax = plt.subplot(111, polar=True)
        ax.set_theta_offset(pi / 2)
        ax.set_theta_direction(-1)
        plt.xticks(angles[:-1], categories)
        
        for idx, row in summary.iterrows():
            values = [row['Score_Speed'], row['Score_Efficiency'], row['Score_Sensitivity']]
            values += values[:1]
            ax.plot(angles, values, linewidth=2, label=row['Model'])
            ax.fill(angles, values, alpha=0.1)
            
        plt.title('Model Capability Radar (Normalized)')
        plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
        plt.savefig(os.path.join(self.output_dir, 'chart_radar.png'), dpi=300)
        plt.close()



if __name__ == "__main__":
    print("=== Computer Vision Benchmark: Traditional vs Deep Learning ===")
    
    engine = BenchmarkEngine()
    engine.run_image_benchmark()
    
    df = engine.save_results()

    visualizer = ResultVisualizer(df)
    visualizer.plot_all()
    
    print(f"\nDone! Check results in {CONFIG['output_dir']}")
