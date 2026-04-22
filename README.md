# 计算机视觉课程实验

> 华中科技大学 - 田知恒 (U202315600)

本项目为计算机视觉课程的上机实验代码，涵盖神经网络基础、卷积神经网络、模型剪枝以及目标检测等内容。

## 项目结构

```
计算机视觉/
├── ex1/                          # 实验一：神经网络基础
│   └── 田知恒-U202315600-实验报告一/
│       ├── main.py               # 主程序
│       ├── dataset.csv           # 数据集
│       └── *.png                 # 实验结果图
│
├── ex2/                          # 实验二：MLP vs CNN
│   └── 田知恒-U202315600-实验报告二/
│       ├── main.py               # 主程序
│       ├── data/                 # MNIST数据集
│       └── *.png                 # 训练曲线与准确率对比图
│
├── ex3/                          # 实验三：CNN剪枝实验
│   ├── simplemlp/                # MLP剪枝
│   └── 田知恒-U202315600-实验报告三/
│       ├── simplecnn/            # SimpleCNN剪枝
│       └── deepcnn/              # DeepCNN剪枝
│
├── final/                        # 期末实验：YOLO目标检测
│   ├── main.py                   # YOLOv8/v10/World对比
│   ├── yolo_test/                # 多模型基准测试
│   └── *.pt                      # 模型权重
│
└── 田知恒_U202315600_结课报告/    # 结课报告
    ├── cv_comparison/            # 目标检测模型对比实验
    └── yolo/                     # YOLO训练实验
```

## 实验内容

### 实验一：神经网络基础

探究不同网络结构和激活函数对分类性能的影响。

- **网络结构**：单隐藏层网络、双隐藏层网络
- **激活函数**：ReLU、Sigmoid、Tanh
- **隐藏层神经元数**：64、128
- **任务**：四分类问题

| 模型配置 | 测试准确率 |
|---------|----------|
| 单隐藏层 (ReLU, 64神经元) | ~95% |
| 单隐藏层 (ReLU, 128神经元) | ~96% |
| 单隐藏层 (Sigmoid, 64神经元) | ~92% |
| 单隐藏层 (Tanh, 64神经元) | ~94% |
| 双隐藏层 (ReLU, 64+32神经元) | ~96% |

### 实验二：MLP vs CNN 对比

在MNIST数据集上对比多层感知机与卷积神经网络的性能。

- **SimpleMLP**：全连接网络 (784 → 128 → 64 → 10)
- **SimpleCNN**：2层卷积 + 全连接
- **DeepCNN**：4层卷积 + 全连接

| 模型 | 参数量 | 测试准确率 |
|-----|-------|----------|
| SimpleMLP | ~109K | ~96% |
| SimpleCNN | ~1.2M | ~98% |
| DeepCNN | ~2.6M | ~99% |

### 实验三：CNN 剪枝实验

探究网络剪枝对模型性能的影响。

- **剪枝方法**：基于L1范数的通道剪枝
- **剪枝比例**：10% ~ 90%
- **可视化**：特征图、神经元激活、剪枝准确率曲线

### 实验四：YOLO 目标检测

对比不同YOLO版本的目标检测性能。

- **YOLOv8** (2023 Baseline)
- **YOLOv10** (2024 End-to-End)
- **YOLO-World** (2024 Open-Vocabulary Detection)

### 结课报告：目标检测模型基准测试

全面对比主流目标检测模型的性能指标。

- **模型**：Faster R-CNN、SSD300、YOLOv8、YOLOv10、YOLO-World
- **指标**：推理时间、CPU/内存占用、检测精度、IoU敏感度

## 环境配置

### 依赖安装

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn ultralytics opencv-python pillow psutil seaborn
```

### 硬件要求

- CPU: 多核处理器
- GPU: NVIDIA GPU (可选，用于加速训练)
- 内存: 8GB+

## 快速开始

### 运行实验一

```bash
cd ex1/田知恒-U202315600-实验报告一
python main.py
```

### 运行实验二

```bash
cd ex2/田知恒-U202315600-实验报告二
python main.py
```

### 运行YOLO实验

```bash
cd final1
python main.py
```

## 技术栈

- **深度学习框架**: PyTorch
- **目标检测**: Ultralytics YOLO
- **数据处理**: NumPy, Pandas
- **可视化**: Matplotlib, Seaborn
- **计算机视觉**: OpenCV, Pillow

## 实验结果展示

### 神经网络决策边界

不同激活函数和隐藏层结构的决策边界可视化：

![单隐藏层网络](ex1/田知恒-U202315600-实验报告一/单隐藏层网络_(ReLU,_64神经元).png)

### 训练曲线对比

MLP与CNN的训练损失和准确率曲线：

![训练曲线](ex2/田知恒-U202315600-实验报告二/training_curves.png)

### 目标检测结果

YOLO系列模型的检测结果：

![YOLO检测](final1/result_yolov8.jpg)

## 参考文献

- [PyTorch Documentation](https://pytorch.org/docs/)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [YOLOv10: End-to-End Real-Time Object Detection](https://arxiv.org/abs/2405.14458)
- [YOLO-World: Real-Time Open-Vocabulary Object Detection](https://arxiv.org/abs/2401.17270)

## License

本项目仅供学习交流使用。
