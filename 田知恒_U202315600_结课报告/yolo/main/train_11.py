# import sys
# import argparse
# import os

# # sys.path.append('/root/ultralyticsPro/') # Path 以Autodl为例

# from ultralytics import YOLO

# def main(opt):
#     yaml = opt.cfg
#     model = YOLO(yaml) # 直接加载yaml文件训练
#     # model = YOLO(weights)  # 直接加载权重文件进行训练
#     # model = YOLO(yaml).load(weights) # 加载yaml配置文件的同时，加载权重进行训练

#     model.info()

#     results = model.train(data='coco128.yaml',  # 训练参数均可以重新设置
#                         epochs=300, 
#                         imgsz=640, 
#                         workers=8, 
#                         batch=4,
#                         )

# def parse_opt(known=False):
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--cfg', type=str, default='ultralytics/cfg/models/11/yolo11.yaml', help='initial weights path')
#     parser.add_argument('--weights', type=str, default='', help='')

#     opt = parser.parse_known_args()[0] if known else parser.parse_args()
#     return opt

# if __name__ == "__main__":
#     opt = parse_opt()
#     main(opt)

import sys
import argparse
import os
from ultralytics import YOLO

def main(opt):

    # 为了对比 v8 与 v11 在具身智能场景下的“少样本适应能力”，这里同样采用预训练权重进行微调，而非从零训练。
    # 加载 YOLOv11 Nano 预训练权重
    model = YOLO('yolo11n.pt')  

    # 打印模型信息 (重点观察 C3k2 和 C2PSA 模块)
    model.info()
    results = model.train(
        data='coco128.yaml',  
        epochs=100,        
        imgsz=640,
        workers=8,
        batch=32,             
        device=0,             # 指定 GPU
        
        project='runs/train', # 建议指定项目路径，方便管理
        name='yolo11n_finetune' # 实验名称
    )

def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='yolo11n.pt', help='initial weights path')

    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
