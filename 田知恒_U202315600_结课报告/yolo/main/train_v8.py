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
#     parser.add_argument('--cfg', type=str, default='ultralytics/cfg/models/v8/yolov8.yaml', help='initial weights path')
#     parser.add_argument('--weights', type=str, default='', help='')

#     opt = parser.parse_known_args()[0] if known else parser.parse_args()
#     return opt

# if __name__ == "__main__":
#     opt = parse_opt()
#     main(opt)
# 修改代码
import sys
import argparse
import os
from ultralytics import YOLO

def main(opt):
    model = YOLO('yolov8n.pt')  # 推荐先用 nano 模型跑通，想精度高就换 yolov8l.pt

    model.info()

    results = model.train(
        data='coco128.yaml',  
        epochs=100,    
        imgsz=640,
        workers=8,
        # 4090 显卡建议设置 32, 64 甚至 128
        batch=32,             
        device=0              # 确保指定使用 GPU
    )

def parse_opt(known=False):
    parser = argparse.ArgumentParser() 
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='initial weights path')
    
    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
