

YOLO11 官方项目地址：https://github.com/ultralytics/ultralytics

### 第一步：打开控制台，命令行输入

```python
cd main
```

### 第二步：训练代码，命令行输入

```python
python train_11.py --cfg ultralytics/cfg/models/11/yolo11.yaml
```

如果想终止训练，可以使用 快捷键：Ctrl+C，终止

查看显存使用情况 输入：watch -n 1 nvidia-smi

加速访问的学术资源地址 输入: source /etc/network_turbo

runs目录输出的内容即为:训练完成的内容

### 第三步：推理代码，输入

```python
python predict.py
```

---

### 关于数据集

默认使用coco128数据集作为验证，有需要可以换成自己的数据集路径进行训练

可以根据自己使用的数据集进行修改 train_11.py 里面的参数 ： data='coco128.yaml', 修改为对应的自己数据集的yaml文件

其他数据集可以参考ultralytics/cfg/datasets/ 该目录下

### 训练代码参数
修改数据集路径和网络模型权重路径

--cfg 后面的参数接不同的网络配置文件

--weights 后面的参数接官方权重名称 如 yolo11n.pt
