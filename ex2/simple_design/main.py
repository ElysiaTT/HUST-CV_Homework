import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import numpy as np
import random
import time

# --- 0. 全局设置 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 10
BATCH_SIZE = 64
LR = 0.001

# --- 1. 数据集准备 ---

def get_mnist_subsets(train_percent=0.1, test_percent=0.1):
    """加载 MNIST 原始数据并进行 10% 采样"""
    
    # 1. 加载原始数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_dataset_full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset_full = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    # 2. 采样 10%
    train_size = int(len(train_dataset_full) * train_percent)
    test_size = int(len(test_dataset_full) * test_percent)
    
    # 使用固定的 generator 来保证可复现性
    train_subset, _ = torch.utils.data.random_split(
        train_dataset_full, 
        [train_size, len(train_dataset_full) - train_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    test_subset, _ = torch.utils.data.random_split(
        test_dataset_full, 
        [test_size, len(test_dataset_full) - test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"从 MNIST 训练集采样: {len(train_subset)} 张图片")
    print(f"从 MNIST 测试集采样: {len(test_subset)} 张图片")
    
    return train_subset, test_subset

def create_pairs(dataset_subset, num_pairs):
    """
    基于采样后的数据集(subset)生成指定数量的(img1, img2, label)数据对。
    """
    
    # 1. 按数字索引图片
    digit_indices = {i: [] for i in range(10)}
    # 注意：dataset_subset 是一个 Subset 对象，需要通过 .dataset 和 .indices 访问
    original_targets = dataset_subset.dataset.targets[dataset_subset.indices]
    original_data = dataset_subset.dataset.data[dataset_subset.indices]
    
    for i in range(len(original_targets)):
        digit_indices[original_targets[i].item()].append(i)
        
    pairs = []
    labels = []
    
    for _ in range(num_pairs):
        if random.random() < 0.5:
            # 2. 创建正样本 (label=1)
            digit = random.randint(0, 9)
            # 确保该数字至少有两张图片
            while len(digit_indices[digit]) < 2:
                digit = random.randint(0, 9)
                
            idx1, idx2 = random.sample(digit_indices[digit], 2)
            
            pairs.append((original_data[idx1], original_data[idx2]))
            labels.append(1)
            
        else:
            # 3. 创建负样本 (label=0)
            d1, d2 = random.sample(range(10), 2)
            
            idx1 = random.choice(digit_indices[d1])
            idx2 = random.choice(digit_indices[d2])
            
            pairs.append((original_data[idx1], original_data[idx2]))
            labels.append(0)
            
    return pairs, np.array(labels, dtype=np.float32)


class SiameseMNISTDataset(Dataset):
    """
    自定义数据集类，用于加载图片对
    """
    def __init__(self, image_pairs, labels, transform=None):
        self.image_pairs = image_pairs
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img1, img2 = self.image_pairs[idx]
        label = self.labels[idx]
        
        # MNIST 数据集中的 data 是 PIL Image 格式 (或者是 HxW Tensors)
        # 我们需要确保它们是 PIL Image 以便应用 transform
        if not isinstance(img1, transforms.ToPILImage):
            img1 = transforms.ToPILImage()(img1)
            img2 = transforms.ToPILImage()(img2)

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            
        # BCEWithLogitsLoss 不需要 float()，但 BCELoss 需要
        return img1, img2, torch.tensor(label, dtype=torch.float32)


# --- 2. 神经网络架构 ---

class BaseNetwork(nn.Module):
    """
    基础特征提取网络 (CNN塔)
    """
    def __init__(self):
        super(BaseNetwork, self).__init__()
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5), # 1x28x28 -> 32x24x24
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 32x12x12
            nn.Conv2d(32, 64, kernel_size=5), # 64x8x8
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # 64x4x4
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 4 * 4, 256), # 1024 -> 256
            nn.ReLU(),
            nn.Linear(256, 128) # 256 -> 128 (特征向量)
        )

    def forward(self, x):
        x = self.cnn_layers(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.fc_layers(x)
        return x


class SiameseNetwork(nn.Module):
    """
    孪生网络主体
    """
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.base_network = BaseNetwork()
        self.classifier = nn.Sequential(
            nn.Linear(128, 1), # L1 距离向量 128 -> 1
            nn.Sigmoid()
        )

    def forward(self, input1, input2):
        # 两个输入通过共享权重的 BaseNetwork
        out1 = self.base_network(input1)
        out2 = self.base_network(input2)
        
        # 计算 L1 距离
        distance = torch.abs(out1 - out2)
        
        # 分类器
        output = self.classifier(distance)
        
        return output.squeeze()


# --- 3. 训练和评估函数 ---

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    start_time = time.time()
    
    for i, (img1, img2, labels) in enumerate(dataloader):
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(img1, img2)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # 计算准确率 (阈值为 0.5)
        preds = (outputs > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        # 打印 mini-batch 损失 (根据用户要求，但一般不推荐)
        # if (i + 1) % 100 == 0:
        #    print(f'  Batch {i+1}/{len(dataloader)}, Batch Loss: {loss.item():.4f}')

    end_time = time.time()
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100.0 * correct / total
    epoch_time = end_time - start_time
    
    return epoch_loss, epoch_acc, epoch_time


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for img1, img2, labels in dataloader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            outputs = model(img1, img2)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc

# --- 4. 主执行流程 ---
def main():
    print(f"使用设备: {DEVICE}")
    
    # 1. 准备数据
    print("\n--- 1. 准备数据 ---")
    train_subset, test_subset = get_mnist_subsets(train_percent=0.1, test_percent=0.1)
    
    # 定义用于图片对的转换 (ToTensor 已经包含在原始加载中，但我们这里是 PIL -> Tensor)
    pair_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("生成训练数据对...")
    train_pairs, train_labels = create_pairs(train_subset, num_pairs=20000)
    train_dataset = SiameseMNISTDataset(train_pairs, train_labels, transform=pair_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print("生成测试数据对...")
    test_pairs, test_labels = create_pairs(test_subset, num_pairs=4000)
    test_dataset = SiameseMNISTDataset(test_pairs, test_labels, transform=pair_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"\n最终训练集大小: {len(train_dataset)} 对")
    print(f"最终测试集大小: {len(test_dataset)} 对")

    # 2. 初始化模型
    print("\n--- 2. 初始化模型 ---")
    model = SiameseNetwork().to(DEVICE)
    print(model)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 3. 训练循环
    print("\n--- 3. 开始训练 ---")
    print("-" * 60)
    print(f"| {'Epoch':^5} | {'Train Loss':^10} | {'Train Acc (%)':^15} | {'Test Loss':^10} | {'Test Acc (%)':^14} |")
    print("-" * 60)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, epoch_time = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
        
        print(f"| {epoch:^5} | {train_loss:<10.4f} | {train_acc:<15.2f} | {test_loss:<10.4f} | {test_acc:<14.2f} |")

    print("-" * 60)
    print("训练完成.")
    
    # 4. 最终结果
    print("\n--- 4. 最终结果 ---")
    final_train_loss, final_train_acc = evaluate(model, train_loader, criterion, DEVICE)
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, DEVICE)
    
    print(f"最终训练集准确率: {final_train_acc:.2f}%")
    print(f"最终测试集准确率: {final_test_acc:.2f}%")

if __name__ == "__main__":
    main()