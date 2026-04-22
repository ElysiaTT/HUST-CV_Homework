import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report
import random
import copy
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

set_seed(42)

# 创建保存目录
os.makedirs('results', exist_ok=True)

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 加载MNIST数据集
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)

# 选取10%的数据
train_size = int(0.1 * len(train_dataset))
test_size = int(0.1 * len(test_dataset))

train_indices = random.sample(range(len(train_dataset)), train_size)
test_indices = random.sample(range(len(test_dataset)), test_size)

train_subset = Subset(train_dataset, train_indices)
test_subset = Subset(test_dataset, test_indices)

train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_subset, batch_size=64, shuffle=False)

# 使用实验二中表现最好的模型（Deep CNN）
class DeepCNN(nn.Module):
    def __init__(self):
        super(DeepCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)  # 最后一层卷积层
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 10)
        
    def forward(self, x, return_features=False):
        x = nn.functional.relu(self.conv1(x))
        x = nn.functional.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout1(x)
        x = nn.functional.relu(self.conv3(x))
        x = nn.functional.relu(self.conv4(x))
        
        # 如果需要返回最后一层卷积的特征图
        if return_features:
            features = x.clone()
        
        x = self.pool(x)
        x = self.dropout1(x)
        x = x.view(-1, 64 * 7 * 7)
        x = nn.functional.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        
        if return_features:
            return x, features
        return x

def train_model(model, train_loader, criterion, optimizer, epochs=10):
    model.train()
    train_losses = []
    train_accuracies = []
    
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)
        
        print(f'Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
    
    return train_losses, train_accuracies

def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            _, predicted = torch.max(output, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy

def get_average_feature_maps(model, test_loader):
    """
    获取最后一层卷积层在整个测试数据集上的平均输出特征图
    """
    model.eval()
    all_features = []
    
    with torch.no_grad():
        for data, target in test_loader:
            _, features = model(data, return_features=True)
            # features shape: (batch_size, P, M, N)
            all_features.append(features.cpu().numpy())
    
    # 合并所有batch的特征图
    all_features = np.concatenate(all_features, axis=0)
    # 计算平均特征图: (P, M, N)
    avg_features = np.mean(all_features, axis=0)
    
    return avg_features

def calculate_neuron_importance(model, test_loader):
    """
    计算每个输出通道的神经元激活平均值，用于排序
    """
    avg_features = get_average_feature_maps(model, test_loader)
    # avg_features shape: (P, M, N)
    
    # 对每个通道的所有神经元激活求平均
    channel_importance = np.mean(avg_features, axis=(1, 2))  # shape: (P,)
    
    return channel_importance, avg_features

def visualize_feature_maps(avg_features, save_path='results/feature_maps.png'):
    """
    可视化平均特征图
    """
    P = avg_features.shape[0]  # 通道数
    
    # 计算网格大小
    cols = 10
    rows = (P + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 2*rows))
    fig.suptitle('平均输出特征图 (最后一层卷积层)', fontsize=16, y=0.995)
    
    for i in range(rows * cols):
        row = i // cols
        col = i % cols
        ax = axes[row, col] if rows > 1 else axes[col]
        
        if i < P:
            im = ax.imshow(avg_features[i], cmap='viridis')
            ax.set_title(f'Ch {i}', fontsize=8)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 特征图已保存到: {save_path}")
    plt.show()

def prune_model(model, prune_indices):
    """
    对模型进行剪枝，将指定通道的权重和偏置设为0
    """
    # 剪枝最后一层卷积层 conv4
    with torch.no_grad():
        # 将指定通道的权重设为0
        model.conv4.weight.data[prune_indices] = 0
        if model.conv4.bias is not None:
            model.conv4.bias.data[prune_indices] = 0
    
    return model

def pruning_experiment(model, test_loader, channel_importance):
    """
    进行剪枝实验，逐步剪枝并记录准确率
    """
    P = len(channel_importance)
    
    # 按激活水平排序，得到从低到高的索引
    sorted_indices = np.argsort(channel_importance)
    
    K_values = []
    accuracies = []
    
    print("\n开始剪枝实验...")
    print(f"总通道数: {P}")
    
    # 对每个K值进行剪枝测试
    for K in range(0, P):
        # 创建模型副本
        model_copy = copy.deepcopy(model)
        
        if K > 0:
            # 剪枝前K个激活最低的通道
            prune_indices = sorted_indices[:K]
            model_copy = prune_model(model_copy, prune_indices)
        
        # 评估剪枝后的准确率
        accuracy = evaluate_model(model_copy, test_loader)
        
        K_values.append(K)
        accuracies.append(accuracy)
        
        if K % 5 == 0 or K == P - 1:
            print(f"K={K}/{P-1}, 剪枝 {K} 个通道, 准确率: {accuracy:.2f}%")
    
    return K_values, accuracies

def plot_pruning_results(K_values, accuracies, original_accuracy, save_path='results/pruning_accuracy_curve.png'):
    """
    绘制剪枝结果图
    """
    plt.figure(figsize=(12, 6))
    plt.plot(K_values, accuracies, marker='o', linewidth=2, markersize=4)
    plt.axhline(y=original_accuracy, color='r', linestyle='--', label=f'原始准确率: {original_accuracy:.2f}%')
    plt.xlabel('剪枝的通道数 K', fontsize=12)
    plt.ylabel('分类准确率 (%)', fontsize=12)
    plt.title('剪枝对模型准确率的影响', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.xlim(0, max(K_values))
    plt.ylim(0, 100)
    
    # 标注关键点
    # 找到准确率下降到95%的点
    threshold_95 = original_accuracy * 0.95
    for i, (k, acc) in enumerate(zip(K_values, accuracies)):
        if acc < threshold_95:
            plt.axvline(x=k, color='orange', linestyle=':', alpha=0.5)
            plt.text(k, 50, f'K={k}\n{acc:.1f}%', ha='center', fontsize=9, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            break
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("✅ 剪枝结果图已保存到: results/pruning_accuracy_curve.png")
    plt.show()

# ==================== 主程序 ====================

print("=" * 60)
print("实验三：基于剪枝算法的深度神经网络压缩")
print("=" * 60)

# 1. 训练模型
print("\n步骤1: 训练Deep CNN模型...")
model = DeepCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_losses, train_accuracies = train_model(model, train_loader, criterion, optimizer, epochs=10)

# 评估原始模型
original_accuracy = evaluate_model(model, test_loader)
print(f"\n原始模型测试准确率: {original_accuracy:.2f}%")

# 2. 计算神经元重要性并可视化特征图
print("\n步骤2: 计算最后一层卷积层的神经元重要性...")
channel_importance, avg_features = calculate_neuron_importance(model, test_loader)

print(f"特征图形状: {avg_features.shape}")  # (P, M, N)
print(f"通道重要性: {channel_importance}")

# 可视化平均特征图
print("\n步骤3: 可视化平均特征图...")
visualize_feature_maps(avg_features)

# 3. 进行剪枝实验
print("\n步骤4: 进行剪枝实验...")
K_values, accuracies = pruning_experiment(model, test_loader, channel_importance)

# 4. 绘制剪枝结果
print("\n步骤5: 绘制剪枝结果...")
plot_pruning_results(K_values, accuracies, original_accuracy)

# 5. 分析结果
print("\n" + "=" * 60)
print("实验结果分析:")
print("=" * 60)
print(f"原始模型准确率: {original_accuracy:.2f}%")
print(f"最大准确率: {max(accuracies):.2f}% (K={K_values[accuracies.index(max(accuracies))]})")
print(f"最小准确率: {min(accuracies):.2f}% (K={K_values[accuracies.index(min(accuracies))]})")

# 找出准确率下降不超过5%时最多可以剪枝多少通道
threshold = original_accuracy * 0.95
valid_K = [k for k, acc in zip(K_values, accuracies) if acc >= threshold]
if valid_K:
    max_valid_K = max(valid_K)
    print(f"准确率下降不超过5%时，最多可剪枝 {max_valid_K} 个通道")
    print(f"压缩率: {max_valid_K}/{len(channel_importance)} = {100*max_valid_K/len(channel_importance):.2f}%")

print("\n实验完成！")
