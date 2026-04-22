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

# 设置随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

set_seed(42)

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

# 使用实验二中的DeepCNN模型（效果最好）
class DeepCNN(nn.Module):
    def __init__(self):
        super(DeepCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1) 
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) 
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1) 
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1) 
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 10)
        
        # 用于存储中间激活值
        self.last_conv_output = None
        
    def forward(self, x, save_activation=False):
        x = nn.functional.relu(self.conv1(x))
        x = nn.functional.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout1(x)
        x = nn.functional.relu(self.conv3(x))
        x = nn.functional.relu(self.conv4(x))
        
        # 保存最后一层卷积的输出
        if save_activation:
            self.last_conv_output = x.clone()
        
        x = self.pool(x)
        x = self.dropout1(x)
        x = x.view(-1, 64 * 7 * 7)
        x = nn.functional.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


def train_model(model, train_loader, criterion, optimizer, epochs=10):
    """训练模型"""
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


def get_last_conv_activations(model, test_loader):
    """获取最后一层卷积层在整个测试集上的平均激活值"""
    model.eval()
    all_activations = []
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data, save_activation=True)
            # 获取最后一层卷积的输出 (batch_size, P, M, N)
            activations = model.last_conv_output
            all_activations.append(activations.cpu().numpy())
    
    # 合并所有batch的激活值
    all_activations = np.concatenate(all_activations, axis=0)
    # 计算平均激活值 (P, M, N)
    mean_activations = np.mean(all_activations, axis=0)
    
    return mean_activations, all_activations


def calculate_channel_importance(activations):
    """计算每个通道的重要性（平均激活值）"""
    # activations shape: (test_size, P, M, N)
    # 对每个通道计算平均激活值
    channel_importance = np.mean(activations, axis=(0, 2, 3))
    return channel_importance


def prune_model(model, channels_to_prune):
    """
    剪枝模型：将指定通道的权重和偏置设为0
    channels_to_prune: 要剪枝的通道索引列表
    """
    # 剪枝conv4的输出通道
    with torch.no_grad():
        for channel_idx in channels_to_prune:
            model.conv4.weight[channel_idx, :, :, :] = 0
            if model.conv4.bias is not None:
                model.conv4.bias[channel_idx] = 0


def evaluate_model(model, test_loader):
    """评估模型准确率"""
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


def visualize_feature_maps(mean_activations, save_path='feature_maps.png'):
    """可视化平均特征图"""
    P = mean_activations.shape[0]  # 通道数
    M, N = mean_activations.shape[1], mean_activations.shape[2]
    
    # 计算子图布局
    cols = 10
    rows = (P + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, rows*2))
    fig.suptitle(f'Average Feature Maps of Last Conv Layer (P={P}, M={M}, N={N})', 
                 fontsize=16, y=0.995)
    
    for i in range(rows * cols):
        row = i // cols
        col = i % cols
        ax = axes[row, col] if rows > 1 else axes[col]
        
        if i < P:
            im = ax.imshow(mean_activations[i], cmap='viridis')
            ax.set_title(f'Ch {i}', fontsize=8)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"特征图已保存到: {save_path}")
    plt.show()


def plot_pruning_results(k_values, accuracies, save_path='pruning_accuracy.png'):
    """绘制剪枝结果：K vs Accuracy"""
    plt.figure(figsize=(12, 6))
    plt.plot(k_values, accuracies, marker='o', linewidth=2, markersize=4)
    plt.xlabel('Number of Pruned Channels (K)', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Model Accuracy vs Number of Pruned Channels', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"剪枝结果图已保存到: {save_path}")
    plt.show()


# ==================== 主程序 ====================

print("=" * 60)
print("实验三：基于剪枝算法的深度神经网络压缩")
print("=" * 60)

# 1. 训练原始模型
print("\\n步骤1: 训练原始DeepCNN模型...")
model = DeepCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_losses, train_accuracies = train_model(model, train_loader, criterion, optimizer, epochs=10)

# 2. 评估原始模型
original_accuracy = evaluate_model(model, test_loader)
print(f"\\n原始模型测试准确率: {original_accuracy:.2f}%")

# 3. 获取最后一层卷积的激活值
print("\\n步骤2: 计算最后一层卷积层的平均激活值...")
mean_activations, all_activations = get_last_conv_activations(model, test_loader)
P = mean_activations.shape[0]
M, N = mean_activations.shape[1], mean_activations.shape[2]
print(f"最后一层卷积输出特征图大小: P={P}, M={M}, N={N}")

# 4. 可视化平均特征图
print("\\n步骤3: 可视化平均特征图...")
visualize_feature_maps(mean_activations)

# 5. 计算通道重要性并排序
print("\\n步骤4: 计算通道重要性...")
channel_importance = calculate_channel_importance(all_activations)
sorted_channels = np.argsort(channel_importance)  # 从低到高排序
print(f"通道重要性（前10个最不重要的通道）: {sorted_channels[:10]}")
print(f"通道重要性值: {channel_importance[sorted_channels[:10]]}")

# 6. 逐步剪枝并测试
print("\\n步骤5: 逐步剪枝并测试准确率...")
k_values = []
accuracies = []

# K=0 (不剪枝)
k_values.append(0)
accuracies.append(original_accuracy)
print(f"K=0 (不剪枝), Accuracy: {original_accuracy:.2f}%")

# K=1 to P-1
for K in range(1, P):
    # 创建模型副本
    model_pruned = copy.deepcopy(model)
    
    # 剪枝前K个最不重要的通道
    channels_to_prune = sorted_channels[:K].tolist()
    prune_model(model_pruned, channels_to_prune)
    
    # 评估剪枝后的模型
    pruned_accuracy = evaluate_model(model_pruned, test_loader)
    
    k_values.append(K)
    accuracies.append(pruned_accuracy)
    
    if K % 5 == 0 or K < 5:
        print(f"K={K}, Accuracy: {pruned_accuracy:.2f}%")

print(f"\\n剪枝完成！共测试了 {len(k_values)} 个剪枝配置")

# 7. 绘制剪枝结果
print("\\n步骤6: 绘制剪枝结果...")
plot_pruning_results(k_values, accuracies)

# 8. 分析结果
print("\\n" + "=" * 60)
print("实验结果分析:")
print("=" * 60)
print(f"原始模型准确率: {original_accuracy:.2f}%")
print(f"最大剪枝数量: {P-1} 个通道")
print(f"剪枝后最低准确率: {min(accuracies):.2f}%")
print(f"准确率下降幅度: {original_accuracy - min(accuracies):.2f}%")

# 找到准确率下降不超过1%时的最大剪枝数
threshold = original_accuracy - 1.0
max_k_with_threshold = 0
for k, acc in zip(k_values, accuracies):
    if acc >= threshold:
        max_k_with_threshold = k

print(f"\\n在准确率下降不超过1%的情况下:")
print(f"  - 最多可剪枝 {max_k_with_threshold} 个通道")
print(f"  - 压缩率: {max_k_with_threshold/P*100:.2f}%")
print(f"  - 此时准确率: {accuracies[max_k_with_threshold]:.2f}%")

print("\\n实验完成！")


# 保存代码到文件
with open('/home/user/experiment3_pruning.py', 'w', encoding='utf-8') as f:
    f.write(code_content)

print("实验三代码已生成！")
print("\n代码文件: experiment3_pruning.py")
print("\n代码说明:")
print("=" * 60)
print("1. 使用实验二中效果最好的DeepCNN模型")
print("2. 对最后一层卷积层(conv4)进行剪枝")
print("3. 根据神经元激活值排序，从低到高逐步剪枝")
print("4. 生成两个关键图表:")
print("   - feature_maps.png: 剪枝前的平均特征图")
print("   - pruning_accuracy.png: K vs Accuracy折线图")
print("=" * 60)