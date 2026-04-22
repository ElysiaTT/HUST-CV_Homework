import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import random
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

# 定义SimpleMLP模型（用于剪枝实验）
class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)  # 最后一个隐藏层，待剪枝
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x, return_features=False):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        features = self.relu(self.fc2(x))  # 保存fc2的输出特征（激活值）
        x = self.dropout(features)
        x = self.fc3(x)
        
        if return_features:
            return x, features
        return x

# 训练函数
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

# 评估函数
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

# 提取最后一个隐藏层的平均激活值
def extract_feature_activations(model, test_loader):
    model.eval()
    all_features = []
    
    with torch.no_grad():
        for data, target in test_loader:
            _, features = model(data, return_features=True)
            # features shape: [batch_size, 64]
            all_features.append(features.cpu().numpy())
    
    # 合并所有batch
    all_features = np.concatenate(all_features, axis=0)
    # all_features shape: [test_dataset_size, 64]
    
    # 计算每个神经元的平均激活值
    mean_activation = np.mean(all_features, axis=0)  # shape: [64]
    
    return mean_activation, all_features

# 可视化神经元激活值分布
def visualize_neuron_activations(mean_activation, save_path='results/neuron_activations.png'):
    N = len(mean_activation)
    
    # 按激活值排序
    sorted_indices = np.argsort(mean_activation)
    sorted_activation = mean_activation[sorted_indices]
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(N), sorted_activation, color='skyblue')
    plt.xlabel('神经元索引（按激活值排序）', fontsize=12)
    plt.ylabel('平均激活值', fontsize=12)
    plt.title('平均神经元激活值分布 (最后一个隐藏层)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 神经元激活值分布图已保存到: {save_path}")
    plt.show()

# 剪枝函数
def prune_neurons(model, indices_to_prune):
    """
    将指定的神经元权重和偏置设为0
    """
    with torch.no_grad():
        # 剪枝fc2的权重（输出侧）
        for idx in indices_to_prune:
            model.fc2.weight[idx, :] = 0  # 剪枝fc2的输出神经元
            if model.fc2.bias is not None:
                model.fc2.bias[idx] = 0
        
        # 剪枝fc3的权重（输入侧，对应fc2的输出）
        for idx in indices_to_prune:
            model.fc3.weight[:, idx] = 0

# 主实验流程
def main():
    print("=" * 60)
    print("实验三：基于剪枝算法的深度神经网络压缩（MLP版本）")
    print("=" * 60)
    
    # 步骤1: 训练原始模型
    print("\n步骤1: 训练原始SimpleMLP模型...")
    model = SimpleMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_losses, train_accuracies = train_model(model, train_loader, criterion, optimizer, epochs=10)
    
    # 评估原始模型
    original_accuracy = evaluate_model(model, test_loader)
    print(f"\n原始模型测试准确率: {original_accuracy:.2f}%")
    
    # 保存原始模型
    torch.save(model.state_dict(), 'results/original_model.pth')
    
    # 步骤2: 提取神经元激活值
    print("\n步骤2: 提取最后一个隐藏层的神经元激活值...")
    mean_activation, all_features = extract_feature_activations(model, test_loader)
    
    N = len(mean_activation)
    print(f"最后一个隐藏层神经元数量 N = {N}")
    print(f"所有特征形状: {all_features.shape}")
    
    # 步骤3: 可视化神经元激活值
    print("\n步骤3: 可视化神经元激活值分布...")
    visualize_neuron_activations(mean_activation)
    
    # 步骤4: 按激活值排序
    print("\n步骤4: 按激活值排序...")
    sorted_indices = np.argsort(mean_activation)  # 从低到高排序
    print(f"激活值最低的10个神经元: {sorted_indices[:10]}")
    print(f"对应激活值: {mean_activation[sorted_indices[:10]]}")
    
    # 步骤5: 逐步剪枝实验
    print("\n步骤5: 进行剪枝实验 (K = 1 to N-1)...")
    pruning_results = []
    
    # K从1到N-1
    K_values = list(range(1, N))
    
    for K in K_values:
        # 重新加载原始模型
        model_pruned = SimpleMLP()
        model_pruned.load_state_dict(torch.load('results/original_model.pth'))
        model_pruned.eval()
        
        # 剪枝前K个激活值最低的神经元
        indices_to_prune = sorted_indices[:K]
        prune_neurons(model_pruned, indices_to_prune)
        
        # 评估剪枝后的准确率
        pruned_accuracy = evaluate_model(model_pruned, test_loader)
        pruning_results.append(pruned_accuracy)
        
        if K % 5 == 0 or K == 1:
            print(f"K={K:2d}, 剪枝 {K}/{N} 个神经元, 准确率: {pruned_accuracy:.2f}%")
    
    # 步骤6: 绘制剪枝结果图
    print("\n步骤6: 绘制剪枝结果...")
    plt.figure(figsize=(12, 6))
    plt.plot(K_values, pruning_results, marker='o', linewidth=2, markersize=4)
    plt.axhline(y=original_accuracy, color='r', linestyle='--', label=f'原始准确率: {original_accuracy:.2f}%')
    plt.xlabel('剪枝的神经元数 K', fontsize=12)
    plt.ylabel('分类准确率 (%)', fontsize=12)
    plt.title('剪枝对模型准确率的影响', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.xlim(0, N)
    plt.ylim(0, 100)
    
    # 标注关键点
    # 找到准确率下降到90%的点
    threshold_90 = original_accuracy * 0.9
    for i, (k, acc) in enumerate(zip(K_values, pruning_results)):
        if acc < threshold_90:
            plt.axvline(x=k, color='orange', linestyle=':', alpha=0.5)
            plt.text(k, 50, f'K={k}\n{acc:.1f}%', ha='center', fontsize=9, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            break
    
    plt.tight_layout()
    plt.savefig('results/pruning_accuracy_curve.png', dpi=300, bbox_inches='tight')
    print("✅ 剪枝结果图已保存到: results/pruning_accuracy_curve.png")
    plt.show()
    
    # 步骤7: 输出统计信息
    print("\n" + "=" * 60)
    print("实验结果统计")
    print("=" * 60)
    print(f"原始模型准确率: {original_accuracy:.2f}%")
    print(f"最大剪枝数量: {N-1} (保留1个神经元)")
    print(f"剪枝1个神经元后准确率: {pruning_results[0]:.2f}%")
    print(f"剪枝{N//2}个神经元后准确率: {pruning_results[N//2-1]:.2f}%")
    print(f"剪枝{N-1}个神经元后准确率: {pruning_results[-1]:.2f}%")
    
    # 找到准确率下降不超过5%的最大剪枝数
    threshold_95 = original_accuracy * 0.95
    max_prune_5percent = 0
    for i, acc in enumerate(pruning_results):
        if acc >= threshold_95:
            max_prune_5percent = i + 1
    
    print(f"\n在准确率下降不超过5%的情况下，最多可剪枝: {max_prune_5percent} 个神经元")
    print(f"对应准确率: {pruning_results[max_prune_5percent-1]:.2f}%")
    print(f"压缩比例: {max_prune_5percent/N*100:.1f}%")
    
    # 保存结果数据
    results_data = {
        'K_values': K_values,
        'pruning_results': pruning_results,
        'original_accuracy': original_accuracy,
        'mean_activation': mean_activation,
        'sorted_indices': sorted_indices
    }
    np.save('results/pruning_results.npy', results_data)
    print("\n✅ 所有结果已保存到 results/ 目录")
    
    return results_data

if __name__ == "__main__":
    results = main()