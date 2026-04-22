import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 1. 加载和预处理数据
print("正在加载数据...")
dataset = pd.read_csv('dataset.csv', header=None)
dataset.columns = ['x', 'y', 'label']

# 将标签从1-4转换为0-3，以便在PyTorch中使用
dataset['label'] = dataset['label'] - 1

# 提取特征和标签
X = dataset[['x', 'y']].values
y = dataset['label'].values

# 随机排序并分割训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

# 数据标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 转换为PyTorch张量
train_data = TensorDataset(
    torch.FloatTensor(X_train), 
    torch.LongTensor(y_train)
)
test_data = TensorDataset(
    torch.FloatTensor(X_test), 
    torch.LongTensor(y_test)
)

# 创建数据加载器
batch_size = 64
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

# 2. 定义不同的神经网络模型类
class SimpleNN(nn.Module):
    def __init__(self, hidden_size=64, activation='relu'):
        super(SimpleNN, self).__init__()
        
        # 定义激活函数
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        
        # 定义网络层
        self.layer1 = nn.Linear(2, hidden_size)
        self.layer2 = nn.Linear(hidden_size, 4)  # 4个输出类别
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

class DeeperNN(nn.Module):
    def __init__(self, hidden_sizes=[64, 32], activation='relu'):
        super(DeeperNN, self).__init__()
        
        # 定义激活函数
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        
        # 创建层列表
        layers = []
        input_size = 2
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(self.activation)
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 4))  # 输出层
        
        # 将层组合成序列
        self.model = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.model(x)

# 3. 定义训练和评估函数
def train_model(model, train_loader, test_loader, criterion, optimizer, epochs=50):
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []
    
    for epoch in range(epochs):
        # 训练模式
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, labels in train_loader:
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 记录损失和准确率
            train_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
        
        # 测试模式
        model.eval()
        test_loss = 0.0
        correct_test = 0
        total_test = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()
        
        # 计算平均损失和准确率
        train_loss = train_loss / len(train_loader.dataset)
        test_loss = test_loss / len(test_loader.dataset)
        train_accuracy = correct_train / total_train
        test_accuracy = correct_test / total_test
        
        # 保存记录
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accuracies.append(train_accuracy)
        test_accuracies.append(test_accuracy)
        
        # 打印每轮的结果
        print(f'Epoch {epoch+1}/{epochs}, '\
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}, '\
              f'Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.4f}')
    
    return {
        'model': model,
        'train_losses': train_losses,
        'test_losses': test_losses,
        'train_accuracies': train_accuracies,
        'test_accuracies': test_accuracies
    }

# 4. 可视化结果
def plot_results(results, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 绘制损失曲线
    ax1.plot(results['train_losses'], label='Training Loss')
    ax1.plot(results['test_losses'], label='Test Loss')
    ax1.set_title('Loss vs. Epochs')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # 绘制准确率曲线
    ax2.plot(results['train_accuracies'], label='Training Accuracy')
    ax2.plot(results['test_accuracies'], label='Test Accuracy')
    ax2.set_title('Accuracy vs. Epochs')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png')
    plt.close()

# 5. 实验函数
def run_experiment(config, title):
    # 初始化模型
    if config['type'] == 'simple':
        model = SimpleNN(
            hidden_size=config['hidden_size'],
            activation=config['activation']
        )
    else:
        model = DeeperNN(
            hidden_sizes=config['hidden_sizes'],
            activation=config['activation']
        )
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    # 训练模型
    print(f"\n开始训练模型: {title}")
    results = train_model(
        model, 
        train_loader, 
        test_loader, 
        criterion, 
        optimizer, 
        epochs=config['epochs']
    )
    
    # 可视化结果
    plot_results(results, title)
    
    # 返回最终结果
    final_results = {
        'title': title,
        'config': config,
        'final_train_loss': results['train_losses'][-1],
        'final_test_loss': results['test_losses'][-1],
        'final_train_accuracy': results['train_accuracies'][-1],
        'final_test_accuracy': results['test_accuracies'][-1]
    }
    
    return final_results

# 6. 运行不同的实验
if __name__ == "__main__":
    # 定义不同的实验配置
    experiments = [
        {
            'config': {
                'type': 'simple',
                'hidden_size': 64,
                'activation': 'relu',
                'learning_rate': 0.001,
                'epochs': 50
            },
            'title': '单隐藏层网络 (ReLU, 64神经元)'
        },
        {
            'config': {
                'type': 'simple',
                'hidden_size': 64,
                'activation': 'sigmoid',
                'learning_rate': 0.001,
                'epochs': 50
            },
            'title': '单隐藏层网络 (Sigmoid, 64神经元)'
        },
        {
            'config': {
                'type': 'simple',
                'hidden_size': 64,
                'activation': 'tanh',
                'learning_rate': 0.001,
                'epochs': 50
            },
            'title': '单隐藏层网络 (Tanh, 64神经元)'
        },
        {
            'config': {
                'type': 'simple',
                'hidden_size': 128,
                'activation': 'relu',
                'learning_rate': 0.001,
                'epochs': 50
            },
            'title': '单隐藏层网络 (ReLU, 128神经元)'
        },
        {
            'config': {
                'type': 'deeper',
                'hidden_sizes': [64, 32],
                'activation': 'relu',
                'learning_rate': 0.001,
                'epochs': 50
            },
            'title': '双隐藏层网络 (ReLU, 64+32神经元)'
        }
    ]
    
    # 运行所有实验
    all_results = []
    for exp in experiments:
        result = run_experiment(exp['config'], exp['title'])
        all_results.append(result)
    
    # 生成实验报告
    print("\n===== 实验报告 =====")
    print("\n各模型性能对比:")
    print("-" * 100)
    print("模型名称                           训练准确率    测试准确率    训练损失     测试损失")
    print("-" * 100)
    
    for result in all_results:
        # 使用固定宽度的空格确保对齐
        print(f"{result['title']:<30} "
              f"{result['final_train_accuracy']:.4f}    "
              f"{result['final_test_accuracy']:.4f}    "
              f"{result['final_train_loss']:.6f} "
              f"{result['final_test_loss']:.6f}")
    
    print("-" * 100)
    
    # 找出最佳模型
    best_model = max(all_results, key=lambda x: x['final_test_accuracy'])
    print(f"\n最佳模型: {best_model['title']}")
    print(f"测试准确率: {best_model['final_test_accuracy']:.4f}")
    print(f"配置: {best_model['config']}")
 