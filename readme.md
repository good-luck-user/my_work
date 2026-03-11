# 整合模型使用说明

## 模型概述

这个整合模型结合了两个原始模型的优点:
1. **频域滤波** - 使用复数域的多层滤波器提取频域特征
2. **时域循环卷积** - 通过FFT实现高效的循环卷积操作
3. **RevIN归一化** - 可逆的实例归一化,提升模型稳定性

## 模型架构

### IntegratedModel (基础版本)
- Token嵌入层
- 双层频域滤波器
- 时域循环卷积
- 前馈网络
- RevIN归一化

### IntegratedModelV2 (改进版本)
- 多头频域滤波器 (2个头)
- 残差连接
- 多层前馈网络
- LayerNorm层

## 使用方法

### 1. 基本配置

```python
class Configs:
    def __init__(self):
        # 必需参数
        self.seq_len = 96           # 输入序列长度
        self.pred_len = 96          # 预测序列长度
        self.enc_in = 7             # 输入特征维度(通道数)
        
        # 可选参数(如果不提供,会使用默认值)
        self.embed_size = 128       # 嵌入维度
        self.hidden_size = 256      # 隐藏层维度
        self.dropout = 0.1          # Dropout比率
```

### 2. 创建模型

```python
from integrated_model import IntegratedModel, IntegratedModelV2

# 创建配置
configs = Configs()

# 选择模型版本
model = IntegratedModel(configs)      # 基础版本
# 或
model = IntegratedModelV2(configs)    # 改进版本

# 移动到GPU(如果可用)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

### 3. 训练示例

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
model.train()
for epoch in range(num_epochs):
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)  # [B, seq_len, enc_in]
        batch_y = batch_y.to(device)  # [B, pred_len, enc_in]
        
        # 前向传播
        output = model(batch_x)
        
        # 计算损失
        loss = criterion(output, batch_y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
```

### 4. 预测示例

```python
model.eval()
with torch.no_grad():
    # 输入数据: [batch_size, seq_len, enc_in]
    test_input = torch.randn(32, 96, 7).to(device)
    
    # 预测
    prediction = model(test_input)
    # 输出形状: [batch_size, pred_len, enc_in]
    
    print(f"预测结果形状: {prediction.shape}")
```

## 主要特性

### 1. 频域滤波
- 使用FFT将时域信号转换到频域
- 通过可学习的复数权重进行滤波
- 支持稀疏化处理(soft shrinkage)

### 2. 时域循环卷积
- 通过FFT实现高效的循环卷积
- 捕捉时间序列的周期性模式

### 3. RevIN归一化
- 可逆的实例归一化
- 在预测后自动反归一化
- 提升模型的泛化能力

### 4. 残差连接(仅V2版本)
- 缓解梯度消失问题
- 加速训练收敛

## 超参数调优建议

| 参数 | 推荐范围 | 说明 |
|------|----------|------|
| embed_size | 64-256 | 嵌入维度,影响模型容量 |
| hidden_size | 128-512 | 隐藏层维度,通常是embed_size的2倍 |
| dropout | 0.05-0.2 | Dropout比率,防止过拟合 |
| learning_rate | 1e-4 to 1e-3 | 学习率 |

## 模型对比

| 特性 | IntegratedModel | IntegratedModelV2 |
|------|----------------|-------------------|
| 频域滤波头数 | 1 | 2 |
| 残差连接 | ❌ | ✅ |
| 前馈网络层数 | 1 | 2 |
| 参数量 | 较少 | 较多 |
| 训练速度 | 较快 | 较慢 |
| 性能 | 良好 | 更好 |

## 注意事项

1. **输入格式**: 确保输入数据形状为 `[batch_size, seq_len, enc_in]`
2. **归一化**: 模型内部使用RevIN,无需预先归一化
3. **GPU内存**: V2版本参数量更大,需要更多GPU内存
4. **batch_size**: 建议使用32-128之间的batch size

## 依赖项

```
torch>=1.9.0
numpy
```

额外需要的自定义层:
- `layers.RevIN`: RevIN归一化层

## 文件结构

```
.
├── integrated_model.py          # 整合模型主文件
├── layers/
│   └── RevIN.py                 # RevIN归一化层
└── MODEL_README.md              # 本文档
```

## 示例输出

```
输入形状: torch.Size([32, 96, 7])
Model输出形状: torch.Size([32, 96, 7])
ModelV2输出形状: torch.Size([32, 96, 7])

Model参数量: 234,623
ModelV2参数量: 345,983
```