import torch
import torch.nn as nn
import torch.nn.functional as F
from my_model.layers.RevIN import RevIN


class IntegratedModel(nn.Module):
    """
    整合模型:结合了频域滤波和嵌入学习的时序预测模型
    Integrated model combining frequency domain filtering and embedding learning
    """

    def __init__(self, configs):
        super(IntegratedModel, self).__init__()
        
        # 基础配置 / Basic configurations
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in  # 输入特征维度 / Input feature dimension
        
        # 嵌入和隐藏层维度 / Embedding and hidden dimensions
        self.embed_size = configs.embed_size if hasattr(configs, 'embed_size') else 128
        self.hidden_size = configs.hidden_size if hasattr(configs, 'hidden_size') else 256
        
        # 超参数 / Hyperparameters
        self.dropout = configs.dropout if hasattr(configs, 'dropout') else 0.1
        self.scale = 0.02
        self.sparsity_threshold = 0.01
        
        # RevIN归一化层 / RevIN normalization layer
        self.revin_layer = RevIN(self.enc_in, affine=True, subtract_last=False)
        
        # Token嵌入层 / Token embedding layer
        self.token_embedding = nn.Linear(self.seq_len, self.embed_size)
        
        # 频域滤波器权重 / Frequency domain filter weights
        # 第一层滤波器 / First layer filter
        self.w1_real = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.w1_imag = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.b1_real = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.b1_imag = nn.Parameter(self.scale * torch.randn(self.embed_size))
        
        # 第二层滤波器 / Second layer filter
        self.w2_real = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.w2_imag = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.b2_real = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.b2_imag = nn.Parameter(self.scale * torch.randn(self.embed_size))
        
        # 时域滤波器(循环卷积) / Temporal filter (circular convolution)
        self.temporal_weight = nn.Parameter(self.scale * torch.randn(1, self.embed_size))
        
        # LayerNorm层 / LayerNorm layers
        self.layernorm1 = nn.LayerNorm(self.embed_size)
        self.layernorm2 = nn.LayerNorm(self.embed_size)
        
        # Dropout层 / Dropout layer
        self.dropout_layer = nn.Dropout(self.dropout)
        
        # 前馈网络 / Feed-forward network
        self.fc = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.embed_size)
        )
        
        # 输出层 / Output layer
        self.output = nn.Linear(self.embed_size, self.pred_len)

    def frequency_filter(self, x):
        """
        频域滤波器 / Frequency domain filter
        Args:
            x: 复数频域表示 / Complex frequency domain representation
        Returns:
            滤波后的频域表示 / Filtered frequency domain representation
        """
        B, N, D = x.shape
        
        # 第一层滤波 / First layer filtering
        o1_real = F.relu(
            torch.einsum('bnd,d->bnd', x.real, self.w1_real) - 
            torch.einsum('bnd,d->bnd', x.imag, self.w1_imag) + 
            self.b1_real
        )
        
        o1_imag = F.relu(
            torch.einsum('bnd,d->bnd', x.imag, self.w1_real) + 
            torch.einsum('bnd,d->bnd', x.real, self.w1_imag) + 
            self.b1_imag
        )
        
        # 第二层滤波 / Second layer filtering
        o2_real = (
            torch.einsum('bnd,d->bnd', o1_real, self.w2_real) - 
            torch.einsum('bnd,d->bnd', o1_imag, self.w2_imag) + 
            self.b2_real
        )
        
        o2_imag = (
            torch.einsum('bnd,d->bnd', o1_imag, self.w2_real) + 
            torch.einsum('bnd,d->bnd', o1_real, self.w2_imag) + 
            self.b2_imag
        )
        
        # 稀疏化处理 / Sparsity processing
        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        y = torch.view_as_complex(y)
        
        return y

    def circular_convolution(self, x, w):
        """
        循环卷积(时域滤波) / Circular convolution (temporal filtering)
        Args:
            x: 输入张量 [B, N, D] / Input tensor [B, N, D]
            w: 卷积核 [1, D] / Convolution kernel [1, D]
        Returns:
            卷积结果 / Convolution result
        """
        x_fft = torch.fft.rfft(x, dim=2, norm='ortho')
        w_fft = torch.fft.rfft(w, dim=1, norm='ortho')
        y = x_fft * w_fft
        out = torch.fft.irfft(y, n=self.embed_size, dim=2, norm="ortho")
        return out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """
        前向传播 / Forward pass
        Args:
            x_enc: 输入序列 [B, L, N] / Input sequence [B, L, N]
        Returns:
            预测结果 [B, pred_len, N] / Prediction result [B, pred_len, N]
        """
        # 输入: [B, L, N]
        B, L, N = x_enc.shape
        
        # RevIN归一化 / RevIN normalization
        x = self.revin_layer(x_enc, 'norm')
        
        # 转置: [B, N, L]
        x = x.permute(0, 2, 1)
        
        # Token嵌入: [B, N, D]
        x = self.token_embedding(x)
        x = self.layernorm1(x)
        
        # === 分支1: 频域滤波 === / Branch 1: Frequency domain filtering
        # FFT变换到频域
        x_freq = torch.fft.rfft(x, dim=1, norm='ortho')
        
        # 频域滤波
        x_filtered = self.frequency_filter(x_freq)
        
        # 加权组合原始频域和滤波后的频域
        x_freq = x_freq * x_filtered
        
        # 逆FFT回到时域: [B, N, D]
        x = torch.fft.irfft(x_freq, n=N, dim=1, norm="ortho")
        
        # === 分支2: 时域循环卷积 === / Branch 2: Temporal circular convolution
        x = self.circular_convolution(x, self.temporal_weight)
        
        # LayerNorm和Dropout
        x = self.layernorm2(x)
        x = self.dropout_layer(x)
        
        # 前馈网络 / Feed-forward network
        x = self.fc(x)
        
        # 输出投影: [B, N, pred_len]
        x = self.output(x)
        
        # 转置回: [B, pred_len, N]
        x = x.permute(0, 2, 1)
        
        # RevIN反归一化 / RevIN denormalization
        x = self.revin_layer(x, 'denorm')
        
        return x


class IntegratedModelV2(nn.Module):
    """
    改进版整合模型:添加残差连接和多尺度特征
    Improved integrated model with residual connections and multi-scale features
    """

    def __init__(self, configs):
        super(IntegratedModelV2, self).__init__()
        
        # 基础配置
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        
        # 嵌入和隐藏层维度
        self.embed_size = configs.embed_size if hasattr(configs, 'embed_size') else 128
        self.hidden_size = configs.hidden_size if hasattr(configs, 'hidden_size') else 256
        
        # 超参数
        self.dropout = configs.dropout if hasattr(configs, 'dropout') else 0.1
        self.scale = 0.02
        self.sparsity_threshold = 0.01
        
        # RevIN归一化层
        self.revin_layer = RevIN(self.enc_in, affine=True, subtract_last=False)
        
        # Token嵌入层
        self.token_embedding = nn.Linear(self.seq_len, self.embed_size)
        
        # 多头频域滤波器
        self.num_freq_heads = 2
        self.freq_filters = nn.ModuleList([
            FrequencyFilter(self.embed_size, self.scale, self.sparsity_threshold)
            for _ in range(self.num_freq_heads)
        ])
        
        # 时域滤波器
        self.temporal_weight = nn.Parameter(self.scale * torch.randn(1, self.embed_size))
        
        # LayerNorm层
        self.layernorm1 = nn.LayerNorm(self.embed_size)
        self.layernorm2 = nn.LayerNorm(self.embed_size)
        self.layernorm3 = nn.LayerNorm(self.embed_size)
        
        # Dropout层
        self.dropout_layer = nn.Dropout(self.dropout)
        
        # 多层前馈网络
        self.fc1 = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.embed_size)
        )
        
        self.fc2 = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.embed_size)
        )
        
        # 输出层
        self.output = nn.Linear(self.embed_size, self.pred_len)

    def circular_convolution(self, x, w):
        """循环卷积"""
        x_fft = torch.fft.rfft(x, dim=2, norm='ortho')
        w_fft = torch.fft.rfft(w, dim=1, norm='ortho')
        y = x_fft * w_fft
        out = torch.fft.irfft(y, n=self.embed_size, dim=2, norm="ortho")
        return out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """前向传播"""
        B, L, N = x_enc.shape
        
        # RevIN归一化
        x = self.revin_layer(x_enc, 'norm')
        
        # 转置: [B, N, L]
        x = x.permute(0, 2, 1)
        
        # Token嵌入: [B, N, D]
        x = self.token_embedding(x)
        residual1 = x
        x = self.layernorm1(x)
        
        # === 多头频域滤波 ===
        x_freq = torch.fft.rfft(x, dim=1, norm='ortho')
        
        # 多个频域滤波器的输出求平均
        freq_outputs = []
        for freq_filter in self.freq_filters:
            freq_out = freq_filter(x_freq)
            freq_outputs.append(freq_out)
        
        x_filtered = torch.stack(freq_outputs, dim=0).mean(dim=0)
        x_freq = x_freq * x_filtered
        
        # 逆FFT回到时域
        x = torch.fft.irfft(x_freq, n=N, dim=1, norm="ortho")
        
        # 残差连接1
        x = x + residual1
        x = self.layernorm2(x)
        
        # === 时域循环卷积 ===
        residual2 = x
        x = self.circular_convolution(x, self.temporal_weight)
        
        # 前馈网络1
        x = self.dropout_layer(x)
        x = self.fc1(x)
        
        # 残差连接2
        x = x + residual2
        x = self.layernorm3(x)
        
        # 前馈网络2
        x = self.fc2(x)
        
        # 输出投影
        x = self.output(x)
        
        # 转置回: [B, pred_len, N]
        x = x.permute(0, 2, 1)
        
        # RevIN反归一化
        x = self.revin_layer(x, 'denorm')
        
        return x


class FrequencyFilter(nn.Module):
    """
    独立的频域滤波器模块
    Independent frequency domain filter module
    """
    
    def __init__(self, embed_size, scale=0.02, sparsity_threshold=0.01):
        super(FrequencyFilter, self).__init__()
        
        self.embed_size = embed_size
        self.sparsity_threshold = sparsity_threshold
        
        # 滤波器权重
        self.w1_real = nn.Parameter(scale * torch.randn(embed_size))
        self.w1_imag = nn.Parameter(scale * torch.randn(embed_size))
        self.b1_real = nn.Parameter(scale * torch.randn(embed_size))
        self.b1_imag = nn.Parameter(scale * torch.randn(embed_size))
        
        self.w2_real = nn.Parameter(scale * torch.randn(embed_size))
        self.w2_imag = nn.Parameter(scale * torch.randn(embed_size))
        self.b2_real = nn.Parameter(scale * torch.randn(embed_size))
        self.b2_imag = nn.Parameter(scale * torch.randn(embed_size))
    
    def forward(self, x):
        """
        Args:
            x: 复数频域表示 [B, N, D]
        Returns:
            滤波后的频域表示 [B, N, D]
        """
        # 第一层滤波
        o1_real = F.relu(
            torch.einsum('bnd,d->bnd', x.real, self.w1_real) - 
            torch.einsum('bnd,d->bnd', x.imag, self.w1_imag) + 
            self.b1_real
        )
        
        o1_imag = F.relu(
            torch.einsum('bnd,d->bnd', x.imag, self.w1_real) + 
            torch.einsum('bnd,d->bnd', x.real, self.w1_imag) + 
            self.b1_imag
        )
        
        # 第二层滤波
        o2_real = (
            torch.einsum('bnd,d->bnd', o1_real, self.w2_real) - 
            torch.einsum('bnd,d->bnd', o1_imag, self.w2_imag) + 
            self.b2_real
        )
        
        o2_imag = (
            torch.einsum('bnd,d->bnd', o1_imag, self.w2_real) + 
            torch.einsum('bnd,d->bnd', o1_real, self.w2_imag) + 
            self.b2_imag
        )
        
        # 稀疏化处理
        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        y = torch.view_as_complex(y)
        
        return y


# 使用示例 / Usage example
if __name__ == "__main__":
    
    class Configs:
        def __init__(self):
            self.seq_len = 96
            self.pred_len = 96
            self.enc_in = 7  # 特征数量
            self.embed_size = 128
            self.hidden_size = 256
            self.dropout = 0.1
    
    configs = Configs()
    
    # 创建模型
    model = IntegratedModel(configs)
    model_v2 = IntegratedModelV2(configs)
    
    # 测试数据
    batch_size = 32
    x = torch.randn(batch_size, configs.seq_len, configs.enc_in)
    
    # 前向传播
    output = model(x)
    output_v2 = model_v2(x)
    
    print(f"输入形状: {x.shape}")
    print(f"Model输出形状: {output.shape}")
    print(f"ModelV2输出形状: {output_v2.shape}")
    print(f"\nModel参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"ModelV2参数量: {sum(p.numel() for p in model_v2.parameters()):,}")