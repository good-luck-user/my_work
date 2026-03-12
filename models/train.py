"""
完整的训练脚本示例
Complete Training Script Example
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from my_model.models.model import IntegratedModelV2
from my_model.data_provider import data_provider


class TimeSeriesDataset(Dataset):
    """
    时序数据集类
    Time series dataset class
    """
    
    def __init__(self, data, seq_len, pred_len):
        """
        Args:
            data: numpy数组 [total_len, num_features]
            seq_len: 输入序列长度
            pred_len: 预测序列长度
        """
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
        
        # 计算可以生成的样本数量
        self.num_samples = len(data) - seq_len - pred_len + 1
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 输入序列
        x = self.data[idx:idx + self.seq_len]
        # 目标序列
        y = self.data[idx + self.seq_len:idx + self.seq_len + self.pred_len]
        
        return torch.FloatTensor(x), torch.FloatTensor(y)


class Configs:
    """模型配置类"""
    
    def __init__(self, **overrides):
        # 数据配置
        self.seq_len = 96           # 输入序列长度
        self.pred_len = 192          # 预测序列长度
        self.enc_in = 7             # 输入特征维度
        self.root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "dataset", "ETT-small"))
        self.data_path = "ETTm1.csv"
        self.data = "ETTm1"
        self.features = "M"
        self.target = "OT"
        self.scale = True
        self.num_workers = 0
        self.test_batch_size = 1
        
        # 模型配置
        self.embed_size = 128       # 嵌入维度
        self.hidden_size = 256      # 隐藏层维度
        self.dropout = 0.08          # Dropout比率
        
        # 训练配置
        self.batch_size = 32
        self.num_epochs = 100
        self.learning_rate = 0.001
        self.weight_decay = 1e-5
        
        # 其他配置
        self.use_gpu = True
        self.gpu_id = 0
        self.patience = 15          # 早停耐心值
        self.model_version = "v2"

        for key, value in overrides.items():
            setattr(self, key, value)

        if self.root_path:
            self.root_path = os.path.abspath(self.root_path)


def build_parser(defaults):
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description="时序预测模型训练脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 数据配置
    parser.add_argument("--seq-len", type=int, default=defaults.seq_len, help="输入序列长度")
    parser.add_argument("--pred-len", type=int, default=defaults.pred_len, help="预测序列长度")
    parser.add_argument("--root-path", type=str, default=defaults.root_path, help="数据集目录")
    parser.add_argument("--data-path", type=str, default=defaults.data_path, help="数据文件名")
    parser.add_argument("--data", type=str, default=defaults.data, help="数据集名称")
    parser.add_argument("--features", type=str, default=defaults.features, help="任务类型: M/MS/S")
    parser.add_argument("--target", type=str, default=defaults.target, help="目标列名")
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers, help="DataLoader worker 数")
    parser.add_argument("--test-batch-size", type=int, default=defaults.test_batch_size, help="测试批大小")

    scale_group = parser.add_mutually_exclusive_group()
    scale_group.add_argument("--scale", dest="scale", action="store_true", help="启用标准化")
    scale_group.add_argument("--no-scale", dest="scale", action="store_false", help="禁用标准化")
    parser.set_defaults(scale=defaults.scale)

    # 模型配置
    parser.add_argument("--embed-size", type=int, default=defaults.embed_size, help="嵌入维度")
    parser.add_argument("--hidden-size", type=int, default=defaults.hidden_size, help="隐藏层维度")
    parser.add_argument("--dropout", type=float, default=defaults.dropout, help="Dropout 比率")
    parser.add_argument(
        "--model-version",
        choices=["v1", "v2"],
        default=defaults.model_version,
        help="模型版本"
    )

    # 训练配置
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="训练批大小")
    parser.add_argument("--num-epochs", type=int, default=defaults.num_epochs, help="训练轮数")
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay, help="权重衰减")
    parser.add_argument("--patience", type=int, default=defaults.patience, help="早停耐心值")

    # 设备配置
    parser.add_argument("--gpu-id", type=int, default=defaults.gpu_id, help="GPU 编号")
    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument("--use-gpu", dest="use_gpu", action="store_true", help="启用 GPU")
    gpu_group.add_argument("--no-gpu", dest="use_gpu", action="store_false", help="禁用 GPU")
    parser.set_defaults(use_gpu=defaults.use_gpu)

    return parser


def parse_configs():
    """解析命令行参数并生成配置"""
    defaults = Configs()
    parser = build_parser(defaults)
    args = parser.parse_args()
    return Configs(**vars(args))


def print_config_summary(configs):
    """打印关键配置，方便确认命令行参数已生效"""
    print("当前配置:")
    print(
        f"  model={configs.model_version} | embed_size={configs.embed_size} | "
        f"hidden_size={configs.hidden_size} | dropout={configs.dropout}"
    )
    print(
        f"  batch_size={configs.batch_size} | num_epochs={configs.num_epochs} | "
        f"learning_rate={configs.learning_rate} | weight_decay={configs.weight_decay}"
    )
    print(
        f"  use_gpu={configs.use_gpu} | gpu_id={configs.gpu_id} | "
        f"patience={configs.patience}"
    )
    print(
        f"  data={configs.data} | data_path={configs.data_path} | "
        f"seq_len={configs.seq_len} | pred_len={configs.pred_len}"
    )


class Trainer:
    """训练器类"""
    
    def __init__(self, model, configs):
        self.model = model
        self.configs = configs
        
        # 设置设备
        if configs.use_gpu and torch.cuda.is_available():
            self.device = torch.device(f'cuda:{configs.gpu_id}')
        else:
            self.device = torch.device('cpu')
        
        self.model = self.model.to(self.device)
        
        # 损失函数
        self.criterion = nn.MSELoss()
        self.criterion2 = nn.L1Loss()
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=configs.learning_rate,
            weight_decay=configs.weight_decay
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # 早停
        self.best_loss = float('inf')
        self.patience_counter = 0
        
    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # 前向传播
            output = self.model(batch_x)
            loss = self.criterion(output, batch_y)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                output = self.model(batch_x)
                loss = self.criterion(output, batch_y)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        return avg_loss
    def validate_mae(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                output = self.model(batch_x)
                loss = self.criterion2(output, batch_y)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        return avg_loss
    
    def train(self, train_loader, val_loader):
        """完整训练流程"""
        print(f"开始训练,设备: {self.device}")
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.configs.num_epochs):
            # 训练
            train_loss = self.train_epoch(train_loader)
            
            # 验证
            val_loss = self.validate(val_loader)
            
            # 更新学习率
            self.scheduler.step(val_loss)
            
            # 打印信息
            print(f'Epoch [{epoch+1}/{self.configs.num_epochs}] '
                  f'Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}')
            
            # 早停检查
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.patience_counter = 0
                # 保存最佳模型
                self.save_checkpoint('best_model.pth')
                print(f'保存最佳模型,验证损失: {val_loss:.6f}')
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.configs.patience:
                    print(f'早停! 最佳验证损失: {self.best_loss:.6f}')
                    break
        
        print('训练完成!')
    
    def save_checkpoint(self, path):
        """保存检查点"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
        }, path)
    
    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_loss = checkpoint['best_loss']
        print(f'加载检查点,最佳损失: {self.best_loss:.6f}')


def prepare_data(configs):
    """准备数据"""
    if configs.root_path and configs.data_path:
        csv_path = os.path.join(configs.root_path, configs.data_path)
        if os.path.exists(csv_path):
            train_dataset, train_loader = data_provider(configs, flag="train")
            val_dataset, val_loader = data_provider(configs, flag="val")
            test_dataset, test_loader = data_provider(configs, flag="test")
            configs.enc_in = int(train_dataset.data_x.shape[-1])
            return train_loader, val_loader, test_loader

    raise FileNotFoundError(f"数据加载失败: {os.path.join(configs.root_path, configs.data_path)}")
    


def main():
    """主函数"""
    # 创建配置
    configs = parse_configs()
    print_config_summary(configs)
    
    # 准备数据
    print("\n准备数据...")
    train_loader, val_loader, test_loader = prepare_data(configs)
    print("train samples:", len(train_loader.dataset))
    print("val samples:", len(val_loader.dataset))
    print("test samples:", len(test_loader.dataset))
    
    
    # 创建模型
    print("\n创建模型...")
    if configs.model_version == "v1":
        model = IntegratedModel(configs)
    else:
        model = IntegratedModelV2(configs)
    
    # 创建训练器
    trainer = Trainer(model, configs)
    
    # 开始训练
    print("\n" + "="*50)
    trainer.train(train_loader, val_loader)
    
    # 加载最佳模型并进行测试
    print("\n加载最佳模型进行测试...")
    trainer.load_checkpoint('best_model.pth')
    
    # 测试
    test_mse = trainer.validate(test_loader)
    test_mae = trainer.validate_mae(test_loader)
    print(f"测试mse: {test_mse:.6f}")
    print(f"测试mae: {test_mae:.6f}")


if __name__ == "__main__":
    main()
