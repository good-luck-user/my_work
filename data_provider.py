import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class Dataset_Custom(Dataset):
    def __init__(
        self,
        root_path,
        data_path,
        flag="train",
        size=None,
        features="M",
        target="OT",
        scale=True,
    ):
        if size is None:
            raise ValueError("size 不能为空，格式为 [seq_len, pred_len]")
        self.seq_len = int(size[0])
        self.pred_len = int(size[1])

        assert flag in ["train", "val", "test"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale

        self.root_path = root_path
        self.data_path = data_path

        self.data_x = None
        self.data_y = None
        self.mean = None
        self.std = None

        self.__read_data__()

    def _select_columns(self, df_raw):
        if self.features in {"M", "MS"}:
            if "date" in df_raw.columns:
                return df_raw.drop(columns=["date"])
            return df_raw.iloc[:, 1:]

        if self.features == "S":
            if self.target in df_raw.columns:
                return df_raw[[self.target]]
            if isinstance(self.target, str) and self.target.isdigit():
                col_idx = int(self.target)
                if "date" in df_raw.columns:
                    cols = [c for c in df_raw.columns if c != "date"]
                    if col_idx >= len(cols):
                        raise IndexError(f"target 列索引越界: {self.target}")
                    return df_raw[[cols[col_idx]]]
                if col_idx >= len(df_raw.columns):
                    raise IndexError(f"target 列索引越界: {self.target}")
                return df_raw[[df_raw.columns[col_idx]]]
            raise KeyError(f"找不到 target 列: {self.target}")

        raise ValueError(f"不支持的 features: {self.features}")

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        num_total = len(df_raw)
        num_train = int(num_total * 0.7)
        num_test = int(num_total * 0.2)
        num_val = num_total - num_train - num_test

        border1s = [0, num_train - self.seq_len, num_total - num_test - self.seq_len]
        border2s = [num_train, num_train + num_val, num_total]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if border1 < 0:
            raise ValueError("数据长度太短，无法在保持 seq_len 上下文的前提下划分数据集")

        df_data = self._select_columns(df_raw)
        data = df_data.values.astype(np.float32)

        if self.scale:
            train_data = data[border1s[0] : border2s[0]]
            mean = train_data.mean(axis=0, keepdims=True)
            std = train_data.std(axis=0, keepdims=True)
            std = np.where(std < 1e-8, 1.0, std)
            data = (data - mean) / std
            self.mean = mean
            self.std = std

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len

        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        return torch.from_numpy(seq_x).float(), torch.from_numpy(seq_y).float()

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1


class Dataset_ETT_minute(Dataset):
    def __init__(
        self,
        root_path,
        data_path,
        flag="train",
        size=None,
        features="M",
        target="OT",
        scale=True,
    ):
        if size is None:
            raise ValueError("size 不能为空，格式为 [seq_len, pred_len]")
        self.seq_len = int(size[0])
        self.pred_len = int(size[1])

        assert flag in ["train", "val", "test"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale

        self.root_path = root_path
        self.data_path = data_path

        self.data_x = None
        self.data_y = None
        self.mean = None
        self.std = None

        self.__read_data__()

    def _select_columns(self, df_raw):
        if self.features in {"M", "MS"}:
            cols_data = df_raw.columns[1:]
            return df_raw[cols_data]
        if self.features == "S":
            return df_raw[[self.target]]
        raise ValueError(f"不支持的 features: {self.features}")

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        border1s = [
            0,
            12 * 30 * 24 * 4 - self.seq_len,
            12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len,
        ]
        border2s = [
            12 * 30 * 24 * 4,
            12 * 30 * 24 * 4 + 4 * 30 * 24 * 4,
            12 * 30 * 24 * 4 + 8 * 30 * 24 * 4,
        ]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        if border1 < 0:
            raise ValueError("数据长度太短，无法在保持 seq_len 上下文的前提下划分数据集")
        if border2 > len(df_raw):
            raise ValueError(
                f"数据长度({len(df_raw)})不足以按 ETTm 固定边界切分到 {border2}，无法与 FilterNet 对齐"
            )

        df_data = self._select_columns(df_raw)
        data = df_data.values.astype(np.float32)

        if self.scale:
            train_data = data[border1s[0] : border2s[0]]
            mean = train_data.mean(axis=0, keepdims=True)
            std = train_data.std(axis=0, keepdims=True)
            std = np.where(std < 1e-8, 1.0, std)
            data = (data - mean) / std
            self.mean = mean
            self.std = std

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len

        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        return torch.from_numpy(seq_x).float(), torch.from_numpy(seq_y).float()

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1


class Dataset_ETT_hour(Dataset):
    def __init__(
        self,
        root_path,
        data_path,
        flag="train",
        size=None,
        features="M",
        target="OT",
        scale=True,
    ):
        if size is None:
            raise ValueError("size 不能为空，格式为 [seq_len, pred_len]")
        self.seq_len = int(size[0])
        self.pred_len = int(size[1])

        assert flag in ["train", "val", "test"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale

        self.root_path = root_path
        self.data_path = data_path

        self.data_x = None
        self.data_y = None
        self.mean = None
        self.std = None

        self.__read_data__()

    def _select_columns(self, df_raw):
        if self.features in {"M", "MS"}:
            cols_data = df_raw.columns[1:]
            return df_raw[cols_data]
        if self.features == "S":
            return df_raw[[self.target]]
        raise ValueError(f"不支持的 features: {self.features}")

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        border1s = [
            0,
            12 * 30 * 24 - self.seq_len,
            12 * 30 * 24 + 4 * 30 * 24 - self.seq_len,
        ]
        border2s = [
            12 * 30 * 24,
            12 * 30 * 24 + 4 * 30 * 24,
            12 * 30 * 24 + 8 * 30 * 24,
        ]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        if border1 < 0:
            raise ValueError("数据长度太短，无法在保持 seq_len 上下文的前提下划分数据集")
        if border2 > len(df_raw):
            raise ValueError(
                f"数据长度({len(df_raw)})不足以按 ETTh 固定边界切分到 {border2}，无法与 FilterNet 对齐"
            )

        df_data = self._select_columns(df_raw)
        data = df_data.values.astype(np.float32)

        if self.scale:
            train_data = data[border1s[0] : border2s[0]]
            mean = train_data.mean(axis=0, keepdims=True)
            std = train_data.std(axis=0, keepdims=True)
            std = np.where(std < 1e-8, 1.0, std)
            data = (data - mean) / std
            self.mean = mean
            self.std = std

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len

        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        return torch.from_numpy(seq_x).float(), torch.from_numpy(seq_y).float()

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1


def data_provider(args, flag):
    if not getattr(args, "root_path", None) or not getattr(args, "data_path", None):
        raise ValueError("请在 configs 里设置 root_path 与 data_path")

    data_name = getattr(args, "data", "custom")
    if data_name in {"ETTm1", "ETTm2"}:
        Data = Dataset_ETT_minute
    elif data_name in {"ETTh1", "ETTh2"}:
        Data = Dataset_ETT_hour
    else:
        Data = Dataset_Custom

    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.pred_len],
        features=getattr(args, "features", "M"),
        target=getattr(args, "target", "OT"),
        scale=getattr(args, "scale", True),
    )

    shuffle_flag = flag == "train"
    if flag == "test":
        batch_size = getattr(args, "test_batch_size", 1)
    else:
        batch_size = getattr(args, "batch_size", 32)
    num_workers = getattr(args, "num_workers", 0)
    drop_last = True

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=num_workers,
        drop_last=drop_last,
    )
    return data_set, data_loader
