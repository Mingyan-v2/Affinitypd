import pandas as pd
import torch
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from utils import smiles_to_pyg_graph, protein_seq_to_pyg_graph


# 自定义PDBBind图数据集类，继承PyG标准Dataset基类
class PDBBindDataset(Dataset):
    # 数据集初始化
    def __init__(self, csv_path, transform=None, pre_transform=None):
        super().__init__(None, transform, pre_transform)  # 调用父类构造方法，PyG固定写法
        self.df = pd.read_csv(csv_path)                   # 读取CSV数据集文件
        self.data_list = self._build_graph_data()         # 开始构建图样本列表

    # 内部方法：遍历数据，生成分子+蛋白组合图样本
    def _build_graph_data(self):
        data_list = []                                   # 存储所有有效图样本
        print(f"开始构建图数据，总样本数：{len(self.df)}")

        # 遍历CSV每一行，tqdm显示构建进度
        for idx, row in tqdm(self.df.iterrows(), total=len(self.df)):
            smiles = str(row["smiles"]).strip()            # 提取小分子SMILES字符串
            prot_seq = str(row["protein_seq"]).strip()     # 提取蛋白序列字符串
            pkd = float(row["pkd"])                       # 提取亲和力标签pKd

            lig_graph = smiles_to_pyg_graph(smiles)       # SMILES转为小分子图对象
            if lig_graph is None:                         # 过滤转换失败的无效样本
                continue

            prot_graph = protein_seq_to_pyg_graph(prot_seq)# 蛋白序列转为蛋白图对象

            # 组装单个样本：同时包含分子、蛋白特征与标签
            data = Data(
                x=lig_graph.x,                            # 小分子原子特征矩阵
                edge_index=lig_graph.edge_index,          # 小分子原子连接边索引
                prot_x=prot_graph.x,                      # 蛋白氨基酸特征矩阵
                prot_edge_index=prot_graph.edge_index,    # 蛋白氨基酸连接边索引
                y=torch.tensor([pkd], dtype=torch.float),  # 回归标签pKd张量
            )
            data_list.append(data)                        # 将当前样本加入列表

        print(f"有效样本数：{len(data_list)}")
        return data_list

    # PyG要求实现：原始文件名，此处未使用
    @property
    def raw_file_names(self):
        return []

    # PyG要求实现：处理后文件名，此处未使用
    @property
    def processed_file_names(self):
        return []

    # PyG要求实现：返回数据集样本总数
    def len(self):
        return len(self.data_list)

    # PyG要求实现：根据索引获取单个样本
    def get(self, idx):
        return self.data_list[idx]


# 生成训练集、测试集数据加载器
def get_dataloaders(csv_path, batch_size=1, test_ratio=0.2, seed=42):
    full_dataset = PDBBindDataset(csv_path)              # 加载完整数据集
    # 划分训练集、测试集，固定随机种子保证结果可复现
    train_set, test_set = train_test_split(
        full_dataset.data_list, test_size=test_ratio, random_state=seed
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)  # 训练集加载器，打乱顺序
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)   # 测试集加载器，不打乱顺序
    return train_loader, test_loader                   # 返回两个加载器