"""
工具函数模块
功能：1. 小分子SMILES转为PyG图结构  2. 蛋白质序列转为PyG图结构
适配：PDBBind数据集 + GAT模型 | 运行环境：Windows CPU
"""
import torch
from rdkit import Chem
from torch_geometric.data import Data

# ===================== 全局常量定义 =====================
# 20种天然氨基酸（标准编码）
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA2IDX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
NUM_AMINO_ACID = 20  # 氨基酸one-hot维度

# 小分子原子特征维度：共7维（Toy模型精简特征）
# [原子序数, 成键度数, 形式电荷, 杂化类型, 是否芳香, 隐式氢数, 是否在环中]
LIG_FEAT_DIM = 7


def smiles_to_pyg_graph(smiles: str) -> Data | None:
    """
    将SMILES字符串转换为PyTorch Geometric图数据
    :param smiles: 小分子SMILES表达式
    :return: PyG Data对象 / 无效分子返回None
    """
    # 用RDKit解析SMILES
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # 1. 构建原子节点特征 (N_atoms, 7)
    atom_features = []
    for atom in mol.GetAtoms():
        feat = [
            atom.GetAtomicNum(),                # 1. 原子序数
            atom.GetDegree(),                   # 2. 原子成键度数
            atom.GetFormalCharge(),             # 3. 形式电荷
            float(atom.GetHybridization()),     # 4. 原子杂化类型
            float(atom.GetIsAromatic()),        # 5. 是否为芳香原子
            atom.GetNumExplicitHs(),            # 6. 相连氢原子数
            float(atom.IsInRing())              # 7. 原子是否在环内
        ]
        atom_features.append(feat)
    x = torch.tensor(atom_features, dtype=torch.float)

    # 2. 构建边索引 edge_index (2, N_edges) 无向图
    edge_index = []
    for bond in mol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        edge_index.append([start, end])
        edge_index.append([end, start])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    return Data(x=x, edge_index=edge_index)


def protein_seq_to_pyg_graph(seq: str) -> Data:
    """
    将蛋白质氨基酸序列转换为PyG图数据（序列相邻氨基酸建边）
    :param seq: 氨基酸单字母序列
    :return: PyG Data对象
    """
    # 1. 构建氨基酸one-hot特征 (N_aa, 20)
    aa_features = []
    for aa in seq:
        one_hot = [0.0] * NUM_AMINO_ACID
        if aa in AA2IDX:
            one_hot[AA2IDX[aa]] = 1.0
        aa_features.append(one_hot)
    x = torch.tensor(aa_features, dtype=torch.float)

    # 2. 构建序列边：仅相邻氨基酸相连（无向边）
    edge_index = []
    seq_len = len(seq)
    for i in range(seq_len - 1):
        edge_index.append([i, i + 1])
        edge_index.append([i + 1, i])
    # 兼容单氨基酸序列
    if not edge_index:
        edge_index = [[0, 0]]
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    return Data(x=x, edge_index=edge_index)