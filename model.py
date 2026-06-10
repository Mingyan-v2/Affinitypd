"""
模型定义模块：双分支GAT 蛋白质-小分子亲和力预测模型
架构：小分子GAT编码器 + 蛋白质GAT编码器 + 特征融合 + MLP回归输出
任务：预测pKd（药物-靶点结合亲和力）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from utils import LIG_FEAT_DIM, NUM_AMINO_ACID


class GATAffinityPredictor(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super(GATAffinityPredictor, self).__init__()
        self.hidden_dim = hidden_dim

        # ==================== 分支1：小分子GAT编码器（原子图） ====================
        # 第一层GAT：7维原子特征 -> 隐藏维度
        self.lig_gat_1 = GATConv(
            in_channels=LIG_FEAT_DIM,
            out_channels=hidden_dim,
            heads=1,          # Toy模型：单头注意力，轻量化
            add_self_loops=True
        )
        # 第二层GAT：进一步提取原子间高阶特征
        self.lig_gat_2 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=1,
            add_self_loops=True
        )

        # ==================== 分支2：蛋白质GAT编码器（氨基酸图） ====================
        # 第一层GAT：20维氨基酸one-hot -> 隐藏维度
        self.prot_gat_1 = GATConv(
            in_channels=NUM_AMINO_ACID,
            out_channels=hidden_dim,
            heads=1,
            add_self_loops=True
        )
        # 第二层GAT：提取氨基酸序列依赖特征
        self.prot_gat_2 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=1,
            add_self_loops=True
        )

        # ==================== 特征融合 & 回归预测头 ====================
        # 拼接分子+蛋白特征：hidden_dim*2 -> hidden_dim
        self.fc_fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        # 最终输出：hidden_dim -> 1维亲和力值
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self,
                lig_x, lig_edge_index, lig_batch,
                prot_x, prot_edge_index, prot_batch):
        """
        前向传播函数
        :param lig_x: 小分子原子特征 [N_atoms, 7]
        :param lig_edge_index: 小分子边索引 [2, N_edges]
        :param lig_batch: 小分子批次索引 [N_atoms]
        :param prot_x: 蛋白质氨基酸特征 [N_aa, 20]
        :param prot_edge_index: 蛋白质边索引 [2, N_edges]
        :param prot_batch: 蛋白质批次索引 [N_aa]
        :return: 预测的pKd值 [batch_size, 1]
        """
        # 1. 小分子特征提取 + 全局平均池化（原子->分子全局向量）
        lig_h = F.relu(self.lig_gat_1(lig_x, lig_edge_index))
        lig_h = F.relu(self.lig_gat_2(lig_h, lig_edge_index))
        lig_global = global_mean_pool(lig_h, lig_batch)  # [batch, hidden_dim]

        # 2. 蛋白质特征提取 + 全局平均池化（氨基酸->蛋白全局向量）
        prot_h = F.relu(self.prot_gat_1(prot_x, prot_edge_index))
        prot_h = F.relu(self.prot_gat_2(prot_h, prot_edge_index))
        prot_global = global_mean_pool(prot_h, prot_batch)  # [batch, hidden_dim]

        # 3. 特征拼接融合
        fused = torch.cat([lig_global, prot_global], dim=1)  # [batch, hidden_dim*2]

        # 4. 全连接层 + 输出预测值
        out = F.relu(self.fc_fusion(fused))
        pred = self.fc_out(out)

        return pred