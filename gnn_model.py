# gnn_model.py
# 图神经网络模型定义：包含图编码器、时序聚合、可信度预测，以及动量编码器（用于对比学习）

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
import math


def init_weights(m):
    """权重初始化函数"""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class GNNEncoder(nn.Module):
    """
    图神经网络编码器：将单个时间切片的图编码为节点表示和图表示
    支持 GCN 或 GAT
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.gnn_type = cfg.gnn_type
        self.in_dim = cfg.node_feat_unified_dim
        self.hidden_dim = cfg.gnn_hidden_dim
        self.out_dim = cfg.gnn_out_dim
        self.dropout = cfg.dropout

        # 构建GNN层
        self.convs = nn.ModuleList()
        if self.gnn_type == 'gcn':
            # 第一层
            self.convs.append(GCNConv(self.in_dim, self.hidden_dim))
            # 中间层
            for _ in range(cfg.gnn_layers - 2):
                self.convs.append(GCNConv(self.hidden_dim, self.hidden_dim))
            # 输出层
            if cfg.gnn_layers > 1:
                self.convs.append(GCNConv(self.hidden_dim, self.out_dim))
        elif self.gnn_type == 'gat':
            heads = cfg.gat_heads
            concat = cfg.gat_concat
            # 第一层
            self.convs.append(
                GATConv(self.in_dim, self.hidden_dim // heads, heads=heads, concat=concat, dropout=self.dropout))
            # 中间层（如果有多层）
            for _ in range(cfg.gnn_layers - 2):
                in_dim = self.hidden_dim if concat else self.hidden_dim // heads
                self.convs.append(
                    GATConv(in_dim, self.hidden_dim // heads, heads=heads, concat=concat, dropout=self.dropout))
            # 输出层
            if cfg.gnn_layers > 1:
                in_dim = self.hidden_dim if concat else self.hidden_dim // heads
                self.convs.append(
                    GATConv(in_dim, self.out_dim // heads, heads=heads, concat=concat, dropout=self.dropout))
        else:
            raise ValueError(f"Unsupported GNN type: {self.gnn_type}")

        self.norms = nn.ModuleList([nn.LayerNorm(self.hidden_dim) for _ in range(cfg.gnn_layers - 1)])
        self.dropout_layer = nn.Dropout(self.dropout)
        self.apply(init_weights)

    def forward(self, data):
        """
        data: torch_geometric.data.Data 对象，包含 x, edge_index
        返回：
            node_emb: 节点表示 [num_nodes, out_dim]
            graph_emb: 图表示 [out_dim] (通过平均池化获得)
        """
        x, edge_index = data.x, data.edge_index
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:  # 除最后一层外都加激活和归一化
                x = F.elu(x)
                x = self.norms[i](x)
                x = self.dropout_layer(x)
        # 最后一层输出不加激活（留给后续模块）
        # 图级表示：平均池化
        graph_emb = global_mean_pool(x, torch.zeros(x.size(0), dtype=torch.long, device=x.device))  # 所有节点属于同一个图，batch全0
        return x, graph_emb.squeeze(0)  # [out_dim]


class TemporalAggregator(nn.Module):
    """
    时序聚合模块：将多个时间切片的图表示聚合成一个动态表示
    支持平均、最大、多头自注意力
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.agg_type = cfg.temporal_agg
        self.hidden_dim = cfg.gnn_out_dim
        self.dropout = cfg.temporal_attn_dropout

        if self.agg_type == 'multihead_attn':
            self.attn = nn.MultiheadAttention(
                embed_dim=self.hidden_dim,
                num_heads=cfg.temporal_attn_heads,
                dropout=self.dropout,
                batch_first=True
            )
            # 位置编码
            self.pos_encoder = PositionalEncoding(self.hidden_dim, dropout=self.dropout, max_len=cfg.max_time_slices)
        self.apply(init_weights)

    def forward(self, seq_embs):
        """
        seq_embs: [seq_len, hidden_dim] 时间序列的图表示，按时间顺序排列
        返回聚合后的表示 [hidden_dim]
        """
        if self.agg_type == 'mean':
            return seq_embs.mean(dim=0)
        elif self.agg_type == 'max':
            return seq_embs.max(dim=0)[0]
        elif self.agg_type == 'multihead_attn':
            # 添加batch维度: [1, seq_len, hidden_dim]
            seq = seq_embs.unsqueeze(0)  # [1, seq_len, hidden_dim]
            seq = self.pos_encoder(seq)
            # 自注意力：query = 最后一个时间步？或者用可学习的CLS？这里用最后一个时间步作为query，key/value为整个序列
            # 或者直接用序列本身作为query，输出是序列的加权和
            attn_output, attn_weights = self.attn(seq, seq, seq)
            # 使用最后一个时间步的输出作为聚合表示
            return attn_output[0, -1, :]  # [hidden_dim]
        else:
            raise ValueError(f"Unsupported temporal aggregation type: {self.agg_type}")


class PositionalEncoding(nn.Module):
    """位置编码（用于时序注意力）"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class Predictor(nn.Module):
    """可信度预测MLP"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.gnn_out_dim
        hidden_dims = cfg.predictor_hidden_dims
        dropout = cfg.predictor_dropout

        layers = []
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))  # 输出单个值
        self.mlp = nn.Sequential(*layers)
        self.apply(init_weights)

    def forward(self, x):
        # x: [hidden_dim] 或 [batch, hidden_dim]
        return torch.sigmoid(self.mlp(x)).squeeze(-1)  # 概率


class DyKGCL(nn.Module):
    """
    完整模型：包含在线编码器、动量编码器（用于对比学习）、时序聚合器、预测器
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.online_encoder = GNNEncoder(cfg)  # 在线编码器
        self.momentum_encoder = GNNEncoder(cfg)  # 动量编码器（参数不更新，通过EMA从在线编码器复制）
        self.temporal_agg = TemporalAggregator(cfg)
        self.predictor = Predictor(cfg)

        # 初始化动量编码器与在线编码器相同参数
        for param_q, param_k in zip(self.online_encoder.parameters(), self.momentum_encoder.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False  # 冻结动量编码器

        self.apply(init_weights)

    @torch.no_grad()
    def _update_momentum_encoder(self, momentum):
        """动量更新动量编码器的参数"""
        for param_q, param_k in zip(self.online_encoder.parameters(), self.momentum_encoder.parameters()):
            param_k.data = param_k.data * momentum + param_q.data * (1. - momentum)

    def forward(self, graph_seq, return_all=False):
        """
        前向传播
        graph_seq: 列表，每个元素是 (t, data) 或直接是 data 列表（已按时间排序）
        返回：
            pred: 可信度预测 [batch_size] 或 [1] 如果单个样本
            如果 return_all=True，还返回 (graph_embs_seq, final_emb) 用于对比学习
        """
        # 提取所有时间切片的图数据（已排序）
        if isinstance(graph_seq[0], tuple):
            data_list = [g for _, g in graph_seq if g is not None]
        else:
            data_list = [g for g in graph_seq if g is not None]

        if len(data_list) == 0:
            # 没有有效切片，返回默认值（通常不会发生）
            dummy = torch.zeros(1, device=self.cfg.device)
            if return_all:
                return dummy, (None, None)
            return dummy

        # 使用在线编码器编码每个切片
        node_embs_list = []
        graph_embs_list = []
        for data in data_list:
            node_emb, graph_emb = self.online_encoder(data)
            node_embs_list.append(node_emb)
            graph_embs_list.append(graph_emb)

        # 堆叠图表示序列 [seq_len, hidden_dim]
        seq_embs = torch.stack(graph_embs_list, dim=0)  # [seq_len, hidden_dim]
        # 时序聚合
        final_emb = self.temporal_agg(seq_embs)  # [hidden_dim]
        # 预测
        pred = self.predictor(final_emb)  # [1]

        if return_all:
            return pred, (seq_embs, final_emb)
        return pred

    def encode_momentum(self, graph_seq):
        """使用动量编码器编码图序列，返回图表示序列（用于对比学习）"""
        data_list = [g for _, g in graph_seq if g is not None] if isinstance(graph_seq[0], tuple) else [g for g in
                                                                                                        graph_seq if
                                                                                                        g is not None]
        if len(data_list) == 0:
            return None
        graph_embs = []
        for data in data_list:
            _, graph_emb = self.momentum_encoder(data)
            graph_embs.append(graph_emb)
        return torch.stack(graph_embs, dim=0)  # [seq_len, hidden_dim]

    @torch.no_grad()
    def get_graph_embeddings(self, graph_seq, use_momentum=False):
        """获取图表示序列（用于评估或可视化）"""
        encoder = self.momentum_encoder if use_momentum else self.online_encoder
        data_list = [g for _, g in graph_seq if g is not None] if isinstance(graph_seq[0], tuple) else [g for g in
                                                                                                        graph_seq if
                                                                                                        g is not None]
        if len(data_list) == 0:
            return None
        graph_embs = []
        for data in data_list:
            _, graph_emb = encoder(data)
            graph_embs.append(graph_emb)
        return torch.stack(graph_embs, dim=0)  # [seq_len, hidden_dim]

    def update_momentum(self, momentum):
        """外部调用，更新动量编码器"""
        self._update_momentum_encoder(momentum)


if __name__ == '__main__':
    # 简单测试
    from config import Config

    cfg = Config()
    model = DyKGCL(cfg)
    print(model)
    # 模拟输入：两个图切片，每个有10个节点，特征维度832
    from torch_geometric.data import Data

    data1 = Data(x=torch.randn(10, sum(cfg.node_feat_dim.values())), edge_index=torch.randint(0, 10, (2, 20)))
    data2 = Data(x=torch.randn(8, sum(cfg.node_feat_dim.values())), edge_index=torch.randint(0, 8, (2, 15)))
    graph_seq = [(0, data1), (1, data2)]
    pred, (seq_embs, final_emb) = model(graph_seq, return_all=True)
    print(f"Prediction: {pred.item():.4f}")
    print(f"Seq embs shape: {seq_embs.shape}")
    print(f"Final emb shape: {final_emb.shape}")

    # 测试动量编码器
    mom_embs = model.get_graph_embeddings(graph_seq, use_momentum=True)
    print(f"Momentum embs shape: {mom_embs.shape}")