# contrastive.py
# 对比学习模块：包含图增强、时序对比损失、图结构对比损失及负样本队列管理

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data
import copy


def graph_dropout(data, drop_rate=0.1):
    """
    图节点/特征丢弃增强
    随机将一部分节点的特征置零
    """
    if drop_rate <= 0:
        return data
    x = data.x.clone()
    mask = torch.rand(x.size(0), device=x.device) > drop_rate
    x = x * mask.unsqueeze(-1).float()
    return Data(x=x, edge_index=data.edge_index.clone())


def edge_perturb(data, perturb_rate=0.05):
    """
    边扰动增强：随机添加或删除一部分边
    这里简单实现随机删除部分边，并随机添加一些噪声边（可选）
    """
    if perturb_rate <= 0:
        return data
    edge_index = data.edge_index.clone()
    num_edges = edge_index.size(1)
    # 随机删除边
    keep_mask = torch.rand(num_edges, device=edge_index.device) > perturb_rate
    edge_index = edge_index[:, keep_mask]
    # 可选：随机添加一些边（这里省略，以免引入过多噪声）
    return Data(x=data.x.clone(), edge_index=edge_index)


def get_augmented_view(data, aug_type, **kwargs):
    """根据增强类型返回增强后的图"""
    if aug_type == 'dropout':
        return graph_dropout(data, kwargs.get('drop_rate', 0.1))
    elif aug_type == 'edge_perturb':
        return edge_perturb(data, kwargs.get('perturb_rate', 0.05))
    else:
        return data  # 不增强


class ContrastiveLearner(nn.Module):
    """
    对比学习核心类：管理负样本队列，计算时序对比损失和图结构对比损失
    期望外部传入在线编码器和动量编码器（可从 DyKGCL 模型中获取）
    """

    def __init__(self, cfg, online_encoder, momentum_encoder):
        super().__init__()
        self.cfg = cfg
        self.online_encoder = online_encoder
        self.momentum_encoder = momentum_encoder

        # 负样本队列参数
        self.K = cfg.neg_sample_size  # 队列大小
        self.feat_dim = cfg.gnn_out_dim  # 图表示维度
        self.device = cfg.device
        self.tau = cfg.contrastive_tau  # 温度系数

        # 初始化队列（全零），以及队列指针
        self.register_buffer("queue", torch.zeros(self.feat_dim, self.K))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        # 图增强配置
        self.augment_list = cfg.graph_augment  # 列表，如 ['dropout', 'edge_perturb']

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """
        将一批新 keys（来自动量编码器的图表示）加入队列，移除最老的
        keys: [batch_size, feat_dim]
        """
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        # 替换队列中从 ptr 开始的 batch_size 个元素
        if ptr + batch_size <= self.K:
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            # 分两段替换
            remainder = self.K - ptr
            self.queue[:, ptr:] = keys[:remainder].T
            self.queue[:, :batch_size - remainder] = keys[remainder:].T
        # 移动指针（循环）
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

    def compute_temporal_loss(self, batch_seq_embs):
        """
        计算时序对比损失
        输入: batch_seq_embs 是一个列表，每个元素对应一个样本的图表示序列 [seq_len, feat_dim]
        对于每个样本，随机选取两个不同时间步的表示作为正样本对 (q, k+)
        负样本从队列中采样（使用动量编码器产生的历史表示）
        返回: 时序对比损失值
        """
        total_loss = 0.0
        num_pairs = 0

        for seq_embs in batch_seq_embs:
            if seq_embs is None or len(seq_embs) < 2:
                continue
            seq_len = seq_embs.size(0)
            # 随机选择两个不同时间步
            idx1, idx2 = np.random.choice(seq_len, 2, replace=False)
            q = seq_embs[idx1]  # [feat_dim]
            k_pos = seq_embs[idx2]

            # 正样本对的相似度
            l_pos = torch.einsum('d,d->', q, k_pos).unsqueeze(0)  # [1]

            # 从队列中取出所有负样本（作为 k_neg）
            queue = self.queue.T.clone().detach()  # [K, feat_dim]
            # 计算与所有负样本的相似度
            l_neg = torch.einsum('d, kd->k', q, queue)  # [K]

            # 拼接正负样本 logits
            logits = torch.cat([l_pos, l_neg], dim=0).unsqueeze(0)  # [1, K+1]
            # 正样本的类别索引为 0
            labels = torch.zeros(1, dtype=torch.long, device=q.device)  # [1]

            loss = F.cross_entropy(logits, labels)
            total_loss += loss
            num_pairs += 1

        if num_pairs == 0:
            return torch.tensor(0.0, device=self.device)
        return total_loss / num_pairs

    def compute_graph_loss(self, data_list):
        """
        计算图结构对比损失
        输入: data_list 是一个列表，每个元素是 (t, data) 或直接 data
        对每个图切片，生成两个增强视图，用在线编码器得到表示作为正样本对
        负样本从队列中采样
        返回: 图结构对比损失值
        """
        total_loss = 0.0
        num_pairs = 0

        # 提取所有 data 对象（忽略时间戳）
        datas = []
        for item in data_list:
            if isinstance(item, tuple):
                _, d = item
                if d is not None:
                    datas.append(d)
            else:
                if item is not None:
                    datas.append(item)

        for data in datas:
            # 随机选择两种增强（或依次使用列表中的增强）
            if len(self.augment_list) >= 2:
                # 随机选两种不同的增强
                augs = np.random.choice(self.augment_list, 2, replace=False)
                data1 = get_augmented_view(data, augs[0], drop_rate=0.1, perturb_rate=0.05)
                data2 = get_augmented_view(data, augs[1], drop_rate=0.1, perturb_rate=0.05)
            elif len(self.augment_list) == 1:
                # 只用一种增强，但两次独立随机
                data1 = get_augmented_view(data, self.augment_list[0], drop_rate=0.1, perturb_rate=0.05)
                data2 = get_augmented_view(data, self.augment_list[0], drop_rate=0.1, perturb_rate=0.05)
            else:
                # 无增强，使用原始图
                data1 = data2 = data

            # 用在线编码器得到图表示
            _, q1 = self.online_encoder(data1)  # [feat_dim]
            _, q2 = self.online_encoder(data2)  # [feat_dim]

            # 正样本相似度
            l_pos = torch.einsum('d,d->', q1, q2).unsqueeze(0)  # [1]

            # 负样本来自队列（用 q1 作为 query）
            queue = self.queue.T.clone().detach()  # [K, feat_dim]
            l_neg = torch.einsum('d, kd->k', q1, queue)  # [K]

            logits = torch.cat([l_pos, l_neg], dim=0).unsqueeze(0)  # [1, K+1]
            labels = torch.zeros(1, dtype=torch.long, device=q1.device)  # [1]

            loss = F.cross_entropy(logits, labels)
            total_loss += loss
            num_pairs += 1

        if num_pairs == 0:
            return torch.tensor(0.0, device=self.device)
        return total_loss / num_pairs

    def forward(self, batch_samples, update_queue=True):
        """
        前向计算对比学习总损失
        batch_samples: 列表，每个元素是一个样本的图谱数据（即来自 kg_builder 的样本结构，包含 'graphs' 字段）
                      每个样本的 'graphs' 是一个列表 [(t, Data), ...]
        如果 update_queue 为 True，则将当前批次中所有图切片的动量表示加入队列
        返回: 总对比损失 (加权和)
        """
        # 提取所有样本的图表示序列（用于时序对比）
        seq_embs_list = []
        # 提取所有图切片（用于图结构对比和队列更新）
        all_graphs = []  # 所有图切片（原始图，用于图结构对比）
        all_mom_embs = []  # 所有图切片的动量表示（用于加入队列）

        for sample in batch_samples:
            graphs = sample['graphs']  # [(t, Data), ...]
            if not graphs:
                continue
            # 获取在线编码器的图表示序列（用于时序对比）
            seq_embs = []
            for t, data in graphs:
                if data is not None:
                    _, graph_emb = self.online_encoder(data)
                    seq_embs.append(graph_emb)
                    all_graphs.append((t, data))  # 保存原始图
            if len(seq_embs) >= 2:
                seq_embs_list.append(torch.stack(seq_embs, dim=0))
            else:
                seq_embs_list.append(None)

            # 获取动量编码器的图表示（用于队列更新）
            if update_queue:
                for t, data in graphs:
                    if data is not None:
                        with torch.no_grad():
                            _, mom_emb = self.momentum_encoder(data)
                            all_mom_embs.append(mom_emb)

        # 计算时序对比损失
        temp_loss = self.compute_temporal_loss(seq_embs_list)

        # 计算图结构对比损失
        graph_loss = self.compute_graph_loss(all_graphs)

        # 更新队列
        if update_queue and len(all_mom_embs) > 0:
            mom_embs_tensor = torch.stack(all_mom_embs, dim=0)  # [N, feat_dim]
            self._dequeue_and_enqueue(mom_embs_tensor)

        # 加权联合损失
        total_loss = self.cfg.lambda_temp * temp_loss + self.cfg.lambda_graph * graph_loss
        return total_loss, temp_loss, graph_loss


if __name__ == '__main__':
    # 简单测试
    from config import Config
    from gnn_model import DyKGCL
    from torch_geometric.data import Data

    cfg = Config()
    model = DyKGCL(cfg)
    learner = ContrastiveLearner(cfg, model.online_encoder, model.momentum_encoder)

    # 模拟两个样本，每个有两个图切片
    data1_t0 = Data(x=torch.randn(5, sum(cfg.node_feat_dim.values())), edge_index=torch.randint(0, 5, (2, 8)))
    data1_t1 = Data(x=torch.randn(5, sum(cfg.node_feat_dim.values())), edge_index=torch.randint(0, 5, (2, 6)))
    data2_t0 = Data(x=torch.randn(3, sum(cfg.node_feat_dim.values())), edge_index=torch.randint(0, 3, (2, 4)))
    data2_t1 = Data(x=torch.randn(3, sum(cfg.node_feat_dim.values())), edge_index=torch.randint(0, 3, (2, 5)))

    batch_samples = [
        {'graphs': [(0, data1_t0), (1, data1_t1)]},
        {'graphs': [(0, data2_t0), (1, data2_t1)]},
    ]

    total_loss, temp_loss, graph_loss = learner(batch_samples, update_queue=True)
    print(
        f"Total loss: {total_loss.item():.4f}, Temp loss: {temp_loss.item():.4f}, Graph loss: {graph_loss.item():.4f}")