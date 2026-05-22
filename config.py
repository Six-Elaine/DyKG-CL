# config.py
# 融合动态知识图谱与对比学习的在线社区信息可信度评估模型 (DyKG-CL)
# 专为CED_Dataset设计的配置文件

import os
import torch


class Config:
    """针对CED_Dataset的模型训练与评估配置"""

    def __init__(self):
        # ==================== 通用配置 ====================
        self.seed = 42
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_workers = 4
        self.print_freq = 50

        # ==================== 数据配置 (CED_Dataset专用) ====================
        self.dataset_name = 'ced'  # 固定为CED
        self.data_root = './data'  # 数据存放根目录
        self.raw_data_path = os.path.join(self.data_root, 'CED_Dataset')  # CED数据集根目录

        # CED子文件夹名称（必须与解压后的文件夹名一致）
        self.original_microblog_dir = 'original-microblog'  # 微博原文文件夹
        self.non_rumor_repost_dir = 'non-rumor-repost'  # 非谣言转发/评论文件夹
        self.rumor_repost_dir = 'rumor-repost'  # 谣言转发/评论文件夹

        # 数据预处理缓存路径（解析后存放，避免重复处理）
        self.processed_data_path = os.path.join(self.data_root, 'processed_ced')

        # 时间切片参数
        self.time_slice_interval = 4  # 时间切片粒度（小时），可根据数据分布调整
        self.max_time_slices = 24  # 最大时间切片数，超过则截断
        self.min_sequence_length = 2  # 有效信息所需的最少时间切片数（过滤过短样本）

        # 实体识别与关系抽取相关
        self.use_external_kb = True  # 是否使用外部知识库增强（如CN-DBpedia）
        self.max_entity_num = 100  # 每时间切片最多保留的实体数（剪枝）
        self.relation_types = ['publish', 'mention', 'comment', 'retweet', 'co_occur']  # CED中主要有这些关系

        # ==================== 模型配置 ====================
        # 图神经网络编码器
        self.gnn_type = 'gat'  # 'gcn' 或 'gat'
        self.gnn_layers = 2
        self.gnn_hidden_dim = 64
        self.gnn_out_dim = 32
        self.gat_heads = 4
        self.gat_concat = True
        self.dropout = 0.3

        # 节点特征维度（根据实际编码方式设定）
        self.node_feat_dim = {
            'info': 768,  # BERT编码微博原文
            'user': 64,  # 用户属性特征（粉丝数、发文数等，可从原始数据中提取）
            'event': 768,  # 事件描述（如话题词）编码，可选
            'opinion': 128  # 评论观点特征（情感+语义）
        }

        # 统一节点特征维度（取所有类型维度的最大值）
        self.node_feat_unified_dim = max(self.node_feat_dim.values())

        # 时序聚合模块
        self.temporal_agg = 'multihead_attn'  # 'mean', 'max', 'multihead_attn'
        self.temporal_attn_heads = 4
        self.temporal_attn_dropout = 0.2

        # 可信度预测MLP
        self.predictor_hidden_dims = [64, 32]
        self.predictor_dropout = 0.3

        # ==================== 对比学习配置 ====================
        self.contrastive_tau = 0.07
        self.lambda_temp = 0.6  # 时序对比损失权重
        self.lambda_graph = 0.4  # 图结构对比损失权重
        self.pos_temporal_gap = 1  # 时序正样本的时间间隔（相隔几个切片）
        self.neg_sample_size = 64  # 负样本队列大小
        self.momentum = 0.999  # 动量编码器更新系数
        self.graph_augment = ['dropout', 'edge_perturb']  # 图增强策略

        # ==================== 训练配置 ====================
        # 第一阶段：自监督对比预训练
        self.pretrain_epochs = 50
        self.pretrain_batch_size = 8
        self.pretrain_lr = 2e-4
        self.pretrain_wd = 1e-5
        self.pretrain_early_stop_patience = 10

        # 第二阶段：有监督微调
        self.finetune_epochs = 20
        self.finetune_batch_size = 8
        self.finetune_lr = 5e-5
        self.finetune_wd = 1e-5
        self.finetune_early_stop_patience = 5
        self.labeled_ratio = 1.0  # 用于少样本实验

        # 优化器与学习率调度
        self.optimizer = 'Adam'
        self.lr_scheduler = 'cosine'  # 'step', 'cosine', None
        self.lr_step_size = 10

        # ==================== 评估配置 ====================
        self.eval_metrics = ['accuracy', 'precision', 'recall', 'f1']
        self.early_time_windows = [2, 6, 12, 24]  # 早期检测时间窗口（小时）
        self.fewshot_ratios = [0.1, 0.3, 0.5, 1.0]  # 少样本实验的标注比例
        self.case_study_ids = []  # 案例研究样本ID（可在实验时指定）

        # ==================== 日志与保存配置 ====================
        self.log_dir = './logs_ced'
        self.checkpoint_dir = './checkpoints_ced'
        self.save_best = True
        self.save_freq = 5

    def update(self, **kwargs):
        """通过关键字参数更新配置"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise KeyError(f"Config has no attribute '{key}'")

    def __repr__(self):
        lines = ["Configurations for CED_Dataset:"]
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                lines.append(f"  {key}: {value}")
        return '\n'.join(lines)


if __name__ == '__main__':
    cfg = Config()
    print(cfg)