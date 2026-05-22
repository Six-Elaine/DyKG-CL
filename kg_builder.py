# kg_builder.py
# 动态知识图谱构建模块：实体识别、关系抽取、特征初始化

import os
import torch
import numpy as np
import jieba.posseg as pseg
from collections import defaultdict, Counter
from transformers import BertTokenizer, BertModel
from torch_geometric.data import Data
from tqdm import tqdm
import pickle
import hashlib


class EntityRecognizer:
    """实体识别器：从文本中抽取命名实体、话题词和观点词"""

    def __init__(self, use_ner=True):
        self.use_ner = use_ner
        # 简单的中文命名实体识别规则（可通过LAC等工具替换）
        self.ner_tags = ['nr', 'ns', 'nt']  # 人名、地名、机构名（jieba词性标注）
        # 停用词
        self.stopwords = set()
        stopwords_file = os.path.join(os.path.dirname(__file__), 'stopwords.txt')
        if os.path.exists(stopwords_file):
            with open(stopwords_file, 'r', encoding='utf-8') as f:
                self.stopwords = set([line.strip() for line in f])

    def extract_entities(self, text, text_type='info'):
        """
        从文本中抽取实体
        返回实体列表，每个实体为字典：{'text': str, 'type': str, 'positions': [(start,end)]}
        """
        entities = []
        words = pseg.cut(text)
        for word, flag in words:
            if len(word) < 2:  # 忽略单字词
                continue
            if flag in self.ner_tags and self.use_ner:
                entities.append({
                    'text': word,
                    'type': 'named_entity',
                    'flag': flag
                })
            elif word not in self.stopwords and (flag.startswith('n') or flag.startswith('v')):
                # 名词或动词作为候选话题词
                entities.append({
                    'text': word,
                    'type': 'topic',
                    'flag': flag
                })
        # 去重（保留第一个出现的位置）
        unique = []
        seen = set()
        for e in entities:
            key = (e['text'], e['type'])
            if key not in seen:
                seen.add(key)
                unique.append(e)
        return unique

    def extract_opinion(self, text):
        """从评论中提取观点（简化：直接返回文本作为观点，后续可加入情感分析）"""
        # 这里简单将整个评论视为一个观点实体，情感分析可在特征编码时加入
        return [{'text': text, 'type': 'opinion'}]


class FeatureEncoder:
    """特征编码器：为不同类型节点生成初始特征向量"""

    def __init__(self, cfg, device='cpu'):
        self.cfg = cfg
        self.device = device
        # 加载预训练BERT模型（中文）
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        self.bert = BertModel.from_pretrained('bert-base-chinese').to(self.device)
        self.bert.eval()
        # 用户特征缓存（避免重复编码）
        self.user_cache = {}
        # 文本缓存
        self.text_cache = {}

    @torch.no_grad()
    def encode_text(self, text, max_length=128):
        """使用BERT编码文本，返回[CLS]向量"""
        if text in self.text_cache:
            return self.text_cache[text]
        inputs = self.tokenizer(text, return_tensors='pt', truncation=True,
                                max_length=max_length, padding='max_length').to(self.device)
        outputs = self.bert(**inputs)
        cls_vec = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()  # [768]
        self.text_cache[text] = cls_vec
        return cls_vec

    def encode_user(self, user_id, user_info=None):
        """
        编码用户特征
        如果user_info包含粉丝数等属性，可构造特征向量；否则使用用户ID的哈希作为随机初始化
        """
        if user_id in self.user_cache:
            return self.user_cache[user_id]
        # 简单使用用户ID的哈希作为64维特征
        hash_val = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % (2 ** 31)
        np.random.seed(hash_val)
        feat = np.random.randn(self.cfg.node_feat_dim['user']).astype(np.float32)
        # 归一化
        feat = feat / np.linalg.norm(feat)
        self.user_cache[user_id] = feat
        return feat

    def encode_event(self, event_text):
        """编码事件实体（复用文本编码）"""
        return self.encode_text(event_text, max_length=64)

    def encode_opinion(self, opinion_text):
        """编码观点实体（复用文本编码，可能加入情感特征）"""
        # 这里仅使用文本编码，可扩展情感维度
        text_feat = self.encode_text(opinion_text, max_length=64)
        # 简单情感得分（正负）可附加
        return text_feat

    def encode_info(self, info_text):
        """编码信息实体（微博原文）"""
        return self.encode_text(info_text, max_length=128)


class KGConstructor:
    """动态知识图谱构建器"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        self.recognizer = EntityRecognizer()
        self.encoder = FeatureEncoder(cfg, device=cfg.device)

        # 节点ID映射（每个样本独立）
        self.node_counter = None
        self.node_features = None
        self.node_types = None
        self.edges = None

        self.unified_dim = cfg.node_feat_unified_dim

    def reset(self):
        """重置当前样本的图谱构建状态"""
        self.node_counter = 0
        self.node_features = []  # 特征列表
        self.node_types = []  # 节点类型列表
        self.edges = defaultdict(list)  # 边类型 -> (src, dst)

    def add_node(self, node_type, feature):
        # feature: numpy array
        if len(feature) < self.unified_dim:
            padded = np.zeros(self.unified_dim, dtype=np.float32)
            padded[:len(feature)] = feature
            feature = padded
        elif len(feature) > self.unified_dim:
            feature = feature[:self.unified_dim]  # 截断（通常不会发生，因为统一维度是最大值）
        node_id = self.node_counter
        self.node_counter += 1
        self.node_features.append(feature)
        self.node_types.append(node_type)
        return node_id

    def add_edge(self, src, dst, rel_type):
        """添加边（有向）"""
        """添加边前检查节点ID是否有效"""
        if src >= self.node_counter or dst >= self.node_counter:
            print(f"警告：尝试添加无效边 ({src}->{dst})，当前节点数 {self.node_counter}")
            return  # 跳过无效边
        self.edges[rel_type].append((src, dst))

    def process_sample(self, sample):
        """
        处理单个样本，构建其动态图谱序列
        输入sample格式：{'id': str, 'label': int, 'slices': {slice_idx: [events]}}
        输出：列表，每个元素是(t, Data)，t为切片索引，Data为torch_geometric的Data对象
        """
        slices = sample['slices']
        sorted_slices = sorted(slices.items())  # [(slice_idx, events), ...]

        slice_graphs = []
        # 记录之前切片中出现的实体ID，用于跨片关联（实体演化）
        prev_entities = {}  # 实体键 -> 节点ID

        for slice_idx, events in sorted_slices:
            self.reset()
            # 当前切片新增的实体映射
            curr_entities = {}

            # 第一步：为所有事件创建实体节点
            for evt in events:
                if evt['type'] == 'original':
                    # 原文：创建信息实体、用户实体、事件实体（可选）
                    # 信息实体
                    info_text = evt['text']
                    info_feat = self.encoder.encode_info(info_text)
                    info_node = self.add_node('info', info_feat)
                    curr_entities[('info', evt['time'])] = info_node  # 用时间区分不同信息？但原文只有一个

                    # 用户实体
                    user_id = evt.get('user', '')  # 原文的user可能是字符串或对象
                    if isinstance(user_id, dict):
                        user_id = str(user_id.get('id', ''))
                    if user_id:
                        user_feat = self.encoder.encode_user(user_id)
                        user_node = self.add_node('user', user_feat)
                        curr_entities[('user', user_id)] = user_node
                        # 发布关系：用户 -> 信息
                        self.add_edge(user_node, info_node, 'publish')

                    # 从原文抽取事件实体
                    entities_in_text = self.recognizer.extract_entities(info_text, text_type='info')
                    for ent in entities_in_text:
                        # 实体去重（同一文本可能重复出现）
                        key = ('event', ent['text'])
                        if key in curr_entities:
                            event_node = curr_entities[key]
                        else:
                            event_feat = self.encoder.encode_event(ent['text'])
                            event_node = self.add_node('event', event_feat)
                            curr_entities[key] = event_node
                        # 提及关系：信息 -> 事件
                        self.add_edge(info_node, event_node, 'mention')

                elif evt['type'] == 'repost':
                    # 转发/评论：创建用户实体、观点实体（如果有文本）
                    user_id = evt['user']
                    if user_id:
                        # 用户实体
                        if ('user', user_id) in curr_entities:
                            user_node = curr_entities[('user', user_id)]
                        else:
                            user_feat = self.encoder.encode_user(user_id)
                            user_node = self.add_node('user', user_feat)
                            curr_entities[('user', user_id)] = user_node

                    # 评论文本（可能为空）
                    rep_text = evt.get('text', '').strip()
                    if rep_text:
                        # 观点实体
                        opinion_feat = self.encoder.encode_opinion(rep_text)
                        opinion_node = self.add_node('opinion', opinion_feat)
                        curr_entities[('opinion', rep_text)] = opinion_node  # 可能重复，暂不处理
                        # 评论关系：用户 -> 观点
                        if user_id:
                            self.add_edge(user_node, opinion_node, 'comment')

                        # 从观点文本中抽取事件实体（可选）
                        entities_in_opinion = self.recognizer.extract_entities(rep_text, text_type='opinion')
                        for ent in entities_in_opinion:
                            key = ('event', ent['text'])
                            if key in curr_entities:
                                event_node = curr_entities[key]
                            else:
                                event_feat = self.encoder.encode_event(ent['text'])
                                event_node = self.add_node('event', event_feat)
                                curr_entities[key] = event_node
                            # 观点提及事件
                            self.add_edge(opinion_node, event_node, 'mention')

                    # 转发关系（用户与原信息之间？）原信息节点在prev_entities中？
                    # 当前切片可能没有原信息节点，需要通过跨片关联找到
                    # 简化：这里不直接建立转发边，后续通过时间关联
                    pass

            # 第二步：建立实体间的共现关系（同一切片内共同出现）
            # 共现：在同一事件中同时出现的实体之间建立边
            # 我们可以在一个窗口内（如同一评论或原文）抽取的实体之间建立共现
            # 这里简化：将所有事件实体之间两两建立共现边（可能过多，需剪枝）
            event_nodes = [node_id for node_id, typ in enumerate(self.node_types) if typ == 'event']
            for i in range(len(event_nodes)):
                for j in range(i + 1, len(event_nodes)):
                    self.add_edge(event_nodes[i], event_nodes[j], 'co_occur')
                    self.add_edge(event_nodes[j], event_nodes[i], 'co_occur')  # 无向，可双向

            ''''# 第三步：建立跨切片演化关系（与前一切片相同的实体连接）     #
                if key in prev_entities:
                    prev_id = prev_entities[key]
                    self.add_edge(prev_id, node_id, 'temporal')  # 演化边
            # 更新prev_entities（合并当前切片）
            prev_entities.update(curr_entities)'''

            # 第四步：构建PyG Data对象
            if len(self.node_features) == 0:
                # 没有节点的情况（理论上不会发生）
                slice_graphs.append((slice_idx, None))
                continue

            x = torch.tensor(np.stack(self.node_features), dtype=torch.float)
            # 合并所有关系类型的边
            all_edges = []
            for rel_type, edges in self.edges.items():
                if edges:
                    src = [e[0] for e in edges]
                    dst = [e[1] for e in edges]
                    all_edges.append(torch.tensor([src, dst], dtype=torch.long))
            if all_edges:
                edge_index = torch.cat(all_edges, dim=1)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)

            # 节点类型（可选，可用于后续分析）
            node_type = torch.tensor(
                [self.node_types.index(t) if t in self.node_types else -1 for t in self.node_types], dtype=torch.long)

            data = Data(x=x, edge_index=edge_index, node_type=node_type)
            slice_graphs.append((slice_idx, data))

        return slice_graphs

    def build_all(self, processed_data, cache_path=None, force_rebuild=False):
        """
        为所有样本构建动态图谱
        返回列表，每个元素为 {'id': sample_id, 'label': label, 'graphs': [(t, Data)]}
        """
        if cache_path and os.path.exists(cache_path) and not force_rebuild:
            print(f"从缓存加载图谱: {cache_path}")
            with open(cache_path, 'rb') as f:
                return pickle.load(f)

        all_graphs = []
        for sample in tqdm(processed_data, desc="构建动态知识图谱"):
            try:
                graphs = self.process_sample(sample)
                all_graphs.append({
                    'id': sample['id'],
                    'label': sample['label'],
                    'graphs': graphs
                })
            except Exception as e:
                print(f"处理样本 {sample['id']} 时出错: {e}")
                continue

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump(all_graphs, f)
            print(f"图谱已缓存至: {cache_path}")

        return all_graphs

    def get_statistics(self, graph_data):
        """输出图谱统计信息"""
        num_samples = len(graph_data)
        num_graphs_total = sum(len(d['graphs']) for d in graph_data)
        num_nodes_total = 0
        num_edges_total = 0
        for d in graph_data:
            for t, g in d['graphs']:
                if g is not None:
                    num_nodes_total += g.num_nodes
                    num_edges_total += g.num_edges // 2  # 无向边计数
        avg_nodes_per_slice = num_nodes_total / num_graphs_total if num_graphs_total else 0
        avg_edges_per_slice = num_edges_total / num_graphs_total if num_graphs_total else 0

        print("=" * 50)
        print("动态知识图谱统计:")
        print(f"样本数: {num_samples}")
        print(f"总图切片数: {num_graphs_total}")
        print(f"总节点数: {num_nodes_total}")
        print(f"总边数: {num_edges_total}")
        print(f"平均每切片节点数: {avg_nodes_per_slice:.2f}")
        print(f"平均每切片边数: {avg_edges_per_slice:.2f}")
        print("=" * 50)


if __name__ == '__main__':
    # 测试代码
    from config import Config
    from data_loader import CEDDataset

    cfg = Config()
    # 加载数据
    dataset = CEDDataset(cfg)
    data = dataset.prepare_data(force_reload=False)
    dataset.get_statistics(data)

    # 构建图谱
    builder = KGConstructor(cfg)
    cache_path = os.path.join(cfg.processed_data_path, 'kg_cache.pkl')
    graphs = builder.build_all(data, cache_path=cache_path, force_rebuild=True)
    builder.get_statistics(graphs)