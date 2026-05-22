# evaluator.py
# 评估模块：在测试集上全面评估模型性能，包括准确率、精确率、召回率、F1、
# 早期检测能力、少样本实验对比、案例研究可视化、ROC/PR曲线等

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, auc, precision_recall_curve,
                             confusion_matrix, ConfusionMatrixDisplay)
from torch.utils.data import DataLoader, Dataset
import logging
from tqdm import tqdm
import pickle
from datetime import datetime

# 复用之前定义的数据集类
from trainer import GraphSequenceDataset, collate_fn

class Evaluator:
    def __init__(self, cfg, model, graph_data, test_indices, device):
        """
        cfg: 配置对象
        model: 训练好的 DyKGCL 模型
        graph_data: 完整图谱数据列表（每个元素包含 id, label, graphs）
        test_indices: 测试集在 graph_data 中的索引列表
        device: 设备
        """
        self.cfg = cfg
        self.model = model.to(device)
        self.graph_data = graph_data
        self.test_indices = test_indices
        self.device = device
        self.model.eval()

        # 构建测试集
        self.test_data = [graph_data[i] for i in test_indices]
        self.test_dataset = GraphSequenceDataset(self.test_data)
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=cfg.finetune_batch_size,  # 使用微调批次大小
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=cfg.num_workers
        )

        # 日志
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            ch.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)
        # 文件日志（可选）
        log_dir = cfg.log_dir
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, 'evaluate.log'), encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

    def predict_all(self, data_loader=None):
        """对给定数据加载器中的所有样本进行预测，返回预测概率和真实标签"""
        if data_loader is None:
            data_loader = self.test_loader
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch_samples in data_loader:
                # 移动数据到设备
                batch_samples_cpu = batch_samples
                batch_samples = []
                for samp in batch_samples_cpu:
                    new_samp = {'id': samp['id'], 'label': samp['label'], 'graphs': []}
                    for t, data in samp['graphs']:
                        if data is not None:
                            data = data.to(self.device)
                        new_samp['graphs'].append((t, data))
                    batch_samples.append(new_samp)

                for samp in batch_samples:
                    label = samp['label']
                    pred = self.model(samp['graphs']).item()
                    all_preds.append(pred)
                    all_labels.append(label)
        return np.array(all_preds), np.array(all_labels)

    def compute_metrics(self, y_true, y_pred_probs, threshold=0.5):
        """计算准确率、精确率、召回率、F1"""
        y_pred = (y_pred_probs > threshold).astype(int)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}

    def evaluate(self):
        """在测试集上评估，打印并返回指标"""
        self.logger.info("Evaluating on test set...")
        y_pred_probs, y_true = self.predict_all()
        metrics = self.compute_metrics(y_true, y_pred_probs)
        self.logger.info(f"Test set metrics: Acc={metrics['accuracy']:.4f}, "
                         f"Prec={metrics['precision']:.4f}, Rec={metrics['recall']:.4f}, "
                         f"F1={metrics['f1']:.4f}")
        return metrics, y_true, y_pred_probs

    def early_detection(self, time_windows):
        """
        早期检测能力评估
        time_windows: 列表，每个元素为时间窗口大小（小时）
        对于每个时间窗口，只使用前 k 个时间切片（根据时间窗口计算）进行预测
        注意：每个样本的时间切片对应实际时间，需要根据切片起始时间判断
        简化：假设时间切片按顺序均匀分布，窗口大小对应切片个数
        更精确的做法需要根据每个切片的实际时间戳，这里简化处理
        """
        self.logger.info("Performing early detection analysis...")
        results = {}
        for win in time_windows:
            # 计算对应的时间切片数（假设每个切片 interval 小时）
            slice_limit = max(1, int(win / self.cfg.time_slice_interval))
            preds_early = []
            labels_early = []
            with torch.no_grad():
                for sample in tqdm(self.test_data, desc=f"Early detection win={win}h"):
                    graphs = sample['graphs']
                    # 只取前 slice_limit 个切片
                    early_graphs = graphs[:slice_limit]
                    if not early_graphs:
                        continue
                    # 移动数据
                    early_graphs_moved = []
                    for t, data in early_graphs:
                        if data is not None:
                            data = data.to(self.device)
                        early_graphs_moved.append((t, data))
                    pred = self.model(early_graphs_moved).item()
                    preds_early.append(pred)
                    labels_early.append(sample['label'])
            y_pred_probs = np.array(preds_early)
            y_true = np.array(labels_early)
            metrics = self.compute_metrics(y_true, y_pred_probs)
            results[win] = metrics
            self.logger.info(f"Window {win}h: Acc={metrics['accuracy']:.4f}, "
                             f"Prec={metrics['precision']:.4f}, Rec={metrics['recall']:.4f}, "
                             f"F1={metrics['f1']:.4f}")
        return results

    def case_study(self, sample_ids, save_dir='case_studies'):
        """
        对指定ID的样本进行案例研究，可视化可信度演化轨迹，并输出关键实体
        sample_ids: 列表，样本ID
        """
        os.makedirs(save_dir, exist_ok=True)
        self.model.eval()
        # 建立ID到样本的映射
        id_to_sample = {s['id']: s for s in self.graph_data}
        for sid in sample_ids:
            if sid not in id_to_sample:
                self.logger.warning(f"Sample ID {sid} not found.")
                continue
            sample = id_to_sample[sid]
            graphs = sample['graphs']
            # 获取每个时间切片的预测和注意力权重（需要从模型中提取）
            slice_probs = []
            times = []
            with torch.no_grad():
                for t, data in graphs:
                    if data is None:
                        continue
                    data = data.to(self.device)
                    # 获取图表示（用于注意力可视化？这里仅预测概率）
                    pred = self.model([(t, data)]).item()  # 只用当前切片预测
                    slice_probs.append(pred)
                    times.append(t * self.cfg.time_slice_interval)  # 假设切片索引乘以间隔得到小时

            # 绘制演化曲线
            plt.figure(figsize=(10, 5))
            plt.plot(times, slice_probs, marker='o', linestyle='-', color='b')
            plt.axhline(y=0.5, color='r', linestyle='--', label='Threshold')
            plt.xlabel('Time (hours)')
            plt.ylabel('Credibility Score')
            plt.title(f'Credibility Evolution for Sample {sid} (Label: {sample["label"]})')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(save_dir, f'case_{sid}.png'), dpi=150)
            plt.close()

            # 输出关键实体（如果需要从注意力权重提取，需要修改模型）
            # 简单打印文本内容的前50个字符
            # 获取原文文本（第一个切片通常是原文）
            first_data = graphs[0][1] if graphs[0][1] is not None else None
            if first_data is not None and hasattr(first_data, 'text'):  # 注意 Data 对象没有 text，需要从原始数据获取
                # 由于 Data 中未保存原始文本，这里无法直接获取
                self.logger.info(f"Sample {sid} original text not available in graph data.")
            else:
                self.logger.info(f"Sample {sid} graph data available.")

            self.logger.info(f"Case study for {sid} saved to {save_dir}")

    def plot_roc_pr(self, y_true, y_scores, save_path='roc_pr_curves.png'):
        """绘制ROC和PR曲线并保存"""
        # ROC
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        # PR
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        # ROC
        ax1.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('Receiver Operating Characteristic')
        ax1.legend(loc="lower right")
        # PR
        ax2.plot(recall, precision, color='green', lw=2, label=f'PR curve (AUC = {pr_auc:.2f})')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curve')
        ax2.legend(loc="upper right")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        self.logger.info(f"ROC/PR curves saved to {save_path}")

    def confusion_matrix(self, y_true, y_pred_probs, threshold=0.5, save_path='confusion_matrix.png'):
        """绘制混淆矩阵"""
        y_pred = (y_pred_probs > threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Non-rumor', 'Rumor'])
        disp.plot(cmap='Blues')
        plt.title('Confusion Matrix')
        plt.savefig(save_path, dpi=150)
        self.logger.info(f"Confusion matrix saved to {save_path}")


if __name__ == '__main__':
    # 测试评估流程
    from config import Config
    from gnn_model import DyKGCL
    from kg_builder import KGConstructor
    from data_loader import CEDDataset
    import random

    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载数据（如果已缓存）
    dataset = CEDDataset(cfg)
    processed_data = dataset.prepare_data(force_reload=False)
    builder = KGConstructor(cfg)
    cache_path = os.path.join(cfg.processed_data_path, 'kg_cache.pkl')
    graph_data = builder.build_all(processed_data, cache_path=cache_path, force_rebuild=False)

    # 随机划分训练/验证/测试 (70/15/15)
    n = len(graph_data)
    indices = list(range(n))
    random.seed(42)
    random.shuffle(indices)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    # 加载训练好的模型（假设存在）
    model = DyKGCL(cfg).to(device)
    checkpoint_path = os.path.join(cfg.checkpoint_dir, 'finetune_best.pt')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {checkpoint_path}")
    else:
        print("No trained model found, using randomly initialized model.")

    evaluator = Evaluator(cfg, model, graph_data, test_indices, device)

    # 全面评估
    metrics, y_true, y_scores = evaluator.evaluate()
    evaluator.plot_roc_pr(y_true, y_scores, save_path='test_roc_pr.png')
    evaluator.confusion_matrix(y_true, y_scores, save_path='test_cm.png')

    # 早期检测
    time_windows = [2, 6, 12, 24]
    early_results = evaluator.early_detection(time_windows)

    # 案例研究（选取前两个测试样本）
    case_ids = [evaluator.test_data[i]['id'] for i in range(min(2, len(evaluator.test_data)))]
    evaluator.case_study(case_ids)