# trainer.py
# 训练器：实现两阶段训练（自监督对比预训练 + 有监督微调），包含验证、早停、模型保存等
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, Dataset
import copy
import time
import logging


# 自定义数据集类，用于微调阶段
class GraphSequenceDataset(Dataset):
    """将图谱数据封装为PyTorch Dataset，每个样本包含graphs列表和标签"""

    def __init__(self, graph_data):
        self.samples = graph_data  # 每个元素: {'id': id, 'label': label, 'graphs': [(t, Data), ...]}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    """自定义batch组织，直接返回样本列表（因为每个样本的graphs大小不同，无法堆叠）"""
    return batch


class Trainer:
    def __init__(self, cfg, model, contrastive_learner, graph_data, device,train_indices, val_indices):
        self.cfg = cfg
        self.model = model.to(device)
        self.contrastive_learner = contrastive_learner.to(device) if contrastive_learner is not None else None
        self.graph_data = graph_data
        self.device = device

        # 划分训练/验证集
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.train_data = [graph_data[i] for i in train_indices]
        self.val_data = [graph_data[i] for i in val_indices]

        # 创建数据加载器
        self.train_dataset = GraphSequenceDataset(self.train_data)
        self.val_dataset = GraphSequenceDataset(self.val_data)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.finetune_batch_size,  # 微调批次大小，预训练阶段也会用到这个loader，但会忽略标签
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=cfg.num_workers
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=cfg.finetune_batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=cfg.num_workers
        )

        # 优化器
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg.finetune_lr,
            weight_decay=cfg.finetune_wd
        )
        # 学习率调度器（可选）
        if cfg.lr_scheduler == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.finetune_epochs
            )
        elif cfg.lr_scheduler == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=cfg.lr_step_size
            )
        else:
            self.scheduler = None

        # 早停相关
        self.best_val_f1 = 0.0
        self.early_stop_counter = 0
        self.early_stop_patience = cfg.finetune_early_stop_patience
        self.best_model_state = None

        # 日志
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            ch.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)
        # 文件日志
        log_dir = cfg.log_dir
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, 'train.log'), encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

    def pretrain_epoch(self, epoch):
        """执行一个对比预训练epoch"""
        self.model.train()
        total_loss = 0.0
        total_temp_loss = 0.0
        total_graph_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Pretrain Epoch {epoch}')
        for batch_samples in pbar:
            # batch_samples 是样本列表，每个样本包含 'graphs'
            # 将样本中的图数据移到设备（图数据的x, edge_index需要移动）
            # 注意：Data对象不能直接 .to(device)，需要递归处理
            batch_samples_cpu = batch_samples
            batch_samples = []
            for samp in batch_samples_cpu:
                new_samp = {'id': samp['id'], 'label': samp['label'], 'graphs': []}
                for t, data in samp['graphs']:
                    if data is not None:
                        data = data.to(self.device)
                    new_samp['graphs'].append((t, data))
                batch_samples.append(new_samp)

            # 对比学习前向
            loss, temp_loss, graph_loss = self.contrastive_learner(batch_samples, update_queue=True)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # 更新动量编码器
            self.model.update_momentum(self.cfg.momentum)

            total_loss += loss.item()
            total_temp_loss += temp_loss.item()
            total_graph_loss += graph_loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': loss.item(), 'temp': temp_loss.item(), 'graph': graph_loss.item()})

        avg_loss = total_loss / num_batches
        avg_temp = total_temp_loss / num_batches
        avg_graph = total_graph_loss / num_batches
        self.logger.info(f'Pretrain Epoch {epoch} - Loss: {avg_loss:.4f}, Temp: {avg_temp:.4f}, Graph: {avg_graph:.4f}')
        return avg_loss

    def pretrain(self):
        """执行对比预训练全过程"""
        self.logger.info("Starting contrastive pre-training...")
        # 预训练优化器（使用预训练学习率）
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.pretrain_lr,
            weight_decay=self.cfg.pretrain_wd
        )
        best_pretrain_loss = float('inf')
        early_stop_counter = 0

        for epoch in range(1, self.cfg.pretrain_epochs + 1):
            train_loss = self.pretrain_epoch(epoch)
            # 早停判断（基于训练损失？一般预训练也用验证集，但这里简单用训练损失下降判断）
            if train_loss < best_pretrain_loss:
                best_pretrain_loss = train_loss
                early_stop_counter = 0
                # 保存预训练模型
                self.save_checkpoint('pretrain_best.pt')
            else:
                early_stop_counter += 1
                if early_stop_counter >= self.cfg.pretrain_early_stop_patience:
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break

        # 加载最佳预训练模型
        self.load_checkpoint('pretrain_best.pt')
        self.logger.info("Contrastive pre-training finished.")

    def finetune_epoch(self, epoch):
        """执行一个有监督微调epoch"""
        self.model.train()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Finetune Epoch {epoch}')
        for batch_samples in pbar:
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

            # 对每个样本进行预测
            batch_preds = []
            batch_labels = []
            loss = 0.0
            for samp in batch_samples:
                label = torch.tensor(samp['label'], dtype=torch.float, device=self.device)
                pred = self.model(samp['graphs'])  # 返回标量概率
                loss += nn.BCELoss()(pred, label)
                batch_preds.append(pred.item())
                batch_labels.append(label.item())

            loss /= len(batch_samples)  # 平均损失

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            all_preds.extend(batch_preds)
            all_labels.extend(batch_labels)

            pbar.set_postfix({'loss': loss.item()})

        # 计算训练集指标
        preds_binary = (np.array(all_preds) > 0.5).astype(int)
        acc = accuracy_score(all_labels, preds_binary)
        prec = precision_score(all_labels, preds_binary, zero_division=0)
        rec = recall_score(all_labels, preds_binary, zero_division=0)
        f1 = f1_score(all_labels, preds_binary, zero_division=0)

        avg_loss = total_loss / num_batches
        self.logger.info(
            f'Finetune Epoch {epoch} - Train Loss: {avg_loss:.4f}, Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}')

        # 验证
        val_acc, val_prec, val_rec, val_f1 = self.evaluate()
        self.logger.info(
            f'Finetune Epoch {epoch} - Val Acc: {val_acc:.4f}, Prec: {val_prec:.4f}, Rec: {val_rec:.4f}, F1: {val_f1:.4f}')

        # 更新学习率
        if self.scheduler is not None:
            self.scheduler.step()

        return val_f1

    def evaluate(self):
        """在验证集上评估模型"""
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch_samples in self.val_loader:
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

        preds_binary = (np.array(all_preds) > 0.5).astype(int)
        acc = accuracy_score(all_labels, preds_binary)
        prec = precision_score(all_labels, preds_binary, zero_division=0)
        rec = recall_score(all_labels, preds_binary, zero_division=0)
        f1 = f1_score(all_labels, preds_binary, zero_division=0)
        return acc, prec, rec, f1

    def finetune(self):
        """执行有监督微调全过程"""
        self.logger.info("Starting supervised fine-tuning...")
        # 微调优化器（可能重新设置，因为预训练后优化器状态可能不同）
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.finetune_lr,
            weight_decay=self.cfg.finetune_wd
        )
        if self.cfg.lr_scheduler == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.cfg.finetune_epochs
            )
        elif self.cfg.lr_scheduler == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=self.cfg.lr_step_size
            )
        else:
            self.scheduler = None

        best_val_f1 = 0.0
        early_stop_counter = 0

        for epoch in range(1, self.cfg.finetune_epochs + 1):
            val_f1 = self.finetune_epoch(epoch)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                early_stop_counter = 0
                self.save_checkpoint('finetune_best.pt')
                self.logger.info(f"New best model saved with F1: {val_f1:.4f}")
            else:
                early_stop_counter += 1
                if early_stop_counter >= self.early_stop_patience:
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break

        # 加载最佳微调模型
        self.load_checkpoint('finetune_best.pt')
        self.logger.info("Fine-tuning finished.")

    def save_checkpoint(self, filename):
        """保存模型检查点"""
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.cfg.checkpoint_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.cfg
        }, path)
        self.logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, filename):
        """加载模型检查点"""
        path = os.path.join(self.cfg.checkpoint_dir, filename)
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.logger.info(f"Checkpoint loaded from {path}")
        else:
            self.logger.warning(f"No checkpoint found at {path}")


if __name__ == '__main__':
    # 简单测试
    from config import Config
    from gnn_model import DyKGCL
    from contrastive import ContrastiveLearner
    from kg_builder import KGConstructor
    from data_loader import CEDDataset

    cfg = Config()
    # 加载数据并构建图谱（这里假设已有缓存，快速测试）
    dataset = CEDDataset(cfg)
    processed_data = dataset.prepare_data(force_reload=False)
    builder = KGConstructor(cfg)
    cache_path = os.path.join(cfg.processed_data_path, 'kg_cache.pkl')
    graph_data = builder.build_all(processed_data, cache_path=cache_path, force_rebuild=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DyKGCL(cfg).to(device)
    contrastive_learner = ContrastiveLearner(cfg, model.online_encoder, model.momentum_encoder).to(device)

    trainer = Trainer(cfg, model, contrastive_learner, graph_data, device)
    # 先预训练
    trainer.pretrain()
    # 再微调
    trainer.finetune()