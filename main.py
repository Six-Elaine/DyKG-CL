# main.py
# 项目主入口：整合所有模块，执行数据准备、模型训练、评估和可视化

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import argparse
import torch
import numpy as np
import random
from config import Config
from data_loader import CEDDataset
from kg_builder import KGConstructor
from gnn_model import DyKGCL
from contrastive import ContrastiveLearner
from trainer import Trainer
from evaluator import Evaluator
import logging
import matplotlib.pyplot as plt

def set_seed(seed):
    """设置随机种子以确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    # 解析命令行参数（可选，可覆盖配置文件中的设置）
    parser = argparse.ArgumentParser(description="DyKG-CL: 动态知识图谱对比学习可信度评估")
    parser.add_argument('--config', type=str, default=None, help='配置文件路径（如使用yaml）')
    parser.add_argument('--dataset', type=str, default='ced', help='数据集名称')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--device', type=str, default=None, help='强制指定设备，如cuda:0')
    parser.add_argument('--force_rebuild', action='store_true', help='强制重新构建图谱')
    parser.add_argument('--skip_pretrain', action='store_true', help='跳过预训练阶段')
    parser.add_argument('--skip_finetune', action='store_true', help='跳过微调阶段')
    parser.add_argument('--eval_only', action='store_true', help='仅进行评估（需已有训练好的模型）')
    args = parser.parse_args()

    # 加载配置
    cfg = Config()
    if args.config:
        # 可以从yaml加载，这里暂不实现
        print(f"从配置文件加载: {args.config}")
        # cfg = load_config_from_yaml(args.config)
    if args.seed:
        cfg.seed = args.seed
    if args.device:
        cfg.device = torch.device(args.device)

    # 设置随机种子
    set_seed(cfg.seed)

    # 设备
    device = cfg.device
    print(f"使用设备: {device}")

    # 日志配置
    os.makedirs(cfg.log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[
                            logging.StreamHandler(),
                            logging.FileHandler(os.path.join(cfg.log_dir, 'main.log'), encoding='utf-8')
                        ])
    logger = logging.getLogger(__name__)

    # ==================== 数据加载 ====================
    logger.info("="*50)
    logger.info("步骤1: 加载原始数据")
    dataset = CEDDataset(cfg)
    processed_data = dataset.prepare_data(force_reload=False)  # 使用缓存
    dataset.get_statistics(processed_data)

    # ==================== 构建动态知识图谱 ====================
    logger.info("="*50)
    logger.info("步骤2: 构建动态知识图谱")
    builder = KGConstructor(cfg)
    kg_cache_path = os.path.join(cfg.processed_data_path, 'kg_cache.pkl')
    graph_data = builder.build_all(processed_data, cache_path=kg_cache_path, force_rebuild=args.force_rebuild)
    builder.get_statistics(graph_data)

    # ==================== 划分数据集 ====================
    logger.info("="*50)
    logger.info("步骤3: 划分训练/验证/测试集")
    n = len(graph_data)
    indices = list(range(n))
    random.seed(cfg.seed)
    random.shuffle(indices)
    train_ratio = 0.7
    val_ratio = 0.15
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    logger.info(f"总样本数: {n}, 训练集: {len(train_indices)}, 验证集: {len(val_indices)}, 测试集: {len(test_indices)}")

    # ==================== 初始化模型 ====================
    logger.info("="*50)
    logger.info("步骤4: 初始化模型")
    model = DyKGCL(cfg).to(device)
    contrastive_learner = ContrastiveLearner(cfg, model.online_encoder, model.momentum_encoder).to(device)
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ==================== 训练 ====================
    if not args.eval_only:
        logger.info("="*50)
        logger.info("步骤5: 开始训练")
        trainer = Trainer(cfg, model, contrastive_learner, graph_data, device, train_indices, val_indices)

        if not args.skip_pretrain:
            logger.info("---- 阶段1: 对比预训练 ----")
            trainer.pretrain()
        else:
            logger.info("跳过预训练阶段")

        if not args.skip_finetune:
            logger.info("---- 阶段2: 有监督微调 ----")
            trainer.finetune()
        else:
            logger.info("跳过微调阶段")

        # 加载最佳微调模型
        best_ckpt = os.path.join(cfg.checkpoint_dir, 'finetune_best.pt')
        if os.path.exists(best_ckpt):
            trainer.load_checkpoint('finetune_best.pt')
            logger.info(f"已加载最佳微调模型: {best_ckpt}")
    else:
        # 仅评估模式：直接加载已有模型
        best_ckpt = os.path.join(cfg.checkpoint_dir, 'finetune_best.pt')
        if os.path.exists(best_ckpt):
            checkpoint = torch.load(best_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"已加载模型用于评估: {best_ckpt}")
        else:
            logger.error("未找到训练好的模型，无法进行评估")
            return

    # ==================== 评估 ====================
    logger.info("="*50)
    logger.info("步骤6: 在测试集上评估")
    evaluator = Evaluator(cfg, model, graph_data, test_indices, device)
    metrics, y_true, y_scores = evaluator.evaluate()

    # 保存评估结果到文件
    results_dir = os.path.join(cfg.log_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, 'test_metrics.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall: {metrics['recall']:.4f}\n")
        f.write(f"F1: {metrics['f1']:.4f}\n")

    # 绘制ROC和PR曲线
    evaluator.plot_roc_pr(y_true, y_scores, save_path=os.path.join(results_dir, 'roc_pr_curves.png'))
    # 绘制混淆矩阵
    evaluator.confusion_matrix(y_true, y_scores, save_path=os.path.join(results_dir, 'confusion_matrix.png'))

    # 早期检测能力分析
    logger.info("="*50)
    logger.info("步骤7: 早期检测能力分析")
    time_windows = [2, 6, 12, 24]  # 小时
    early_results = evaluator.early_detection(time_windows)
    # 保存早期检测结果
    with open(os.path.join(results_dir, 'early_detection.txt'), 'w', encoding='utf-8') as f:
        for win, res in early_results.items():
            f.write(f"Window {win}h: Acc={res['accuracy']:.4f}, Prec={res['precision']:.4f}, Rec={res['recall']:.4f}, F1={res['f1']:.4f}\n")

    # 案例研究（选取部分测试样本）
    logger.info("="*50)
    logger.info("步骤8: 案例研究")
    # 从测试集中选取前3个样本（可根据需要修改）
    case_ids = [evaluator.test_data[i]['id'] for i in range(min(3, len(evaluator.test_data)))]
    evaluator.case_study(case_ids, save_dir=os.path.join(results_dir, 'case_studies'))

    logger.info("="*50)
    logger.info("所有实验完成！结果已保存至: %s" % results_dir)


if __name__ == '__main__':
    main()