# data_loader.py
# 专为CED_Dataset设计的数据加载与预处理模块

import os
import json
import pickle
import numpy as np
from tqdm import tqdm
from datetime import datetime
from collections import defaultdict


class CEDDataset:
    """CED数据集加载器：处理微博原文及对应的转发/评论，按时间切片组织"""

    def __init__(self, config):
        self.cfg = config
        self.raw_path = config.raw_data_path
        self.processed_path = config.processed_data_path
        self.time_interval = config.time_slice_interval  # 小时
        self.max_slices = config.max_time_slices
        self.min_length = config.min_sequence_length

        # 确保处理后的目录存在
        os.makedirs(self.processed_path, exist_ok=True)

        # 缓存文件路径
        self.cache_file = os.path.join(self.processed_path, 'ced_processed.pkl')

    def load_raw_data(self):
        """
        加载原始数据，返回样本列表
        每个样本结构：
        {
            'id': str,                # 微博原文ID（文件名无后缀）
            'label': int,              # 1表示谣言，0表示非谣言
            'original': {              # 原文信息
                'text': str,
                'user': str,           # 用户信息（可能是一个对象，这里简化为字符串）
                'time': int,            # 时间戳（秒）
                'user_info': dict       # 原始用户字段，可进一步解析
            },
            'reposts': [                # 转发/评论列表
                {
                    'uid': str,
                    'text': str,
                    'time': int,         # 时间戳（秒）
                    'raw_time': str      # 原始时间字符串
                }, ...
            ]
        }
        """
        print("正在加载原始数据...")

        # 确定标签：原文在rumor-repost中为谣言，在non-rumor-repost中为非谣言
        rumor_path = os.path.join(self.raw_path, self.cfg.rumor_repost_dir)
        non_rumor_path = os.path.join(self.raw_path, self.cfg.non_rumor_repost_dir)
        original_path = os.path.join(self.raw_path, self.cfg.original_microblog_dir)

        # 获取所有原文文件（过滤非json和隐藏文件）
        original_files = [f for f in os.listdir(original_path)
                          if f.endswith('.json') and not f.startswith('.')]

        # 构建谣言/非谣言映射：原文ID -> 标签
        label_map = {}

        # 处理谣言转发文件夹：每个json文件名对应一个原文ID
        for f in os.listdir(rumor_path):
            if f.endswith('.json') and not f.startswith('.'):
                post_id = f[:-5]  # 去掉.json后缀
                label_map[post_id] = 1  # 谣言

        for f in os.listdir(non_rumor_path):
            if f.endswith('.json') and not f.startswith('.'):
                post_id = f[:-5]
                label_map[post_id] = 0  # 非谣言

        samples = []
        missing_label = 0

        for fname in tqdm(original_files, desc="处理微博原文"):
            post_id = fname[:-5]

            # 跳过没有对应转发文件夹的原文（理论上都有，但以防万一）
            if post_id not in label_map:
                missing_label += 1
                continue

            label = label_map[post_id]

            # 读取原文json
            with open(os.path.join(original_path, fname), 'r', encoding='utf-8') as f:
                orig_data = json.load(f)

            # 解析原文时间（原始数据中time字段可能是时间戳，也可能是字符串？文档说是时间戳格式，我们按整数处理）
            orig_time = orig_data.get('time')
            if isinstance(orig_time, str):
                # 尝试转换（如果原始是字符串）
                try:
                    orig_time = int(datetime.strptime(orig_time, '%Y-%m-%d %H:%M:%S').timestamp())
                except:
                    orig_time = 0
            elif not isinstance(orig_time, int):
                orig_time = 0

            # 构建原文条目
            original_item = {
                'text': orig_data.get('text', ''),
                'user': orig_data.get('user', ''),
                'time': orig_time,
                'user_info': orig_data.get('user', {})  # 如果user是对象则保留，否则是字符串
            }

            # 加载对应的转发/评论
            repost_list = []
            if label == 1:
                repost_folder = rumor_path
            else:
                repost_folder = non_rumor_path

            repost_file = os.path.join(repost_folder, fname)  # 转发文件名与原文相同
            if os.path.exists(repost_file):
                try:
                    with open(repost_file, 'r', encoding='utf-8') as f:
                        repost_data = json.load(f)
                except json.JSONDecodeError as e:
                    print(f"警告: 文件 {repost_file} 不是有效的 JSON，已跳过。错误: {e}")
                    repost_data = []  # 设为空列表，避免后续处理出错

                # repost_data可能是一个列表（每个元素是一条转发/评论）
                if isinstance(repost_data, list):
                    for item in repost_data:
                        # 处理时间
                        t_str = item.get('data', '')
                        t_stamp = 0
                        if t_str:
                            try:
                                t_stamp = int(datetime.strptime(t_str, '%Y-%m-%d %H:%M:%S').timestamp())
                            except:
                                pass
                        repost_list.append({
                            'uid': item.get('uid', ''),
                            'text': item.get('text', ''),
                            'time': t_stamp,
                            'raw_time': t_str
                        })

            # 构建样本
            sample = {
                'id': post_id,
                'label': label,
                'original': original_item,
                'reposts': repost_list
            }
            samples.append(sample)

        print(f"加载完成，共 {len(samples)} 个样本，缺失标签 {missing_label} 个")
        return samples

    def split_time_slices(self, sample):
        """
        将单个样本的所有事件（原文+转发/评论）按时间切片划分
        返回：字典，键为切片索引（0,1,...），值为该切片内的事件列表
        事件格式：{'type': 'original'/'repost', 'text': str, 'user': str, 'time': int}
        """
        # 获取所有事件并排序
        events = []

        # 原文事件
        orig = sample['original']
        events.append({
            'type': 'original',
            'text': orig['text'],
            'user': orig['user'],
            'time': orig['time'],
            'user_info': orig.get('user_info', {})
        })

        # 转发/评论事件
        for rep in sample['reposts']:
            events.append({
                'type': 'repost',
                'text': rep['text'],
                'user': rep['uid'],
                'time': rep['time'],
                'raw_time': rep.get('raw_time', '')
            })

        # 按时间排序（时间戳越早越小）
        events.sort(key=lambda x: x['time'])

        # 确定时间范围：最早时间到最晚时间
        if len(events) == 0:
            return {}

        t_min = events[0]['time']
        t_max = events[-1]['time']

        # 计算每个事件所属的切片索引（从0开始）
        interval_sec = self.time_interval * 3600  # 小时转秒
        slices = defaultdict(list)

        for evt in events:
            if evt['time'] == 0:
                # 时间戳无效，可能归入第0切片
                slice_idx = 0
            else:
                offset = evt['time'] - t_min
                slice_idx = int(offset // interval_sec)
            if slice_idx >= self.max_slices:
                slice_idx = self.max_slices - 1  # 截断
            slices[slice_idx].append(evt)

        return dict(slices)

    def prepare_data(self, force_reload=False):
        """
        主接口：加载数据并划分时间切片，返回处理后的样本列表
        每个样本结构：
        {
            'id': str,
            'label': int,
            'slices': { slice_idx: [events] }   # 切片内的事件列表
        }
        如果启用缓存，会保存/读取pkl文件
        """
        if not force_reload and os.path.exists(self.cache_file):
            print(f"从缓存加载处理后的数据: {self.cache_file}")
            with open(self.cache_file, 'rb') as f:
                return pickle.load(f)

        # 加载原始数据
        raw_samples = self.load_raw_data()

        # 处理每个样本：划分时间切片
        processed = []
        for sample in tqdm(raw_samples, desc="划分时间切片"):
            slices = self.split_time_slices(sample)
            # 过滤掉时间切片数不足的样本
            if len(slices) < self.min_length:
                continue
            processed.append({
                'id': sample['id'],
                'label': sample['label'],
                'slices': slices
            })

        print(f"处理完成，有效样本数: {len(processed)}")

        # 保存缓存
        with open(self.cache_file, 'wb') as f:
            pickle.dump(processed, f)

        return processed

    def get_statistics(self, processed_data):
        """打印数据集统计信息"""
        num_samples = len(processed_data)
        num_rumor = sum(1 for s in processed_data if s['label'] == 1)
        num_non = num_samples - num_rumor

        # 统计切片数量分布
        slice_counts = [len(s['slices']) for s in processed_data]
        avg_slices = np.mean(slice_counts)
        max_slices = max(slice_counts)

        print("=" * 50)
        print("数据集统计信息:")
        print(f"总样本数: {num_samples}")
        print(f"谣言样本: {num_rumor} ({num_rumor / num_samples:.2%})")
        print(f"非谣言样本: {num_non} ({num_non / num_samples:.2%})")
        print(f"平均时间切片数: {avg_slices:.2f}")
        print(f"最大时间切片数: {max_slices}")
        print("=" * 50)


# 测试代码（如果直接运行此文件）
if __name__ == '__main__':
    from config import Config

    cfg = Config()
    dataset = CEDDataset(cfg)
    data = dataset.prepare_data(force_reload=True)  # 第一次运行强制重新处理
    dataset.get_statistics(data)