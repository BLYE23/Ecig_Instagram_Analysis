import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging
import re
import os
import sys
import argparse

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('metrics_calculation.log', encoding='utf-8')
    ]
)

def convert_to_numeric(value):
    """将各种格式的值转换为数值"""
    if pd.isna(value):
        return np.nan
    
    # 如果已经是数值型，直接返回
    if isinstance(value, (int, float)):
        return value
        
    # 对于字符串值
    if isinstance(value, str):
        # 检测API错误消息
        if value.startswith("ERROR:"):
            logging.debug(f"Found API error in data: {value[:50]}...")
            return np.nan  # 将错误消息视为缺失值
        
        # 清理字符串
        value = value.strip().lower()
        
        # 常见文本响应的直接映射
        if value in ['1', 'yes', 'true', 'positive']:
            return 1
        elif value in ['0', 'no', 'false', 'negative']:
            return 0
            
        # 尝试数值转换，带错误处理
        try:
            # 如果文本中混有数字，提取第一个数字
            numbers = re.findall(r'\d+', value)
            if numbers:
                return int(numbers[0])
            
            # 否则尝试直接转换
            return float(value)
        except ValueError:
            # 如果没有明确的数值，返回NaN
            return np.nan
    
    return np.nan

def calculate_metrics(results_file, ground_truth_file, output_file=None):
    """计算预测结果与真实值之间的性能指标"""
    logging.info(f"开始计算性能指标...")
    logging.info(f"预测结果文件: {results_file}")
    logging.info(f"真实值文件: {ground_truth_file}")
    
    # 读取文件
    if results_file.endswith('.xlsx'):
        results_df = pd.read_excel(results_file)
    else:
        results_df = pd.read_csv(results_file)
        
    if ground_truth_file.endswith('.xlsx'):
        gt_df = pd.read_excel(ground_truth_file)
    else:
        gt_df = pd.read_csv(ground_truth_file)
    
    # 打印基本信息
    logging.info(f"预测结果文件形状: {results_df.shape}")
    logging.info(f"真实值文件形状: {gt_df.shape}")
    logging.info(f"预测结果文件列: {results_df.columns.tolist()}")
    logging.info(f"真实值文件列: {gt_df.columns.tolist()}")
    
    # 确保列名一致
    if 'image_name' in gt_df.columns and 'image_id' not in gt_df.columns:
        gt_df = gt_df.rename(columns={'image_name': 'image_id'})
    if 'image_name' in results_df.columns and 'image_id' not in results_df.columns:
        results_df = results_df.rename(columns={'image_name': 'image_id'})
    
    # 获取特征列
    feature_columns = [col for col in results_df.columns if col != 'image_id']
    logging.info(f"找到 {len(feature_columns)} 个特征列: {', '.join(feature_columns[:5])}...")
    
    # 初始化存储评估指标的字典
    metrics = {}
    
    # 对每个特征进行评估
    for feature in feature_columns:
        if feature not in gt_df.columns:
            logging.warning(f"特征 '{feature}' 在真实值文件中不存在，跳过")
            continue
            
        # 按image_id合并预测和真值
        merged_data = pd.merge(
            results_df[['image_id', feature]], 
            gt_df[['image_id', feature]], 
            on='image_id', 
            how='inner',
            suffixes=('_pred', '_true')
        )
        
        logging.info(f"特征 '{feature}' 合并后数据形状: {merged_data.shape}")
        
        # 跳过空值和异常值
        valid_rows = merged_data.dropna(subset=[f'{feature}_pred', f'{feature}_true'])
        
        logging.info(f"特征 '{feature}' 有效行数: {len(valid_rows)}")
        
        if len(valid_rows) == 0:
            logging.warning(f"特征 '{feature}' 没有有效数据，跳过")
            metrics[feature] = {'error': 'No valid data for evaluation'}
            continue
        
        try:
            # 直接使用原始值，因为它们已经是整数
            y_true = valid_rows[f'{feature}_true'].values
            y_pred = valid_rows[f'{feature}_pred'].values
            
            # 记录数据分布
            unique_true = np.unique(y_true)
            unique_pred = np.unique(y_pred)
            logging.info(f"特征 '{feature}': 真实值 {unique_true}, 预测值 {unique_pred}")
            
            # 检查类别
            if len(unique_true) < 2 or len(unique_pred) < 2:
                logging.warning(f"特征 '{feature}' 的真实值或预测值只包含一个类别，无法计算指标")
                metrics[feature] = {'error': 'Only one class in true or predicted values'}
                continue
            
            # 计算指标
            try:
                metrics[feature] = {
                    'accuracy': accuracy_score(y_true, y_pred),
                    'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                    'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                    'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
                    'samples_evaluated': len(y_true),
                    'original_samples': len(valid_rows)
                }
                logging.info(f"特征 '{feature}' 指标计算成功: 准确率={metrics[feature]['accuracy']:.4f}, F1={metrics[feature]['f1']:.4f}")
            except Exception as e:
                logging.error(f"特征 '{feature}' 指标计算失败: {str(e)}")
                metrics[feature] = {'error': str(e)}
        except Exception as e:
            logging.error(f"特征 '{feature}' 处理失败: {str(e)}")
            metrics[feature] = {'error': str(e)}
    
    # 汇总指标
    successful_features = [f for f in metrics if 'error' not in metrics[f]]
    if successful_features:
        avg_accuracy = np.mean([metrics[f]['accuracy'] for f in successful_features])
        avg_f1 = np.mean([metrics[f]['f1'] for f in successful_features])
        logging.info(f"所有特征的平均准确率: {avg_accuracy:.4f}, 平均F1: {avg_f1:.4f}")
    
    # 转换结果为DataFrame并保存
    metrics_rows = []
    for feature, scores in metrics.items():
        row = {'feature_name': feature}
        row.update(scores)
        metrics_rows.append(row)
    
    metrics_df = pd.DataFrame(metrics_rows)
    
    # 确定输出文件名
    if output_file is None:
        output_dir = os.path.dirname(results_file)
        base_name = os.path.basename(results_file).split('.')[0]
        output_file = os.path.join(output_dir, f"{base_name}_recalculated_metrics.xlsx")
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logging.info(f"创建输出目录: {output_dir}")
    
    # 保存结果
    try:
        metrics_df.to_excel(output_file, index=False)
        logging.info(f"指标结果已保存到: {output_file}")
    except Exception as e:
        # 如果Excel保存失败，尝试CSV格式
        csv_output = output_file.replace('.xlsx', '.csv')
        metrics_df.to_csv(csv_output, index=False)
        logging.warning(f"Excel保存失败，结果已保存为CSV: {csv_output}, 错误: {str(e)}")
    
    return metrics_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="计算预测结果与真实值之间的性能指标")
    parser.add_argument("--results", required=True, help="预测结果文件路径(.xlsx或.csv)")
    parser.add_argument("--ground_truth", required=True, help="真实值文件路径(.xlsx或.csv)")
    parser.add_argument("--output", default=None, help="输出指标文件路径")
    
    args = parser.parse_args()
    
    calculate_metrics(args.results, args.ground_truth, args.output)