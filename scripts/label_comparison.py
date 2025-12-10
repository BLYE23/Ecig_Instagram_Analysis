import pandas as pd
from pathlib import Path
import logging
from typing import Dict, List, Tuple

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LabelComparator:
    def __init__(self, py_folder: str, jw_folder: str, output_folder: str):
        """
        初始化标签比较器
        :param py_folder: PY标注数据文件夹路径
        :param jw_folder: JW标注数据文件夹路径
        :param output_folder: 输出文件夹路径
        """
        self.py_folder = Path(py_folder)
        self.jw_folder = Path(jw_folder)
        self.output_folder = Path(output_folder)
        
        # 定义文件对应关系
        self.file_pairs = {
            'anti_vaping': ('anti_vaping_human_label_PY.xlsx', 'anti_vaping_human_label_JW.xlsx'),
            'pro_vaping': ('pro_vaping_human_label_PY.xlsx', 'pro_vaping_human_label_JW.xlsx'),
            'general_feature': ('general_feature_human_label_PY.xlsx', 'general_feature_human_label_JW.xlsx')
        }
        
        # 创建输出文件夹
        self.output_folder.mkdir(parents=True, exist_ok=True)

    def process_file_pair(self, category: str, py_file: str, jw_file: str):
        """处理一对文件"""
        logger.info(f"开始处理{category}类别的文件...")
        
        # 读取文件
        py_path = self.py_folder / py_file
        jw_path = self.jw_folder / jw_file
        
        if not py_path.exists() or not jw_path.exists():
            logger.warning(f"跳过{category}类别，文件不完整")
            return
            
        # 读取数据
        df_py = pd.read_excel(py_path)
        df_jw = pd.read_excel(jw_path)
        
        # 获取两个数据框共有的列名
        common_cols = list(set(df_py.columns) & set(df_jw.columns))
        # 确保id和id_str在共有列中
        if 'id' not in common_cols or 'id_str' not in common_cols:
            logger.error(f"{category}类别的文件缺少必要的id或id_str列")
            return
        
        # 获取共有的特征列（排除id和id_str）
        feature_cols = [col for col in common_cols if col not in ['id', 'id_str']]
        logger.info(f"共有的特征列: {feature_cols}")
        
        # 只保留共有的列
        df_py = df_py[common_cols]
        df_jw = df_jw[common_cols]
        
        # 筛选PY文件中有标注的行（至少有一个特征列不为空）
        df_py['has_annotation'] = df_py[feature_cols].notna().any(axis=1)
        df_py = df_py[df_py['has_annotation']]
        df_py = df_py.drop(columns=['has_annotation'])
        
        logger.info(f"PY文件中有标注的行数: {len(df_py)}")
        
        # 重命名特征列
        df_py_renamed = df_py.copy()
        df_jw_renamed = df_jw.copy()
        
        for col in feature_cols:
            df_py_renamed = df_py_renamed.rename(columns={col: f"{col} (PY)"})
            df_jw_renamed = df_jw_renamed.rename(columns={col: f"{col} (JW)"})
        
        # 只保留在PY数据中存在的id_str对应的JW数据
        df_jw_filtered = df_jw_renamed[df_jw_renamed['id_str'].isin(df_py_renamed['id_str'])]
        
        # 移除JW数据中特征全为空的行
        jw_feature_cols = [f"{col} (JW)" for col in feature_cols]
        df_jw_filtered = df_jw_filtered.dropna(subset=jw_feature_cols, how='all')
        
        # 合并数据
        merged_df = pd.merge(df_py_renamed, df_jw_filtered, on=['id', 'id_str'], how='inner')
        
        # 找出标注不同的行
        diff_rows = []
        for idx, row in merged_df.iterrows():
            for py_col, jw_col in zip(
                [f"{col} (PY)" for col in feature_cols],
                [f"{col} (JW)" for col in feature_cols]
            ):
                # 只比较两个值都不为空的情况
                py_value = row[py_col]
                jw_value = row[jw_col]
                if pd.notna(py_value) and pd.notna(jw_value) and str(py_value).strip() != str(jw_value).strip():
                    diff_rows.append(row)
                    break
        
        # 创建类别输出文件夹
        category_folder = self.output_folder / category
        category_folder.mkdir(parents=True, exist_ok=True)
        
        # 保存结果
        merged_file = category_folder / f"{category}_merged.xlsx"
        diff_file = category_folder / f"{category}_differences.xlsx"
        
        # 添加统计信息
        logger.info(f"PY文件中有标注的行数: {len(df_py)}")
        logger.info(f"对应的JW文件中的行数: {len(df_jw_filtered)}")
        logger.info(f"合并后的行数: {len(merged_df)}")
        logger.info(f"标注不同的行数: {len(diff_rows)}")
        
        # 保存文件
        merged_df.to_excel(merged_file, index=False)
        if diff_rows:
            pd.DataFrame(diff_rows).to_excel(diff_file, index=False)
        
        logger.info(f"{category}类别处理完成")
        logger.info(f"合并数据已保存到: {merged_file}")
        if diff_rows:
            logger.info(f"差异数据已保存到: {diff_file}")

    def compare_all(self):
        """处理所有文件对"""
        try:
            for category, (py_file, jw_file) in self.file_pairs.items():
                self.process_file_pair(category, py_file, jw_file)
            logger.info("所有文件处理完成！")
        except Exception as e:
            logger.error(f"处理过程中发生错误: {str(e)}")
            raise

def main():
    # 设置路径
    py_folder = "data/sample_data/label_result/PY"
    jw_folder = "data/sample_data/label_result/JW"
    output_folder = "data/sample_data/label_result"
    
    try:
        # 创建比较器实例并执行比较
        comparator = LabelComparator(py_folder, jw_folder, output_folder)
        comparator.compare_all()
        
    except Exception as e:
        logger.error(f"程序执行出错: {str(e)}")
        raise

if __name__ == "__main__":
    main() 