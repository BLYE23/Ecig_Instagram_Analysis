import pandas as pd
import numpy as np

def fill_dataframe_from_anti_vaping(df, df_anti_vaping):
    """
    用df_anti_vaping的数据填充df中的空值
    
    参数:
    df: 主DataFrame (400条数据)
    df_anti_vaping: 用于填充的DataFrame (200条数据)
    
    匹配条件: df.image_id == df_anti_vaping.id_str
    """
    
    # 要填充的列名（根据你的实际情况修改）
    columns_to_fill = ['Perspective/focus', 'Social event/nightlife']  # 添加其他需要填充的列
    
    print(f"开始填充过程...")
    print(f"df总行数: {len(df)}")
    print(f"df_anti_vaping总行数: {len(df_anti_vaping)}")
    
    # 检查列是否存在
    missing_cols_df = [col for col in columns_to_fill if col not in df.columns]
    missing_cols_anti = [col for col in columns_to_fill if col not in df_anti_vaping.columns]
    
    if missing_cols_df:
        print(f"警告: df中缺少列: {missing_cols_df}")
    if missing_cols_anti:
        print(f"警告: df_anti_vaping中缺少列: {missing_cols_anti}")
    
    # 只处理两个DataFrame都有的列
    valid_columns = [col for col in columns_to_fill if col in df.columns and col in df_anti_vaping.columns]
    print(f"将要填充的列: {valid_columns}")
    
    # 创建df的副本以避免修改原始数据
    df_filled = df.copy()
    
    # 统计填充前的空值情况
    print("\n填充前的空值统计:")
    for col in valid_columns:
        null_count = df_filled[col].isnull().sum()
        print(f"  {col}: {null_count} 个空值")
    
    # 创建匹配映射
    # df_anti_vaping中的id_str -> 对应的数据
    anti_vaping_dict = df_anti_vaping.set_index('id_str')[valid_columns].to_dict('index')
    
    filled_count = {col: 0 for col in valid_columns}
    
    # 遍历df中的每一行进行填充
    for idx, row in df_filled.iterrows():
        image_id = row['image_id']
        
        # 如果在df_anti_vaping中找到匹配的id_str
        if image_id in anti_vaping_dict:
            anti_vaping_data = anti_vaping_dict[image_id]
            
            # 对每个要填充的列进行处理
            for col in valid_columns:
                # 只有当df中该位置为空，且df_anti_vaping中有值时才填充
                if pd.isnull(df_filled.at[idx, col]) and pd.notna(anti_vaping_data[col]):
                    df_filled.at[idx, col] = anti_vaping_data[col]
                    filled_count[col] += 1
    
    # 统计填充后的情况
    print("\n填充完成!")
    print("填充统计:")
    for col in valid_columns:
        print(f"  {col}: 填充了 {filled_count[col]} 个值")
    
    print("\n填充后的空值统计:")
    for col in valid_columns:
        null_count = df_filled[col].isnull().sum()
        print(f"  {col}: {null_count} 个空值")
    
    return df_filled

def alternative_merge_method(df, df_anti_vaping):
    """
    使用merge方法的替代方案
    """
    columns_to_fill = ['Perspective/focus', 'Social event/nightlife']  # 根据实际情况修改
    
    # 准备df_anti_vaping的数据，重命名列以避免冲突
    df_anti_subset = df_anti_vaping[['id_str'] + columns_to_fill].copy()
    
    # 重命名列，添加后缀
    rename_dict = {col: f"{col}_from_anti" for col in columns_to_fill}
    df_anti_subset = df_anti_subset.rename(columns=rename_dict)
    
    # 合并数据
    df_merged = pd.merge(df, df_anti_subset, left_on='image_id', right_on='id_str', how='left')
    
    # 填充空值
    for col in columns_to_fill:
        original_col = col
        anti_col = f"{col}_from_anti"
        
        if anti_col in df_merged.columns:
            # 使用fillna填充空值
            df_merged[original_col] = df_merged[original_col].fillna(df_merged[anti_col])
            # 删除临时列
            df_merged = df_merged.drop(columns=[anti_col])
    
    # 删除多余的id_str列（如果存在）
    if 'id_str' in df_merged.columns:
        df_merged = df_merged.drop(columns=['id_str'])
    
    return df_merged

# 使用示例
def example_usage():
    """
    使用示例
    """
    
    # 假设你已经加载了数据
    # df = pd.read_excel('your_main_data.xlsx')
    # df_anti_vaping = pd.read_excel('anti_vaping_data.xlsx')
    
    print("请根据你的实际文件路径加载数据:")
    print("df = pd.read_excel('your_main_data.xlsx')")
    print("df_anti_vaping = pd.read_excel('anti_vaping_data.xlsx')")
    print()
    
    # 检查数据
    print("建议先检查数据:")
    print("print('df形状:', df.shape)")
    print("print('df_anti_vaping形状:', df_anti_vaping.shape)")
    print("print('df中image_id的样本:', df['image_id'].head())")
    print("print('df_anti_vaping中id_str的样本:', df_anti_vaping['id_str'].head())")
    print()
    
    # 使用方法1（推荐）
    print("方法1 - 逐行填充（推荐）:")
    print("df_filled = fill_dataframe_from_anti_vaping(df, df_anti_vaping)")
    print()
    
    # 使用方法2
    print("方法2 - 使用merge:")
    print("df_filled = alternative_merge_method(df, df_anti_vaping)")
    print()
    
    # 保存结果
    print("保存结果:")
    print("df_filled.to_excel('filled_data.xlsx', index=False)")

if __name__ == "__main__":
    example_usage() 