import pandas as pd
import re
from collections import Counter

def count_hashtags(df, hashtag_column='hashtags'):
    """
    统计DataFrame中hashtags列的所有不同标签出现次数
    
    参数:
    df: pandas DataFrame
    hashtag_column: hashtags列的名称，默认为'hashtags'
    
    返回:
    Counter对象，包含每个标签的出现次数
    """
    
    # 检查列是否存在
    if hashtag_column not in df.columns:
        print(f"错误: 列 '{hashtag_column}' 不存在于DataFrame中")
        print(f"可用的列: {list(df.columns)}")
        return None
    
    # 初始化计数器
    hashtag_counter = Counter()
    
    # 遍历每一行
    for idx, row in df.iterrows():
        hashtags_str = row[hashtag_column]
        
        # 跳过空值
        if pd.isna(hashtags_str) or hashtags_str == '':
            continue
            
        # 将字符串转换为列表（按逗号分割）
        hashtags = [tag.strip() for tag in str(hashtags_str).split(',')]
        
        # 过滤掉空字符串
        hashtags = [tag for tag in hashtags if tag]
        
        # 更新计数器
        hashtag_counter.update(hashtags)
    
    return hashtag_counter

def analyze_hashtags(df, hashtag_column='hashtags', top_n=20):
    """
    分析hashtags并显示统计结果
    
    参数:
    df: pandas DataFrame
    hashtag_column: hashtags列的名称
    top_n: 显示前N个最频繁的标签
    """
    
    print(f"开始分析hashtags列: '{hashtag_column}'")
    print(f"数据总行数: {len(df)}")
    print("-" * 50)
    
    # 统计hashtags
    hashtag_counter = count_hashtags(df, hashtag_column)
    
    if hashtag_counter is None:
        return
    
    # 显示基本统计信息
    total_hashtags = sum(hashtag_counter.values())
    unique_hashtags = len(hashtag_counter)
    
    print(f"总标签数: {total_hashtags}")
    print(f"唯一标签数: {unique_hashtags}")
    print(f"平均每行标签数: {total_hashtags/len(df):.2f}")
    print("-" * 50)
    
    # 显示前N个最频繁的标签
    print(f"前{top_n}个最频繁的标签:")
    print("标签名\t\t出现次数\t占比(%)")
    print("-" * 50)
    
    for tag, count in hashtag_counter.most_common(top_n):
        percentage = (count / total_hashtags) * 100
        print(f"{tag:<20}\t{count}\t\t{percentage:.2f}%")
    
    # 显示所有标签的完整统计
    print("\n" + "=" * 50)
    print("所有标签的完整统计:")
    print("=" * 50)
    
    for tag, count in hashtag_counter.most_common():
        percentage = (count / total_hashtags) * 100
        print(f"{tag}: {count} 次 ({percentage:.2f}%)")
    
    return hashtag_counter

def save_hashtag_stats(hashtag_counter, output_file='hashtag_statistics.csv'):
    """
    将hashtag统计结果保存到CSV文件
    
    参数:
    hashtag_counter: Counter对象
    output_file: 输出文件名
    """
    
    # 转换为DataFrame
    stats_df = pd.DataFrame([
        {'hashtag': tag, 'count': count, 'percentage': (count/sum(hashtag_counter.values()))*100}
        for tag, count in hashtag_counter.most_common()
    ])
    
    # 保存到CSV
    stats_df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\n统计结果已保存到: {output_file}")
    
    return stats_df

def add_top_hashtag_column(df, hashtag_column='hashtags', top_n=10, new_column='include_top10_hashtag'):
    """
    添加新列标记是否包含前N个最频繁的hashtags
    
    参数:
    df: pandas DataFrame
    hashtag_column: hashtags列的名称
    top_n: 前N个最频繁的标签
    new_column: 新列的名称
    
    返回:
    更新后的DataFrame
    """
    
    # 统计所有hashtags
    hashtag_counter = count_hashtags(df, hashtag_column)
    
    if hashtag_counter is None:
        return df
    
    # 获取前N个最频繁的hashtags
    top_hashtags = set([tag for tag, count in hashtag_counter.most_common(top_n)])
    
    print(f"前{top_n}个最频繁的hashtags:")
    for i, (tag, count) in enumerate(hashtag_counter.most_common(top_n), 1):
        print(f"{i}. {tag}: {count} 次")
    
    # 创建新列
    df[new_column] = False
    
    # 遍历每一行检查是否包含top hashtags
    for idx, row in df.iterrows():
        hashtags_str = row[hashtag_column]
        
        if pd.isna(hashtags_str) or hashtags_str == '':
            continue
            
        hashtags = [tag.strip() for tag in str(hashtags_str).split(',')]
        hashtags = [tag for tag in hashtags if tag]
        
        # 检查是否包含任何top hashtag
        if any(tag in top_hashtags for tag in hashtags):
            df.at[idx, new_column] = True
    
    # 统计结果
    total_rows = len(df)
    rows_with_top_hashtags = df[new_column].sum()
    
    print(f"\n统计结果:")
    print(f"总行数: {total_rows}")
    print(f"包含前{top_n}个最频繁hashtag的行数: {rows_with_top_hashtags}")
    print(f"占比: {rows_with_top_hashtags/total_rows*100:.2f}%")
    
    return df

# 使用示例
if __name__ == "__main__":
    # 读取数据
    df = pd.read_excel('data/image_data/excel_data/anti_vaping/final_anti_vaping_data.xlsx')
    
    print("原始数据形状:", df.shape)
    print("列名:", df.columns.tolist())
    print("\n" + "="*50)
    
    # 分析hashtags
    hashtag_counter = analyze_hashtags(df, 'hashtags')
    
    # 保存统计结果
    if hashtag_counter:
        save_hashtag_stats(hashtag_counter, 'data/image_data/excel_data/anti_vaping/hashtag_stats.csv')
    
    print("\n" + "="*50)
    print("添加新列标记是否包含前10个最频繁的hashtags:")
    print("="*50)
    
    # 添加新列
    df_updated = add_top_hashtag_column(df, 'hashtags', 10, 'include_top10_hashtag')
    
    # 保存更新后的数据
    df_updated.to_excel('data/image_data/excel_data/anti_vaping/final_anti_vaping_data_with_top_hashtags.xlsx', index=False)
    print(f"\n更新后的数据已保存到: final_anti_vaping_data_with_top_hashtags.xlsx")
    
    # 显示新列的统计信息
    print(f"\n新列 'include_top10_hashtag' 的统计:")
    print(f"True (包含前10个最频繁hashtag): {df_updated['include_top10_hashtag'].sum()} 行")
    print(f"False (不包含): {(~df_updated['include_top10_hashtag']).sum()} 行")
    
    print("\n" + "="*50)
    print("使用说明:")
    print("="*50)
    print("""
# 如果您想在其他地方使用这些函数:

# 1. 统计hashtags
hashtag_counter = analyze_hashtags(df, 'hashtags')

# 2. 保存统计结果
if hashtag_counter:
    save_hashtag_stats(hashtag_counter, 'hashtag_statistics.csv')

# 3. 添加新列标记是否包含前10个最频繁的hashtags
df_updated = add_top_hashtag_column(df, 'hashtags', 10, 'include_top10_hashtag')

# 4. 保存更新后的数据
df_updated.to_excel('updated_data.xlsx', index=False)
    """) 