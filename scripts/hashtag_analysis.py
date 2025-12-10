import pandas as pd
from collections import Counter

def count_hashtags(df, hashtag_column='hashtags'):
    """
    统计DataFrame中hashtags列的所有不同标签出现次数
    """
    if hashtag_column not in df.columns:
        print(f"错误: 列 '{hashtag_column}' 不存在于DataFrame中")
        return None
    
    hashtag_counter = Counter()
    
    for idx, row in df.iterrows():
        hashtags_str = row[hashtag_column]
        
        if pd.isna(hashtags_str) or hashtags_str == '':
            continue
            
        hashtags = [tag.strip() for tag in str(hashtags_str).split(',')]
        hashtags = [tag for tag in hashtags if tag]
        hashtag_counter.update(hashtags)
    
    return hashtag_counter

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
    # 示例数据
    sample_data = {
        'id': [1, 2, 3, 4, 5, 6, 7, 8],
        'hashtags': [
            'antivape,antijuul,nonicotine',
            'stopsmoking,stopvaping,thevapeescapecampaign',
            'antivape,stopsmoking',
            'nonicotine,antijuul',
            'thevapeescapecampaign,antivape,stopsmoking',
            'randomtag1,randomtag2',
            'antivape,randomtag3',
            'stopsmoking,randomtag4'
        ]
    }
    
    df = pd.DataFrame(sample_data)
    
    print("原始数据:")
    print(df)
    print("\n" + "="*50)
    
    # 添加新列
    df_updated = add_top_hashtag_column(df, 'hashtags', 10, 'include_top10_hashtag')
    
    print("\n更新后的数据:")
    print(df_updated)
    
    print("\n" + "="*50)
    print("使用说明:")
    print("="*50)
    print("""
# 读取您的数据
df = pd.read_excel('your_file.xlsx')  # 或 pd.read_csv('your_file.csv')

# 添加新列标记是否包含前10个最频繁的hashtags
df_updated = add_top_hashtag_column(df, 'hashtags', 10, 'include_top10_hashtag')

# 保存结果
df_updated.to_excel('updated_data.xlsx', index=False)
# 或
df_updated.to_csv('updated_data.csv', index=False)
    """) 