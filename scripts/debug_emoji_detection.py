import pandas as pd
import emoji
import re
from collections import Counter

def safe_encode_decode(text):
    """
    Safely encode and decode text, handling NaN values
    """
    if pd.isna(text) or text is None:
        return ""
    
    if isinstance(text, (int, float)):
        return str(text)
    
    try:
        # Ensure it's a string
        text_str = str(text)
        # Encode and decode to handle encoding issues
        return text_str.encode('utf-8').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError, AttributeError):
        # If encoding fails, return the original string
        return str(text)

def count_emoji_method1(text):
    """
    Count emoji in text using emoji library
    """
    # Get all emoji in text
    emoji_list = [char for char in text if char in emoji.EMOJI_DATA]
    
    # Count total emoji
    total_count = len(emoji_list)
    
    return total_count

def debug_emoji_detection():
    # 读取数据
    df = pd.read_excel('data/image_data/excel_data/anti_vaping/final_anti_vaping_data.xlsx')
    
    # 原始caption
    original_caption = df['caption_text'].apply(safe_encode_decode)
    
    print("=== 调试emoji检测 ===")
    print(f"数据总行数: {len(df)}")
    
    # 检查前10个样本
    for i in range(min(10, len(original_caption))):
        original_text = original_caption.iloc[i]
        emoji_count = count_emoji_method1(original_text)
        
        print(f"\n样本 {i}:")
        print(f"原始文本: {original_text[:100]}...")
        print(f"emoji数量: {emoji_count}")
        
        # 检查是否包含emoji
        if emoji_count > 0:
            emoji_list = [char for char in original_text if char in emoji.EMOJI_DATA]
            print(f"检测到的emoji: {emoji_list}")
        
        # 显示前几个字符的Unicode值
        print("前10个字符的Unicode值:")
        for j, char in enumerate(original_text[:10]):
            print(f"  位置{j}: '{char}' (Unicode: {ord(char):X})")
    
    # 检查所有文本的emoji统计
    all_emoji_counts = [count_emoji_method1(text) for text in original_caption]
    total_emoji = sum(all_emoji_counts)
    texts_with_emoji = sum(1 for count in all_emoji_counts if count > 0)
    
    print(f"\n=== 总体统计 ===")
    print(f"总emoji数量: {total_emoji}")
    print(f"包含emoji的文本数量: {texts_with_emoji}")
    print(f"emoji数量分布: {Counter(all_emoji_counts)}")

if __name__ == "__main__":
    debug_emoji_detection() 