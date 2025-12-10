import emoji
import re
from collections import Counter

def test_emoji_detection():
    text = "our pins came with our logo today !! we are planning to give them out tmrw during any time of day and all three of us will have some to share. we have about 100 of them so please if we give you one, feel free to wear them on your backpack, lanyards, etc. to show your support for our campaign! 😊"
    
    print("=== 原始文本 ===")
    print(text)
    print()
    
    print("=== Method 1: emoji库检测 ===")
    emoji_list = [char for char in text if char in emoji.EMOJI_DATA]
    print(f"检测到的emoji: {emoji_list}")
    print(f"emoji数量: {len(emoji_list)}")
    
    # 检查每个字符是否在EMOJI_DATA中
    print("\n=== 详细字符检查 ===")
    for i, char in enumerate(text):
        if char in emoji.EMOJI_DATA:
            print(f"位置 {i}: '{char}' (Unicode: {ord(char):X}) - 是emoji")
    
    print("\n=== Method 2: 正则表达式检测 ===")
    emoji_pattern = re.compile("["
                           u"\U0001F600-\U0001F64F"  # emoticons
                           u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                           u"\U0001F680-\U0001F6FF"  # transport & map symbols
                           u"\U0001F700-\U0001F77F"  # alchemical symbols
                           u"\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
                           u"\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
                           u"\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
                           u"\U0001FA00-\U0001FA6F"  # Chess Symbols
                           u"\U00002702-\U000027B0"  # Dingbats
                           u"\U000024C2-\U0001F251"  # Enclosed characters
                           "]+", flags=re.UNICODE)
    
    regex_matches = emoji_pattern.findall(text)
    print(f"正则表达式检测到的emoji: {regex_matches}")
    print(f"正则表达式emoji数量: {len(regex_matches)}")
    
    print("\n=== emoji库版本信息 ===")
    print(f"emoji库版本: {emoji.__version__}")
    
    print("\n=== 测试其他emoji ===")
    test_emojis = ["😊", "😂", "❤️", "👍", "🎉", "🔥", "💯"]
    for emoji_char in test_emojis:
        is_in_data = emoji_char in emoji.EMOJI_DATA
        print(f"'{emoji_char}' in EMOJI_DATA: {is_in_data}")
    
    print("\n=== 改进的emoji检测函数 ===")
    def improved_emoji_detection(text):
        """改进的emoji检测，结合多种方法"""
        results = {}
        
        # Method 1: emoji库
        emoji_library = [char for char in text if char in emoji.EMOJI_DATA]
        results['emoji_library'] = emoji_library
        
        # Method 2: 正则表达式
        emoji_pattern = re.compile("["
                               u"\U0001F600-\U0001F64F"
                               u"\U0001F300-\U0001F5FF"
                               u"\U0001F680-\U0001F6FF"
                               u"\U0001F700-\U0001F77F"
                               u"\U0001F780-\U0001F7FF"
                               u"\U0001F800-\U0001F8FF"
                               u"\U0001F900-\U0001F9FF"
                               u"\U0001FA00-\U0001FA6F"
                               u"\U00002702-\U000027B0"
                               u"\U000024C2-\U0001F251"
                               "]+", flags=re.UNICODE)
        regex_matches = emoji_pattern.findall(text)
        results['regex'] = regex_matches
        
        # Method 3: Unicode范围检查
        unicode_emoji = []
        for char in text:
            code_point = ord(char)
            if (0x1F600 <= code_point <= 0x1F64F or  # emoticons
                0x1F300 <= code_point <= 0x1F5FF or  # symbols & pictographs
                0x1F680 <= code_point <= 0x1F6FF or  # transport & map symbols
                0x1F700 <= code_point <= 0x1F77F or  # alchemical symbols
                0x1F780 <= code_point <= 0x1F7FF or  # Geometric Shapes Extended
                0x1F800 <= code_point <= 0x1F8FF or  # Supplemental Arrows-C
                0x1F900 <= code_point <= 0x1F9FF or  # Supplemental Symbols and Pictographs
                0x1FA00 <= code_point <= 0x1FA6F or  # Chess Symbols
                0x2702 <= code_point <= 0x27B0 or    # Dingbats
                0x24C2 <= code_point <= 0x1F251):    # Enclosed characters
                unicode_emoji.append(char)
        results['unicode'] = unicode_emoji
        
        return results
    
    improved_results = improved_emoji_detection(text)
    print("改进检测结果:")
    for method, result in improved_results.items():
        print(f"  {method}: {result} (数量: {len(result)})")

if __name__ == "__main__":
    test_emoji_detection() 