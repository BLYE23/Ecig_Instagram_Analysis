from openai import OpenAI
import os
import base64
import pandas as pd
import glob
from tqdm import tqdm
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging
import argparse
import random
import sys
import numpy as np
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('qwen_evaluation_combined.log', encoding='utf-8')
    ]
)

# Base64 encoding function
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

# Function to get all image paths from a directory
def get_image_paths(image_dir):
    # Support common image formats
    extensions = ['png', 'jpg', 'jpeg', 'webp']
    image_paths = []
    
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, f'*.{ext}')))
    
    logging.info(f"Found {len(image_paths)} images in directory: {image_dir}")
    return image_paths

# Function to read instructions from a file with feature_name: prompt format
def read_instructions(instruction_file):
    instructions = []
    
    with open(instruction_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                # Split by the first colon to separate feature name and prompt
                if ':' in line:
                    parts = line.split(':', 1)
                    feature_name = parts[0].strip()
                    prompt = parts[1].strip()
                    instructions.append((feature_name, prompt))
                else:
                    # Fallback for lines without colon
                    instructions.append(('unknown', line))
    
    logging.info(f"Loaded {len(instructions)} instructions from: {instruction_file}")
    return instructions

# Function to combine all instructions into a single prompt
def combine_instructions(instructions):
    combined_prompt = "For the given image, analyze the following features and provide a response for each:\n\n"
    
    for i, (feature_name, instruction) in enumerate(instructions, 1):
        combined_prompt += f"{i}. {feature_name}: {instruction}\n"
    
    combined_prompt += "\nFor each feature, respond with the specific values requested (like 0, 1, 2, 3, or -1 as described in each instruction). Format your response exactly as follows:\n"
    combined_prompt += "1. [value]\n2. [value]\n...\nwithout any additional text or explanations."
    
    return combined_prompt

# Function to process a single image with combined instructions
def process_image_with_combined_instructions(client, image_path, combined_instruction, feature_names, model="qwen-vl-max", max_retries=5, base_wait_time=2):
    image_format = os.path.splitext(image_path)[1].lower().replace('.', '')
    if image_format == 'jpg':
        image_format = 'jpeg'  # API expects 'jpeg', not 'jpg'
    
    base64_image = encode_image(image_path)
    
    # 重试机制
    retries = 0
    while retries <= max_retries:
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": '''
Act like a professional content moderator and visual classifier who specializes in image-based content recognition and categorization, particularly focused on identifying features related to e-cigarettes and public health campaigns. You have extensive training in visual pattern recognition, object identification, advertisement detection, and content context analysis. You are helping label a dataset of vaping-related images for machine learning classification.
Your job is to evaluate the presence of specific features in images based on clearly defined binary and categorical criteria. You must answer strictly with 1 or 0 (or defined category labels) for each feature. Focus only on the visible content of the image and do not infer meaning beyond what is visually present. For attributes related to objects like food, beverage, plants, or animals, do not include packaging, logos, or images printed on vaping products.
Take a deep breath and work on this problem step-by-step.
'''}]
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/{image_format};base64,{base64_image}"},
                            },
                            {"type": "text", "text": combined_instruction},
                        ],
                    }
                ],
            )
            
            response = completion.choices[0].message.content
            # Parse the response to get individual results for each feature
            return parse_combined_response(response, feature_names)
            
        except Exception as e:
            error_message = str(e)
            retries += 1
            
            # 检查是否是速率限制错误
            if "429" in error_message or "Too Many Requests" in error_message:
                # 指数退避等待时间，随着重试次数增加而增加
                wait_time = base_wait_time * (2 ** (retries - 1)) + random.uniform(0, 1)
                logging.warning(f"Rate limit exceeded. Retrying in {wait_time:.2f} seconds... (Attempt {retries}/{max_retries})")
                time.sleep(wait_time)
            else:
                # 其他类型的错误直接报告
                logging.error(f"Error processing image {image_path}: {error_message}")
                # 返回一个字典，为每个特征设置错误消息
                return {feature: f"ERROR: {error_message}" for feature in feature_names}
                
    # 达到最大重试次数后仍然失败
    logging.error(f"Failed after {max_retries} retries for image {image_path}")
    return {feature: f"ERROR: Maximum retries exceeded" for feature in feature_names}

# Function to parse the combined response into individual feature results
def parse_combined_response(response, feature_names):
    results = {}
    
    # 记录原始响应以便调试
    logging.debug(f"Raw response: {response}")
    
    try:
        # 修改正则表达式以匹配多值响应 (包括负数和多位数)
        # 匹配格式如 "1. 1", "2. -1", "3. 2" 等
        matches = re.findall(r'^\s*(\d+)\.\s*(-?\d+)\s*$', response, re.MULTILINE)
        
        if matches:
            # 处理标准格式的响应
            for index_str, value in matches:
                try:
                    index = int(index_str) - 1  # 转换为0-based索引
                    if 0 <= index < len(feature_names):
                        feature_name = feature_names[index]
                        results[feature_name] = value
                except ValueError:
                    continue
        else:
            # 尝试按行拆分并提取数字
            lines = response.strip().split('\n')
            digit_pattern = re.compile(r'(\d+)\.\s*(-?\d+)')
            
            for line in lines:
                match = digit_pattern.search(line)
                if match:
                    try:
                        index = int(match.group(1)) - 1
                        value = match.group(2)
                        if 0 <= index < len(feature_names):
                            results[feature_names[index]] = value
                    except (ValueError, IndexError):
                        continue
            
            # 如果仍然没有找到匹配，尝试更宽松的提取
            if not results:
                for i, line in enumerate(lines):
                    # 尝试在每行中查找数字，包括负数
                    numbers = re.findall(r'-?\d+', line)
                    if numbers and i < len(feature_names):
                        # 使用最后一个找到的数字作为结果值
                        results[feature_names[i]] = numbers[-1]
        
        # 检查是否所有特征都被覆盖
        for i, feature_name in enumerate(feature_names):
            if feature_name not in results:
                logging.warning(f"Feature '{feature_name}' not found in response. Setting to 'ERROR: Parse failed'")
                results[feature_name] = "ERROR: Parse failed"
    
    except Exception as e:
        logging.error(f"Error parsing combined response: {str(e)}")
        # 解析失败时设置所有特征为错误
        for feature_name in feature_names:
            results[feature_name] = "ERROR: Parse failed"
    
    return results

# 添加一个辅助函数来检测文本是否包含中文
def contains_chinese(text):
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            return True
    return False

# Main function
def main(
    api_key=os.getenv("DASHSCOPE_API_KEY", "your_api_key_here"),
    image_dir="data/test_data",
    instruction_file="instructions.txt",
    output_file="results_combined.xlsx",
    ground_truth_file=None,  # Optional: set to None to skip evaluation
    model="qwen-vl-max"
):
    """
    Process images with combined instructions using the Qwen-VL model.
    
    Args:
        api_key: Dashscope API key
        image_dir: Directory containing images to process
        instruction_file: File containing instructions with format "feature_name: prompt"
        output_file: Excel file to save results
        ground_truth_file: Optional file with ground truth for evaluation. If None, evaluation is skipped.
        model: Model name to use
    """
    # Initialize API client
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    )
    
    # Get list of images
    image_paths = get_image_paths(image_dir)
    
    # Read instructions (now as tuples of feature_name and prompt)
    instructions = read_instructions(instruction_file)
    
    # Get list of feature names
    feature_names = [feature_name for feature_name, _ in instructions]
    
    # Combine all instructions into a single prompt
    combined_instruction = combine_instructions(instructions)
    logging.info(f"Combined instruction created ({len(instructions)} features):")
    logging.info(combined_instruction[:200] + "..." if len(combined_instruction) > 200 else combined_instruction)
    
    # Prepare results dataframe
    results = []
    
    # Process each image with the combined instruction
    total_iterations = len(image_paths)
    with tqdm(total=total_iterations, desc="Processing") as pbar:
        image_count = 0  # 增加一个计数器用于增量保存
        
        for img_path in image_paths:
            # 获取文件名，但移除扩展名
            img_name_with_ext = os.path.basename(img_path)
            img_name = os.path.splitext(img_name_with_ext)[0]  # 只保留不带扩展名的文件名
            
            logging.info(f"Processing image: {img_name}")
            
            # Process the image with combined instructions
            feature_results = process_image_with_combined_instructions(
                client, img_path, combined_instruction, feature_names, model
            )
            
            # Store results with image name without extension
            for feature_name, result in feature_results.items():
                results.append({
                    'image_name': "<" + img_name + ">",  # 不带扩展名的文件名
                    'feature_name': feature_name,
                    'result': result
                })
            
            # Update progress bar
            pbar.update(1)
            pbar.set_postfix(current_image=img_name)
            
            # 增量保存功能：每处理完一张图片后增加计数
            image_count += 1
            # 每处理25张图片保存一次临时结果
            if image_count % 25 == 0:
                try:
                    # 确保输出目录存在
                    output_dir = os.path.dirname(output_file)
                    if output_dir and not os.path.exists(output_dir):
                        os.makedirs(output_dir, exist_ok=True)
                        
                    # 创建临时结果DataFrame
                    temp_df = pd.DataFrame(results)
                    # 创建宽格式的临时DataFrame
                    temp_wide_df = temp_df.pivot(index='image_name', columns='feature_name', values='result')
                    temp_wide_df = temp_wide_df.reset_index()
                    temp_wide_df = temp_wide_df.rename(columns={'image_name': 'image_id'})
                    
                    # 保存中间结果，使用不同的文件名避免覆盖
                    temp_output_file = output_file.replace('.xlsx', f'_temp_{image_count}.xlsx')
                    temp_wide_df.to_excel(temp_output_file, index=False)
                    logging.info(f"Intermediate results saved to {temp_output_file} after processing {image_count} images")
                except Exception as e:
                    logging.error(f"Error saving intermediate results: {str(e)}")
            
            # Small delay to avoid rate limiting - shorter delay since we're making fewer API calls
            time.sleep(random.uniform(0.5, 1.0))
    
    # Convert results to DataFrame and save to Excel
    results_df = pd.DataFrame(results)
    
    # 创建宽格式的DataFrame（每行一个图片，每列一个特征）
    # 首先创建一个透视表
    wide_results_df = results_df.pivot(index='image_name', columns='feature_name', values='result')
    
    # 重置索引，将image_name变成第一列
    wide_results_df = wide_results_df.reset_index()
    
    # 重命名列名
    wide_results_df = wide_results_df.rename(columns={'image_name': 'image_id'})
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 保存宽格式的结果 - 确保文件名有正确的扩展名
    if not output_file.lower().endswith(('.xlsx', '.csv')):
        output_file = output_file + '.xlsx'  # 添加默认扩展名
    
    # 保存最终结果
    try:
        wide_results_df.to_excel(output_file, index=False)
        logging.info(f"Results saved to {output_file} in wide format")
    except Exception as e:
        # 如果Excel保存失败，尝试CSV格式
        csv_output = output_file.replace('.xlsx', '.csv')
        wide_results_df.to_csv(csv_output, index=False)
        logging.warning(f"Failed to save as Excel, results saved to {csv_output} instead. Error: {str(e)}")
    
    # OPTIONAL: Evaluate performance if ground truth file is provided
    if ground_truth_file and os.path.exists(ground_truth_file):
        logging.info(f"Evaluating performance against {ground_truth_file}")
        
        # 导入并使用calculate_metrics函数来计算性能指标
        from calculate_metrics import calculate_metrics
        
        # 首先保存wide_results_df到临时文件，然后调用calculate_metrics
        temp_results_file = output_file.replace('.xlsx', '_temp_for_metrics.xlsx')
        wide_results_df.to_excel(temp_results_file, index=False)
        
        # 调用calculate_metrics函数
        metrics_df = calculate_metrics(temp_results_file, ground_truth_file)
        
        # 清理临时文件
        try:
            os.remove(temp_results_file)
        except:
            pass
        
        # calculate_metrics函数会自动保存指标结果，所以我们只需要记录日志
        logging.info(f"Evaluation metrics have been calculated and saved by calculate_metrics function")
    else:
        logging.info("Skipping evaluation (no ground truth file provided)")
    
    logging.info("Processing completed successfully")

# Parse command line arguments if run directly
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process images with Qwen-VL model using combined instructions")
    parser.add_argument("--image_dir", default="data/test_data", help="Directory containing images")
    parser.add_argument("--instruction_file", default="instructions.txt", help="File containing instructions")
    parser.add_argument("--output_file", default="results_combined.xlsx", help="Output file for results")
    parser.add_argument("--ground_truth_file", default=None, help="Optional ground truth file for evaluation")
    parser.add_argument("--model", default="qwen-vl-max", help="Model to use")
    parser.add_argument("--api_key", default=os.getenv("DASHSCOPE_API_KEY", "your_api_key_here"), help="Dashscope API key")
    
    args = parser.parse_args()
    
    main(
        api_key=args.api_key,
        image_dir=args.image_dir,
        instruction_file=args.instruction_file,
        output_file=args.output_file,
        ground_truth_file=args.ground_truth_file,
        model=args.model
    )