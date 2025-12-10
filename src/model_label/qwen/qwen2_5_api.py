from openai import OpenAI
import os
import base64
import pandas as pd
import glob
from tqdm import tqdm
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging
import argparse  # 添加命令行参数支持
import random
import sys
import numpy as np  # 添加numpy导入，用于新的evaluate_performance函数
import re  # 添加正则表达式模块导入


# Configure logging - 修改这部分代码
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        # 为控制台输出指定编码
        logging.StreamHandler(sys.stdout),  # 使用stdout而不是默认stderr
        logging.FileHandler('qwen_evaluation.log', encoding='utf-8')  # 为文件明确指定utf-8编码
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
# Supports both single-line and multi-line formats:
# 1. feature_name: single line prompt
# 2. feature_name: '''multi-line prompt'''
def read_instructions(instruction_file):
    instructions = []
    
    with open(instruction_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split content by lines for processing
    lines = content.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        
        # Skip empty lines and comments
        if not line or line.startswith('#'):
            i += 1
            continue
        
        # Check if line contains a colon (feature definition)
        if ':' in line:
            parts = line.split(':', 1)
            feature_name = parts[0].strip()
            prompt_part = parts[1].strip()
            
            # Check if prompt starts with triple quotes
            if prompt_part.startswith("'''"):
                # Multi-line prompt case
                if prompt_part.endswith("'''") and len(prompt_part) > 6:
                    # Single line with triple quotes: feature_name: '''prompt'''
                    prompt = prompt_part[3:-3].strip()
                    instructions.append((feature_name, prompt))
                else:
                    # Multi-line case: feature_name: '''
                    # Continue reading until we find the closing '''
                    prompt_lines = []
                    
                    # Remove the opening ''' from the first line
                    first_line = prompt_part[3:].strip()
                    if first_line:
                        prompt_lines.append(first_line)
                    
                    i += 1
                    found_closing = False
                    
                    while i < len(lines):
                        current_line = lines[i].rstrip()  # Keep leading spaces, remove trailing
                        
                        if current_line.endswith("'''"):
                            # Found closing triple quotes
                            # Remove the closing ''' and add the line (if not empty)
                            final_line = current_line[:-3].rstrip()
                            if final_line:
                                prompt_lines.append(final_line)
                            found_closing = True
                            break
                        else:
                            prompt_lines.append(current_line)
                        
                        i += 1
                    
                    if found_closing:
                        # Join all lines with spaces to create a single line prompt
                        prompt = ' '.join(prompt_lines).strip()
                        instructions.append((feature_name, prompt))
                    else:
                        logging.warning(f"Unclosed triple quotes for feature '{feature_name}', skipping")
            else:
                # Single line prompt case
                instructions.append((feature_name, prompt_part))
        else:
            # Line without colon, treat as unknown feature
            logging.warning(f"Line without colon found: '{line}', skipping")
        
        i += 1
    
    logging.info(f"Loaded {len(instructions)} instructions from: {instruction_file}")
    return instructions

# Function to process a single image with a single instruction
def process_image_with_instruction(client, image_path, feature_name, instruction, model="qwen-vl-max", max_retries=5, base_wait_time=2):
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
Your job is to evaluate the presence of specific features in images based on clearly defined binary and categorical criteria. You must answer strictly with 1 or 0 (or defined category labels), and never provide explanations or reasoning in your output. Focus only on the visible content of the image and do not infer meaning beyond what is visually present. For attributes related to objects like food, beverage, plants, or animals, do not include packaging, logos, or images printed on vaping products.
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
                            {"type": "text", "text": instruction},
                        ],
                    }
                ],
            )
            return completion.choices[0].message.content
        except Exception as e:
            retries += 1
            
            # 获取更详细的错误信息
            error_type = type(e).__name__
            error_message = str(e)
            
            # 尝试提取HTTP状态码和更多错误详情
            status_code = None
            error_code = None
            detailed_error = error_message
            
            # 检查是否是OpenAI API错误
            if hasattr(e, 'response'):
                try:
                    response = e.response
                    if hasattr(response, 'status_code'):
                        status_code = response.status_code
                    if hasattr(response, 'json'):
                        error_json = response.json()
                        if 'error' in error_json:
                            error_details = error_json['error']
                            error_code = error_details.get('code', 'unknown')
                            detailed_error = error_details.get('message', error_message)
                except:
                    pass
            
            # 检查是否是httpx或requests错误
            if hasattr(e, 'response') and e.response is not None:
                try:
                    status_code = e.response.status_code
                except:
                    pass
            
            # 构建详细的错误信息
            error_details = f"{error_type}: {detailed_error}"
            if status_code:
                error_details += f" (HTTP {status_code})"
            if error_code:
                error_details += f" [Code: {error_code}]"
            
            # 检查是否是速率限制错误
            if "429" in error_message or "Too Many Requests" in error_message or status_code == 429:
                # 指数退避等待时间，随着重试次数增加而增加
                wait_time = base_wait_time * (2 ** (retries - 1)) + random.uniform(0, 1)
                logging.warning(f"Rate limit exceeded. Retrying in {wait_time:.2f} seconds... (Attempt {retries}/{max_retries}) - {error_details}")
                time.sleep(wait_time)
            else:
                # 其他类型的错误直接报告
                logging.error(f"Error processing image {image_path} with feature '{feature_name}': {error_details}")
                if retries > max_retries:
                    return f"ERROR: {error_details}"
                else:
                    # 非速率限制错误也进行短暂等待后重试
                    wait_time = base_wait_time + random.uniform(0, 1)
                    logging.warning(f"Retrying in {wait_time:.2f} seconds... (Attempt {retries}/{max_retries})")
                    time.sleep(wait_time)
                
    # 达到最大重试次数后仍然失败
    logging.error(f"Failed after {max_retries} retries for image {image_path} with feature '{feature_name}'. Last error: {error_details if 'error_details' in locals() else 'Unknown error'}")
    return f"ERROR: Maximum retries exceeded - {error_details if 'error_details' in locals() else 'Unknown error'}"

# Function to evaluate model performance - only used if ground truth file is provided
# 新的改进版evaluate_performance函数，处理混合数据类型的问题
def evaluate_performance(results_wide_df, ground_truth_file):
    try:
        # Load ground truth data
        gt_df = pd.read_excel(ground_truth_file) if ground_truth_file.endswith('.xlsx') else pd.read_csv(ground_truth_file)
        
        # 确保列名一致：将ground truth的第一列改名为image_id（如果需要）
        if 'image_name' in gt_df.columns and 'image_id' not in gt_df.columns:
            gt_df = gt_df.rename(columns={'image_name': 'image_id'})
        
        # 获取特征列（排除image_id列）
        feature_columns = [col for col in results_wide_df.columns if col != 'image_id']
        
        # 初始化存储评估指标的字典
        metrics = {}
        
        # 对每个特征进行评估
        for feature in feature_columns:
            if feature not in gt_df.columns:
                logging.warning(f"Feature '{feature}' not found in ground truth file, skipping evaluation")
                continue
                
            # 按image_id合并预测和真值
            merged_data = pd.merge(
                results_wide_df[['image_id', feature]], 
                gt_df[['image_id', feature]], 
                on='image_id', 
                how='inner',
                suffixes=('_pred', '_true')
            )
            
            # 跳过空值和异常值
            valid_rows = merged_data.dropna(subset=[f'{feature}_pred', f'{feature}_true'])
            
            if len(valid_rows) == 0:
                logging.warning(f"No valid data for feature '{feature}', skipping evaluation")
                metrics[feature] = {'error': 'No valid data for evaluation'}
                continue
            
            # 尝试转换预测值为数值，处理混合类型
            try:
                # 创建处理多种数据类型的数值转换函数
                def convert_to_numeric(value):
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
                
                # 对预测值和真值应用转换
                y_true_raw = valid_rows[f'{feature}_true'].values
                y_pred_raw = valid_rows[f'{feature}_pred'].values
                
                y_true = np.array([convert_to_numeric(val) for val in y_true_raw])
                y_pred = np.array([convert_to_numeric(val) for val in y_pred_raw])
                
                # 转换后移除NaN值
                mask = ~(np.isnan(y_true) | np.isnan(y_pred))
                y_true = y_true[mask]
                y_pred = y_pred[mask]
                
                if len(y_true) == 0:
                    logging.warning(f"No valid numeric data for feature '{feature}' after conversion")
                    metrics[feature] = {'error': 'No valid numeric data after conversion'}
                    continue
                
                # 记录有效数据的值分布，帮助调试
                unique_true = np.unique(y_true)
                unique_pred = np.unique(y_pred)
                logging.info(f"Feature '{feature}': true values {unique_true}, predicted values {unique_pred}")
                
                # 计算指标(使用weighted平均)
                try:
                    metrics[feature] = {
                        'accuracy': accuracy_score(y_true, y_pred),
                        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
                        'samples_evaluated': len(y_true),
                        'original_samples': len(valid_rows)
                    }
                except Exception as e:
                    # 尝试强制将数据转换为整数类型，再次计算
                    try:
                        logging.warning(f"First attempt failed for '{feature}', trying with integer conversion")
                        y_true_int = y_true.astype(int)
                        y_pred_int = y_pred.astype(int)
                        metrics[feature] = {
                            'accuracy': accuracy_score(y_true_int, y_pred_int),
                            'precision': precision_score(y_true_int, y_pred_int, average='weighted', zero_division=0),
                            'recall': recall_score(y_true_int, y_pred_int, average='weighted', zero_division=0),
                            'f1': f1_score(y_true_int, y_pred_int, average='weighted', zero_division=0),
                            'samples_evaluated': len(y_true_int),
                            'original_samples': len(valid_rows),
                            'note': 'Forced integer conversion'
                        }
                    except Exception as e2:
                        logging.error(f"Error calculating metrics for feature '{feature}': {str(e)}, second attempt: {str(e2)}")
                        metrics[feature] = {'error': f"{str(e)}; second attempt: {str(e2)}"}
                
            except Exception as e:
                logging.error(f"Error calculating metrics for feature '{feature}': {str(e)}")
                metrics[feature] = {'error': str(e)}
        
        return metrics
    except Exception as e:
        logging.error(f"Error evaluating performance: {str(e)}")
        return {'error': str(e)}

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
    output_file="results.xlsx",
    ground_truth_file=None,  # Optional: set to None to skip evaluation
    model="qwen-vl-max"
):
    """
    Process images with instructions using the Qwen-VL model.
    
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
    
    # Prepare results dataframe
    results = []
    
    # Process each image with each instruction
    total_iterations = len(image_paths) * len(instructions)
    with tqdm(total=total_iterations, desc="Processing") as pbar:
        image_count = 0  # 增加一个计数器用于增量保存
        
        for img_path in image_paths:
            # 获取文件名，但移除扩展名
            img_name_with_ext = os.path.basename(img_path)
            img_name = os.path.splitext(img_name_with_ext)[0]  # 只保留不带扩展名的文件名
            
            logging.info(f"Processing image: {img_name}")
            
            for feature_name, instruction in instructions:
                # 根据是否包含中文选择合适的日志显示方式
                if contains_chinese(instruction):
                    # 对于中文提示，仅显示占位符
                    logging.info(f"  Applying feature '{feature_name}': [Chinese prompt]...")
                else:
                    # 对于英文提示，可以直接显示内容
                    logging.info(f"  Applying feature '{feature_name}': {instruction[:50]}...")
                
                # Process the image
                result = process_image_with_instruction(client, img_path, feature_name, instruction, model)
                
                # Store result with image name without extension
                results.append({
                    'image_name': img_name,  # 不带扩展名的文件名
                    'feature_name': feature_name,
                    'instruction': instruction,
                    'result': result
                })
                
                # Update progress bar
                pbar.update(1)
                pbar.set_postfix(current_image=img_name, feature=feature_name)
                
                # Small delay to avoid rate limiting
                time.sleep(random.uniform(1.0, 2.0))  # 更保守的延迟，在1-2秒之间随机
            
            # 增量保存功能：每处理完一张图片后增加计数
            image_count += 1
            # 每处理100张图片保存一次临时结果
            if image_count % 100 == 0:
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
        # 注意这里传入的是宽格式的DataFrame
        metrics = evaluate_performance(wide_results_df, ground_truth_file)
        
        # Save metrics to Excel
        metrics_file = output_file.replace('.xlsx', '_metrics.xlsx')
        
        # Convert metrics dictionary to DataFrame
        metrics_rows = []
        for feature, scores in metrics.items():
            if feature == 'error':  # 跳过整体错误
                continue
            row = {'feature_name': feature}
            row.update(scores)
            metrics_rows.append(row)
        
        # 保存评估指标
        try:
            pd.DataFrame(metrics_rows).to_excel(metrics_file, index=False)
            logging.info(f"Evaluation metrics saved to {metrics_file}")
        except Exception as e:
            # 如果Excel保存失败，尝试CSV格式
            csv_metrics = metrics_file.replace('.xlsx', '.csv')
            pd.DataFrame(metrics_rows).to_csv(csv_metrics, index=False)
            logging.warning(f"Failed to save metrics as Excel, saved to {csv_metrics} instead. Error: {str(e)}")
    else:
        logging.info("Skipping evaluation (no ground truth file provided)")
    
    logging.info("Processing completed successfully")

# Parse command line arguments if run directly
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process images with Qwen-VL model")
    parser.add_argument("--image_dir", default="data/test_data", help="Directory containing images")
    parser.add_argument("--instruction_file", default="instructions.txt", help="File containing instructions")
    parser.add_argument("--output_file", default="results.xlsx", help="Output file for results")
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