import cv2
from dom import DOM
import os
import numpy as np
from PIL import Image, ImageStat
import math
from brisque import BRISQUE
import pandas as pd
import openpyxl
import logging
from datetime import datetime

# 设置日志配置
def setup_logging():
    """设置日志配置"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),  # 输出到终端
            logging.FileHandler('image_quality_processing.log', encoding='utf-8')  # 输出到文件
        ]
    )
    return logging.getLogger(__name__)

def test_image_reading(image_folder, max_test_images=10):
    """测试图片文件读取功能"""
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("开始图片文件读取测试")
    logger.info("=" * 60)
    
    if not os.path.exists(image_folder):
        logger.error(f"图片文件夹不存在: {image_folder}")
        return False
    
    # 获取所有图片文件
    image_files = []
    for filename in os.listdir(image_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            image_files.append(filename)
    
    logger.info(f"图片文件夹: {image_folder}")
    logger.info(f"找到 {len(image_files)} 个图片文件")
    
    if len(image_files) == 0:
        logger.warning("没有找到任何图片文件")
        return False
    
    # 测试前几个图片文件的读取
    test_count = min(max_test_images, len(image_files))
    logger.info(f"测试前 {test_count} 个图片文件的读取...")
    
    success_count = 0
    failed_files = []
    
    for i, filename in enumerate(image_files[:test_count]):
        full_path = os.path.join(image_folder, filename)
        try:
            # 尝试用PIL读取图片
            with Image.open(full_path) as img:
                width, height = img.size
                mode = img.mode
                logger.info(f"[{i+1}/{test_count}] ✅ {filename} - 尺寸: {width}x{height}, 模式: {mode}")
                success_count += 1
        except Exception as e:
            logger.error(f"[{i+1}/{test_count}] ❌ {filename} - 读取失败: {str(e)}")
            failed_files.append(filename)
    
    logger.info("=" * 60)
    logger.info(f"图片读取测试完成:")
    logger.info(f"  成功: {success_count}/{test_count}")
    logger.info(f"  失败: {len(failed_files)}")
    if failed_files:
        logger.warning(f"  失败的文件: {failed_files}")
    logger.info("=" * 60)
    
    return success_count == test_count

# sharpness method reference: https://github.com/umang-singhal/pydom "Sharpness Estimation for Document and Scene Images
class sharpness_metrics:
    def __init__(self, image_folder, target_filenames=None):
        self.image_folder = image_folder
        self.target_filenames = target_filenames
        self.logger = logging.getLogger(__name__)

    def process_images_in_folder(self):  # 添加 self 参数
        results = {
            "filename": [],
            "dom": [],
        }
        
        # 如果指定了目标文件名列表，只处理这些文件
        if self.target_filenames:
            # 获取文件夹中所有图片文件
            folder_images = [f for f in os.listdir(self.image_folder) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            # 匹配Excel中的ID与文件夹中的图片文件
            image_files = []
            for target_id in self.target_filenames:
                # 如果ID已经包含扩展名，直接匹配
                if target_id.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    if target_id in folder_images:
                        image_files.append(target_id)
                else:
                    # 如果ID不包含扩展名，尝试添加常见扩展名
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                        full_name = target_id + ext
                        if full_name in folder_images:
                            image_files.append(full_name)
                            break
            
            self.logger.info(f"根据Excel文件中的ID，匹配到 {len(image_files)} 个图片文件进行锐度计算...")
        else:
            # 获取所有图片文件
            image_files = [f for f in os.listdir(self.image_folder) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            self.logger.info(f"开始处理 {len(image_files)} 个图片的锐度计算...")
        
        processed_count = 0
        failed_count = 0

        for i, filename in enumerate(image_files):
            full_path = os.path.join(self.image_folder, filename)
            try:
                iqa = DOM()
                sharpness_value = iqa.get_sharpness(full_path)
                results["filename"].append(filename)
                results["dom"].append(sharpness_value)
                processed_count += 1
                
                if (i + 1) % 100 == 0:  # 每处理100个文件输出一次进度
                    self.logger.info(f"锐度计算进度: {i+1}/{len(image_files)} ({processed_count} 成功, {failed_count} 失败)")
                    
            except ValueError as e:
                self.logger.error(f"锐度计算失败 {filename}: {e}")
                failed_count += 1
            except Exception as e:
                self.logger.error(f"处理图片时出错 {filename}: {e}")
                failed_count += 1

        self.logger.info(f"锐度计算完成: 成功 {processed_count}, 失败 {failed_count}")
        return results

# contrast method reference: RMS contrast 
class contrast_metrics:
    def __init__(self, image_folder, target_filenames=None):
        self.image_folder = image_folder
        self.target_filenames = target_filenames
        self.logger = logging.getLogger(__name__)

    def process_images_in_folder(self):
        results = {
            "filename": [],
            "rms_contrast_grey": [],
        }
        
        # 如果指定了目标文件名列表，只处理这些文件
        if self.target_filenames:
            # 获取文件夹中所有图片文件
            folder_images = [f for f in os.listdir(self.image_folder) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            # 匹配Excel中的ID与文件夹中的图片文件
            image_files = []
            for target_id in self.target_filenames:
                # 如果ID已经包含扩展名，直接匹配
                if target_id.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    if target_id in folder_images:
                        image_files.append(target_id)
                else:
                    # 如果ID不包含扩展名，尝试添加常见扩展名
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                        full_name = target_id + ext
                        if full_name in folder_images:
                            image_files.append(full_name)
                            break
            
            self.logger.info(f"根据Excel文件中的ID，匹配到 {len(image_files)} 个图片文件进行对比度计算...")
        else:
            # 获取所有图片文件
            image_files = [f for f in os.listdir(self.image_folder) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            self.logger.info(f"开始处理 {len(image_files)} 个图片的对比度计算...")
        
        processed_count = 0
        failed_count = 0

        for i, filename in enumerate(image_files):
            full_path = os.path.join(self.image_folder, filename)
            try:
                img_color = cv2.imread(full_path)
                if img_color is None:
                    raise ValueError(f"Failed to load image: {filename}")
                
                # 转换为灰度图
                img_grey = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
                
                # 计算灰度图的 RMS contrast（即标准差）
                contrast_value_grey = np.std(img_grey)

                results["filename"].append(filename)
                results["rms_contrast_grey"].append(contrast_value_grey)
                processed_count += 1
                
                if (i + 1) % 100 == 0:  # 每处理100个文件输出一次进度
                    self.logger.info(f"对比度计算进度: {i+1}/{len(image_files)} ({processed_count} 成功, {failed_count} 失败)")

            except ValueError as e:
                self.logger.error(f"对比度计算失败 {filename}: {e}")
                failed_count += 1
            except Exception as e:
                self.logger.error(f"处理图片时出错 {filename}: {e}")
                failed_count += 1

        self.logger.info(f"对比度计算完成: 成功 {processed_count}, 失败 {failed_count}")
        return results

# brightness method reference: https://github.com/ashutoshraj/Brightness-Detection
class brightness_metrics:
    def __init__(self, image_folder, target_filenames=None):
        self.image_folder = image_folder
        self.target_filenames = target_filenames
        self.logger = logging.getLogger(__name__)

    def process_images_in_folder(self):
        results = {
            "filename": [],
            "brightness_level": [],
        }
        
        # 如果指定了目标文件名列表，只处理这些文件
        if self.target_filenames:
            # 获取文件夹中所有图片文件
            folder_images = [f for f in os.listdir(self.image_folder) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            # 匹配Excel中的ID与文件夹中的图片文件
            image_files = []
            for target_id in self.target_filenames:
                # 如果ID已经包含扩展名，直接匹配
                if target_id.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    if target_id in folder_images:
                        image_files.append(target_id)
                else:
                    # 如果ID不包含扩展名，尝试添加常见扩展名
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                        full_name = target_id + ext
                        if full_name in folder_images:
                            image_files.append(full_name)
                            break
            
            self.logger.info(f"根据Excel文件中的ID，匹配到 {len(image_files)} 个图片文件进行亮度计算...")
        else:
            # 获取所有图片文件
            image_files = [f for f in os.listdir(self.image_folder) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            self.logger.info(f"开始处理 {len(image_files)} 个图片的亮度计算...")
        
        processed_count = 0
        failed_count = 0

        for i, filename in enumerate(image_files):
            full_path = os.path.join(self.image_folder, filename)
            try:
                image = Image.open(full_path)
                
                # 使用新的重采样方法替代 ANTIALIAS
                try:
                    # 对于 Pillow 9.0.0 及更高版本
                    image = image.resize((1280, 720), Image.Resampling.LANCZOS)
                except AttributeError:
                    # 对于较旧版本的 Pillow
                    image = image.resize((1280, 720), Image.LANCZOS if hasattr(Image, 'LANCZOS') else Image.ANTIALIAS)

                brightness = self.calculate_brightness_level(image)

                results["filename"].append(filename)
                results["brightness_level"].append(brightness)
                processed_count += 1
                
                if (i + 1) % 100 == 0:  # 每处理100个文件输出一次进度
                    self.logger.info(f"亮度计算进度: {i+1}/{len(image_files)} ({processed_count} 成功, {failed_count} 失败)")

            except Exception as e:
                self.logger.error(f"亮度计算失败 {filename}: {e}")
                failed_count += 1

        self.logger.info(f"亮度计算完成: 成功 {processed_count}, 失败 {failed_count}")
        return results

    @staticmethod
    def calculate_brightness_level(image):
        levels = np.linspace(0, 255, num=10)
        image_stats = ImageStat.Stat(image)
        r, g, b = image_stats.mean
        brightness_value = math.sqrt(0.299 * r**2 + 0.587 * g**2 + 0.114 * b**2)
        #brightness_level = np.digitize(brightness_value, levels, right=True)
        return brightness_value
    
class brisque_metrics:
    def __init__(self, image_folder, target_filenames=None):
        self.image_folder = image_folder
        self.target_filenames = target_filenames
        self.logger = logging.getLogger(__name__)

    def process_images_in_folder(self):
        results = {
            "filename": [],
            "brisque_score": [],
        }
        
        # 如果指定了目标文件名列表，只处理这些文件
        if self.target_filenames:
            # 获取文件夹中所有图片文件
            folder_images = [f for f in os.listdir(self.image_folder) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            # 匹配Excel中的ID与文件夹中的图片文件
            image_files = []
            for target_id in self.target_filenames:
                # 如果ID已经包含扩展名，直接匹配
                if target_id.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    if target_id in folder_images:
                        image_files.append(target_id)
                else:
                    # 如果ID不包含扩展名，尝试添加常见扩展名
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                        full_name = target_id + ext
                        if full_name in folder_images:
                            image_files.append(full_name)
                            break
            
            self.logger.info(f"根据Excel文件中的ID，匹配到 {len(image_files)} 个图片文件进行BRISQUE质量计算...")
        else:
            # 获取所有图片文件
            image_files = [f for f in os.listdir(self.image_folder) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            self.logger.info(f"开始处理 {len(image_files)} 个图片的BRISQUE质量计算...")
        
        processed_count = 0
        failed_count = 0

        for i, filename in enumerate(image_files):
            full_path = os.path.join(self.image_folder, filename)
            try:
                image = cv2.imread(full_path)
                if image is None:
                    raise ValueError(f"Failed to load image: {filename}")

                obj = BRISQUE(url = False)
                score = obj.score(image)

                results["filename"].append(filename)
                results["brisque_score"].append(round(score, 2))
                processed_count += 1
                
                if (i + 1) % 100 == 0:  # 每处理100个文件输出一次进度
                    self.logger.info(f"BRISQUE计算进度: {i+1}/{len(image_files)} ({processed_count} 成功, {failed_count} 失败)")

            except Exception as e:
                self.logger.error(f"BRISQUE计算失败 {filename}: {e}")
                failed_count += 1

        self.logger.info(f"BRISQUE计算完成: 成功 {processed_count}, 失败 {failed_count}")
        return results

if __name__ == "__main__":
    # 初始化日志
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info("图片质量分析程序启动")
    logger.info(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    
    # 读取Excel文件路径
    excel_file_path = "data/image_data/final_data_result/final_anti_vaping_data.xlsx"
    image_folder = "data/image_data/image/anti_vaping"
    
    logger.info(f"Excel文件路径: {excel_file_path}")
    logger.info(f"图片文件夹路径: {image_folder}")
    
    # 检查Excel文件是否存在
    if not os.path.exists(excel_file_path):
        logger.error(f"Excel文件不存在: {excel_file_path}")
        exit()
    
    # 检查图片文件夹是否存在
    if not os.path.exists(image_folder):
        logger.error(f"图片文件夹不存在: {image_folder}")
        exit()
    elif not os.path.isdir(image_folder):
        logger.error(f"路径不是文件夹: {image_folder}")
        exit()
    
    # 执行图片文件读取测试
    logger.info("执行图片文件读取测试...")
    test_success = test_image_reading(image_folder, max_test_images=20)
    
    if not test_success:
        logger.error("图片文件读取测试失败，程序终止")
        exit()
    
    logger.info("图片文件读取测试通过，继续执行主程序...")
    
    try:
        # 读取Excel文件
        logger.info(f"正在读取Excel文件: {excel_file_path}")
        df = pd.read_excel(excel_file_path)
        logger.info(f"成功读取Excel文件，共{len(df)}行数据")
        
        # 获取文件名列表（从Excel文件的id列获取）
        if 'id' in df.columns:
            filenames = df['id'].tolist()
            logger.info(f"从Excel文件中获取到{len(filenames)}个文件名")
        else:
            logger.warning("Excel文件中没有找到'id'列")
            # 如果没有id列，则从图片文件夹获取
            filenames = [f for f in os.listdir(image_folder) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            logger.info(f"从图片文件夹中获取到{len(filenames)}个文件名")
        
        # 使用原始DataFrame作为基础，而不是创建新的
        results_df = df.copy()
        logger.info(f"使用原始Excel文件作为基础，包含列: {list(df.columns)}")
        
        # 计算sharpness metrics
        logger.info("开始计算锐度指标...")
        sharpness_metrics_obj = sharpness_metrics(image_folder, filenames)
        sharpness_results = sharpness_metrics_obj.process_images_in_folder()
        
        # 计算contrast metrics
        logger.info("开始计算对比度指标...")
        contrast_metrics_obj = contrast_metrics(image_folder, filenames)
        contrast_results = contrast_metrics_obj.process_images_in_folder()
        
        # 计算brightness metrics
        logger.info("开始计算亮度指标...")
        brightness_obj = brightness_metrics(image_folder, filenames)
        brightness_results = brightness_obj.process_images_in_folder()
        
        # 计算brisque metrics
        logger.info("开始计算BRISQUE质量指标...")
        brisque_metric_obj = brisque_metrics(image_folder, filenames)
        brisque_results = brisque_metric_obj.process_images_in_folder()
        
        # 将结果合并到DataFrame中
        logger.info("开始合并所有指标结果...")
        
        # 创建临时DataFrame来存储各个指标的结果
        temp_dfs = []
        
        # Sharpness结果
        if sharpness_results['filename']:
            sharpness_df = pd.DataFrame(sharpness_results)
            temp_dfs.append(sharpness_df)
        
        # Contrast结果
        if contrast_results['filename']:
            contrast_df = pd.DataFrame(contrast_results)
            temp_dfs.append(contrast_df)
        
        # Brightness结果
        if brightness_results['filename']:
            brightness_df = pd.DataFrame(brightness_results)
            temp_dfs.append(brightness_df)
        
        # Brisque结果
        if brisque_results['filename']:
            brisque_df = pd.DataFrame(brisque_results)
            temp_dfs.append(brisque_df)
        
        # 合并所有结果
        if temp_dfs:
            # 使用id作为key进行合并
            for temp_df in temp_dfs:
                # 将临时DataFrame中的filename列重命名为id列
                if 'filename' in temp_df.columns:
                    temp_df = temp_df.rename(columns={'filename': 'id'})
                
                # 创建匹配映射：Excel中的ID -> 实际文件名
                id_to_filename = {}
                folder_images = [f for f in os.listdir(image_folder) 
                               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
                
                for excel_id in results_df['id']:
                    if excel_id.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                        if excel_id in folder_images:
                            id_to_filename[excel_id] = excel_id
                    else:
                        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                            full_name = excel_id + ext
                            if full_name in folder_images:
                                id_to_filename[excel_id] = full_name
                                break
                
                # 只合并质量指标列，保留原始数据
                quality_columns = [col for col in temp_df.columns if col != 'id']
                for col in quality_columns:
                    # 创建从实际文件名到质量值的映射
                    filename_to_value = temp_df.set_index('id')[col].to_dict()
                    
                    # 为每个Excel ID找到对应的质量值
                    values = []
                    for excel_id in results_df['id']:
                        actual_filename = id_to_filename.get(excel_id)
                        if actual_filename and actual_filename in filename_to_value:
                            values.append(filename_to_value[actual_filename])
                        else:
                            values.append(None)
                    
                    results_df[col] = values
        
        # 保存结果到Excel文件（避免覆盖原文件）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file_path = f"data/image_data/final_data_result/final_anti_vaping_data_with_quality_{timestamp}.xlsx"
        logger.info(f"正在保存结果到: {output_file_path}")
        
        # 确保输出目录存在
        output_dir = os.path.dirname(output_file_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logger.info(f"创建输出目录: {output_dir}")
        
        # 保存到Excel文件
        with pd.ExcelWriter(output_file_path, engine='openpyxl') as writer:
            # 保存包含质量指标的完整数据
            results_df.to_excel(writer, sheet_name='Data_with_Quality', index=False)
            
            # 添加统计信息sheet
            stats_data = []
            for col in results_df.columns:
                if col != 'id':
                    stats_data.append({
                        'Metric': col,
                        'Count': results_df[col].count(),
                        'Mean': results_df[col].mean(),
                        'Std': results_df[col].std(),
                        'Min': results_df[col].min(),
                        'Max': results_df[col].max()
                    })
            
            stats_df = pd.DataFrame(stats_data)
            stats_df.to_excel(writer, sheet_name='Quality_Statistics', index=False)
        
        logger.info("=" * 80)
        logger.info("程序执行完成!")
        logger.info(f"结果已成功保存到: {output_file_path}")
        logger.info(f"共处理了{len(results_df)}张图片")
        logger.info(f"包含的指标: {[col for col in results_df.columns if col != 'id']}")
        logger.info("=" * 80)
        
        # 显示前几行结果
        logger.info("前5行结果预览:")
        logger.info(f"\n{results_df.head()}")
        
    except Exception as e:
        logger.error(f"处理过程中出现错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
