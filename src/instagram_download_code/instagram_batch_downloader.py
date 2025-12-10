#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Instagram批量下载主程序
从Excel/CSV文件中读取URL列表，批量下载Instagram帖子图片和数据
支持自定义下载目录、进度显示、错误处理等功能
"""

import time
import sys
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional

# 动态导入Instagram爬虫模块
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("instagram_scraper", "download_images_0903.py")
    instagram_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instagram_module)
    InstagramScraper = instagram_module.InstagramScraper
    InstagramPost = instagram_module.InstagramPost
    print("✅ 成功导入Instagram爬虫模块")
except Exception as e:
    print(f"❌ 导入Instagram爬虫模块失败: {e}")
    print("💡 请确保 download_images_0903.py 文件存在于当前目录")
    sys.exit(1)


class InstagramBatchDownloader:
    """Instagram批量下载器 - 从文件读取URL列表并批量下载"""
    
    def __init__(self, download_dir: str = "@0903", delay: float = 5.0, enable_selenium: bool = False):
        """
        初始化批量下载器
        
        Args:
            download_dir: 下载目录
            delay: 请求间隔时间（秒），防止被封IP
            enable_selenium: 是否启用Selenium备选方案
        """
        self.download_dir = Path(download_dir)
        self.delay = delay
        self.enable_selenium = enable_selenium
        self.scraper = InstagramScraper(download_dir=str(self.download_dir), enable_selenium=enable_selenium)
        self.results = []
        self.original_df = None  # 保存原始DataFrame
        self.input_file_path = None  # 保存输入文件路径
        
        # 确保下载目录存在
        self.download_dir.mkdir(exist_ok=True)
        print(f"📁 下载目录: {self.download_dir.absolute()}")
        
        if enable_selenium:
            print("🌟 Selenium备选方案已启用")
    
    def read_urls_from_file(self, file_path: str, url_column: str = 'URL') -> List[str]:
        """
        从Excel或CSV文件中读取URL列表
        
        Args:
            file_path: 文件路径（支持.xlsx, .xls, .csv格式）
            url_column: URL列的列名（默认为'URL'）
            
        Returns:
            URL列表
        """
        try:
            file_path = Path(file_path)
            self.input_file_path = file_path  # 保存文件路径
            
            if not file_path.exists():
                print(f"❌ 错误: 文件不存在 - {file_path}")
                return []
            
            print(f"📖 正在读取文件: {file_path}")
            
            # 根据文件扩展名选择读取方法
            if file_path.suffix.lower() in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
                print(f"✅ 成功读取Excel文件，共 {len(df)} 行数据")
            elif file_path.suffix.lower() == '.csv':
                # 尝试多种编码
                encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
                df = None
                
                for encoding in encodings:
                    try:
                        df = pd.read_csv(file_path, encoding=encoding)
                        print(f"✅ 成功读取CSV文件（编码: {encoding}），共 {len(df)} 行数据")
                        break
                    except UnicodeDecodeError:
                        continue
                
                if df is None:
                    print(f"❌ 错误: 无法读取CSV文件，尝试了多种编码格式")
                    return []
            else:
                print(f"❌ 错误: 不支持的文件格式 - {file_path.suffix}")
                return []
            
            # 检查URL列是否存在
            if url_column not in df.columns:
                print(f"❌ 错误: 找不到列 '{url_column}'")
                print(f"📋 可用列: {list(df.columns)}")
                return []
            
            # 保存原始DataFrame
            self.original_df = df.copy()
            
            # 提取URL并清理
            urls = df[url_column].dropna().astype(str).tolist()
            
            # 过滤有效的Instagram URL
            valid_urls = []
            for url in urls:
                url = url.strip()
                if self._is_valid_instagram_url(url):
                    valid_urls.append(url)
                elif url and url != 'nan':
                    print(f"⚠️  跳过无效URL: {url}")
            
            print(f"✅ 找到 {len(valid_urls)} 个有效的Instagram URL")
            return valid_urls
            
        except Exception as e:
            print(f"❌ 读取文件时发生错误: {e}")
            return []
    
    def _is_valid_instagram_url(self, url: str) -> bool:
        """验证Instagram URL的有效性"""
        try:
            if not url or not isinstance(url, str):
                return False
            
            from urllib.parse import urlparse
            parsed = urlparse(url)
            return (parsed.netloc in ['www.instagram.com', 'instagram.com'] and 
                    '/p/' in parsed.path)
        except Exception:
            return False
    
    def download_from_urls(self, urls: List[str]) -> Dict[str, any]:
        """
        批量下载Instagram帖子
        
        Args:
            urls: Instagram URL列表
            
        Returns:
            下载结果统计
        """
        total_urls = len(urls)
        successful_downloads = 0
        failed_downloads = 0
        downloaded_images = 0
        
        print(f"\n🚀 开始批量下载 {total_urls} 个Instagram帖子")
        print("=" * 60)
        
        for i, url in enumerate(urls, 1):
            try:
                print(f"\n📥 [{i}/{total_urls}] 正在处理: {url}")
                
                # 下载帖子
                post = self.scraper.scrape_post(url)
                
                if post and post.actual_downloaded_images > 0:
                    successful_downloads += 1
                    downloaded_images += post.actual_downloaded_images
                    self.results.append(post)
                    
                    print(f"✅ 成功下载!")
                    print(f"   👤 用户: {post.username}")
                    print(f"   📝 Caption: {post.caption[:50]}...")
                    print(f"   ❤️  点赞: {post.likes_count}")
                    print(f"   💬 评论: {post.comments_count}")
                    print(f"   🖼️  图片: {post.actual_downloaded_images}/{len(post.image_urls)} 张实际下载")
                elif post and post.actual_downloaded_images == 0:
                    failed_downloads += 1
                    print(f"❌ 下载失败 - 获取到数据但图片下载失败 (HTTP 403)")
                    print(f"   👤 用户: {post.username}")
                    print(f"   📝 Caption: {post.caption[:50]}...")
                    print(f"   🖼️  图片: 0/{len(post.image_urls)} 张下载成功")
                else:
                    failed_downloads += 1
                    print(f"❌ 下载失败 - 无法获取帖子数据")
                
                # 显示进度
                success_rate = (successful_downloads / i) * 100
                print(f"📊 当前进度: {i}/{total_urls} ({success_rate:.1f}% 成功率)")
                
                # 添加延迟（除了最后一个）
                if i < total_urls:
                    # 动态调整延迟时间 - 失败后增加延迟
                    current_delay = self.delay
                    if failed_downloads > 0:
                        # 失败越多，延迟越长
                        failure_ratio = failed_downloads / i
                        if failure_ratio > 0.5:  # 失败率超过50%
                            current_delay = self.delay * 2
                            print(f"⚠️  检测到高失败率({failure_ratio:.1%})，增加延迟到 {current_delay} 秒")
                        elif failure_ratio > 0.3:  # 失败率超过30%
                            current_delay = self.delay * 1.5
                            print(f"⚠️  失败率较高({failure_ratio:.1%})，延迟调整到 {current_delay} 秒")
                    
                    print(f"⏳ 等待 {current_delay} 秒避免被限制...")
                    time.sleep(current_delay)
                    
            except KeyboardInterrupt:
                print(f"\n⏹️  用户中断下载，已处理 {i-1}/{total_urls} 个URL")
                break
            except Exception as e:
                failed_downloads += 1
                print(f"❌ 处理URL时发生错误: {e}")
        
        # 生成下载报告
        results = {
            'total_urls': total_urls,
            'successful_downloads': successful_downloads,
            'failed_downloads': failed_downloads,
            'downloaded_images': downloaded_images,
            'success_rate': (successful_downloads / total_urls * 100) if total_urls > 0 else 0,
            'download_dir': str(self.download_dir.absolute())
        }
        
        self._save_download_report(results)
        return results
    
    def _save_download_report(self, results: Dict[str, any]):
        """保存下载报告"""
        try:
            # 创建详细报告
            report_file = self.download_dir / "download_report.json"
            
            detailed_results = {
                'summary': results,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'posts': [
                    {
                        'post_id': post.post_id,
                        'username': post.username,
                        'url': post.post_url,
                        'likes': post.likes_count,
                        'comments': post.comments_count,
                        'images_count': len(post.image_urls)
                    }
                    for post in self.results
                ]
            }
            
            import json
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(detailed_results, f, ensure_ascii=False, indent=2)
            
            print(f"\n📋 下载报告已保存: {report_file}")
            
        except Exception as e:
            print(f"⚠️  保存下载报告失败: {e}")
    
    def save_enhanced_excel(self, output_file: str = None, url_column: str = 'URL'):
        """
        将下载的metadata数据添加到原始Excel文件中并保存为新文件
        
        Args:
            output_file: 输出文件名，如果为None则自动生成
            url_column: URL列的列名
        """
        try:
            if self.original_df is None:
                print("❌ 错误: 没有原始数据，请先读取文件")
                return
            
            if not self.results:
                print("❌ 错误: 没有下载结果，请先执行下载")
                return
            
            # 创建结果字典，以URL为键
            results_dict = {}
            for post in self.results:
                results_dict[post.post_url] = {
                    'username': post.username,
                    'caption': post.caption,
                    'likes_count': post.likes_count,
                    'comments_count': post.comments_count,
                    'images_count': len(post.image_urls),
                    'post_id': post.post_id,
                    'download_timestamp': post.timestamp
                }
            
            # 复制原始DataFrame
            enhanced_df = self.original_df.copy()
            
            # 添加新列
            new_columns = ['username', 'caption', 'likes_count', 'comments_count', 'images_count', 'post_id', 'download_timestamp']
            for col in new_columns:
                enhanced_df[col] = None
            
            # 填充数据
            for idx, row in enhanced_df.iterrows():
                url = str(row[url_column]).strip()
                if url in results_dict:
                    result = results_dict[url]
                    for col in new_columns:
                        enhanced_df.at[idx, col] = result[col]
                else:
                    # 如果URL没有下载成功，标记为失败
                    enhanced_df.at[idx, 'username'] = 'FAILED'
            
            # 生成输出文件名
            if output_file is None:
                if self.input_file_path:
                    # 基于输入文件名生成输出文件名
                    stem = self.input_file_path.stem
                    suffix = self.input_file_path.suffix
                    timestamp = time.strftime('%Y%m%d_%H%M%S')
                    output_file = f"{stem}_enhanced_{timestamp}{suffix}"
                else:
                    timestamp = time.strftime('%Y%m%d_%H%M%S')
                    output_file = f"instagram_enhanced_{timestamp}.xlsx"
            
            output_path = self.download_dir / output_file
            
            # 保存增强的Excel文件
            if output_path.suffix.lower() in ['.xlsx', '.xls']:
                enhanced_df.to_excel(output_path, index=False, engine='openpyxl')
            else:
                enhanced_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            
            print(f"📊 增强Excel文件已保存: {output_path.absolute()}")
            print(f"📋 新增列: {', '.join(new_columns)}")
            print(f"✅ 成功匹配 {len([r for r in self.results])} 行数据")
            
            return str(output_path.absolute())
            
        except Exception as e:
            print(f"❌ 保存增强Excel文件失败: {e}")
            import traceback
            traceback.print_exc()
            return None


def create_sample_csv():
    """创建示例CSV文件"""
    sample_data = {
        'URL': [
            'https://www.instagram.com/p/DNqxMYNyxPu/',
            'https://www.instagram.com/p/另一个帖子ID/',
            'https://www.instagram.com/p/第三个帖子ID/',
        ],
        '备注': ['示例帖子1', '示例帖子2', '示例帖子3']
    }
    
    df = pd.DataFrame(sample_data)
    sample_file = Path('instagram_urls_sample.csv')
    df.to_csv(sample_file, index=False, encoding='utf-8-sig')
    
    print(f"📝 已创建示例CSV文件: {sample_file}")
    print("请编辑此文件，添加您要下载的Instagram URL")


def main():
    """主函数 - 处理命令行参数并执行批量下载"""
    parser = argparse.ArgumentParser(
        description='Instagram批量下载器 - 从Excel/CSV文件批量下载Instagram帖子',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python %(prog)s -f urls.csv                              # 下载到默认目录 @0903
  python %(prog)s -f urls.xlsx -d my_downloads             # 指定自定义下载目录
  python %(prog)s -f urls.csv --delay 3                    # 设置3秒延迟
  python %(prog)s -f urls.xlsx -o enhanced_data.xlsx       # 指定输出Excel文件名
  python %(prog)s -f urls.csv --no-excel                   # 只下载图片，不生成Excel
  python %(prog)s --create-sample                          # 创建示例CSV文件

新功能:
  程序会自动将下载的metadata（用户名、caption、点赞数、评论数等）
  添加到原始Excel文件中作为新列，并保存为增强版Excel文件。
        """
    )
    
    parser.add_argument('-f', '--file', type=str,
                       help='包含Instagram URL的Excel或CSV文件路径')
    parser.add_argument('-d', '--download-dir', type=str, default='@0903',
                       help='下载目录 (默认: @0903)')
    parser.add_argument('-c', '--column', type=str, default='URL',
                       help='URL列的列名 (默认: URL)')
    parser.add_argument('--delay', type=float, default=2.0,
                       help='请求间隔时间（秒） (默认: 2.0)')
    parser.add_argument('--create-sample', action='store_true',
                       help='创建示例CSV文件')
    parser.add_argument('-o', '--output', type=str,
                       help='增强Excel输出文件名（可选，默认自动生成）')
    parser.add_argument('--no-excel', action='store_true',
                       help='不生成增强Excel文件，只下载图片')
    parser.add_argument('--selenium', action='store_true',
                       help='启用Selenium备选方案（需要Chrome浏览器）')
    
    args = parser.parse_args()
    
    try:
        print("🎯 Instagram批量下载器")
        print("=" * 60)
        
        # 创建示例文件
        if args.create_sample:
            create_sample_csv()
            return
        
        # 检查必要参数
        if not args.file:
            print("❌ 错误: 请指定输入文件 (-f/--file)")
            print("💡 使用 --help 查看详细使用说明")
            print("💡 使用 --create-sample 创建示例CSV文件")
            return
        
        # 创建下载器实例
        downloader = InstagramBatchDownloader(
            download_dir=args.download_dir,
            delay=args.delay,
            enable_selenium=args.selenium
        )
        
        # 从文件读取URL
        urls = downloader.read_urls_from_file(args.file, args.column)
        
        if not urls:
            print("❌ 没有找到有效的Instagram URL")
            return
        
        # 确认下载
        print(f"\n📋 准备下载 {len(urls)} 个Instagram帖子")
        print(f"📁 下载目录: {args.download_dir}")
        print(f"⏱️  请求延迟: {args.delay} 秒")
        
        response = input("\n是否继续？(y/N): ").strip().lower()
        if response not in ['y', 'yes', '是', '是的']:
            print("❌ 用户取消下载")
            return
        
        # 开始批量下载
        start_time = time.time()
        results = downloader.download_from_urls(urls)
        end_time = time.time()
        
        # 生成增强Excel文件
        if not args.no_excel and results['successful_downloads'] > 0:
            print(f"\n📊 正在生成增强Excel文件...")
            enhanced_file = downloader.save_enhanced_excel(args.output, args.column)
            if enhanced_file:
                print(f"✅ 增强Excel文件已生成!")
        
        # 显示最终统计
        print("\n" + "=" * 60)
        print("🎉 批量下载完成!")
        print(f"⏱️  总耗时: {end_time - start_time:.1f} 秒")
        print(f"📊 下载统计:")
        print(f"   总URL数: {results['total_urls']}")
        print(f"   成功下载: {results['successful_downloads']}")
        print(f"   失败数量: {results['failed_downloads']}")
        print(f"   成功率: {results['success_rate']:.1f}%")
        print(f"   下载图片: {results['downloaded_images']} 张")
        print(f"📁 文件位置: {results['download_dir']}")
        
        if results['failed_downloads'] > 0:
            print(f"\n⚠️  有 {results['failed_downloads']} 个URL下载失败")
            print("💡 请检查日志文件获取详细错误信息")
        
        # 清理Selenium资源
        if hasattr(downloader, 'scraper') and hasattr(downloader.scraper, 'close_selenium'):
            downloader.scraper.close_selenium()
        
    except KeyboardInterrupt:
        print("\n⏹️  程序被用户中断")
        # 清理Selenium资源
        try:
            if 'downloader' in locals() and hasattr(downloader, 'scraper') and hasattr(downloader.scraper, 'close_selenium'):
                downloader.scraper.close_selenium()
        except:
            pass
    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
        import traceback
        traceback.print_exc()
        # 清理Selenium资源
        try:
            if 'downloader' in locals() and hasattr(downloader, 'scraper') and hasattr(downloader.scraper, 'close_selenium'):
                downloader.scraper.close_selenium()
        except:
            pass


def interactive_mode():
    """交互式模式 - 引导用户完成设置"""
    print("🎯 Instagram批量下载器 - 交互式模式")
    print("=" * 60)
    
    try:
        # 选择输入文件
        while True:
            file_path = input("📁 请输入Excel/CSV文件路径: ").strip()
            if not file_path:
                print("❌ 文件路径不能为空")
                continue
            
            if not Path(file_path).exists():
                print(f"❌ 文件不存在: {file_path}")
                create_sample = input("是否创建示例CSV文件？(y/N): ").strip().lower()
                if create_sample in ['y', 'yes', '是']:
                    create_sample_csv()
                continue
            
            break
        
        # 设置URL列名
        column_name = input("📋 URL列的列名 (默认: URL): ").strip()
        if not column_name:
            column_name = 'URL'
        
        # 设置下载目录
        download_dir = input("📁 下载目录 (默认: @0903): ").strip()
        if not download_dir:
            download_dir = '@0903'
        
        # 设置延迟时间
        delay_input = input("⏱️  请求间隔时间（秒，默认: 2.0): ").strip()
        try:
            delay = float(delay_input) if delay_input else 2.0
        except ValueError:
            delay = 2.0
            print("⚠️  延迟时间格式错误，使用默认值 2.0 秒")
        
        # 创建下载器并执行
        downloader = InstagramBatchDownloader(download_dir=download_dir, delay=delay)
        urls = downloader.read_urls_from_file(file_path, column_name)
        
        if urls:
            print(f"\n📋 找到 {len(urls)} 个有效URL，准备开始下载...")
            confirm = input("是否继续？(y/N): ").strip().lower()
            if confirm in ['y', 'yes', '是']:
                start_time = time.time()
                results = downloader.download_from_urls(urls)
                end_time = time.time()
                
                print(f"\n🎉 下载完成！耗时 {end_time - start_time:.1f} 秒")
                print(f"📊 成功率: {results['success_rate']:.1f}%")
            else:
                print("❌ 用户取消下载")
        
    except KeyboardInterrupt:
        print("\n⏹️  程序被用户中断")
    except Exception as e:
        print(f"\n❌ 交互模式出错: {e}")


def create_sample_csv():
    """创建示例CSV文件"""
    try:
        sample_data = {
            'URL': [
                'https://www.instagram.com/p/DNqxMYNyxPu/',
                # 'https://www.instagram.com/p/另一个帖子ID/',
                # 'https://www.instagram.com/p/第三个帖子ID/',
            ],
            '备注': ['示例帖子1'],
            '状态': ['待下载']
        }
        
        df = pd.DataFrame(sample_data)
        sample_file = Path('instagram_urls_sample.csv')
        df.to_csv(sample_file, index=False, encoding='utf-8-sig')
        
        print(f"📝 已创建示例CSV文件: {sample_file.absolute()}")
        print("💡 请编辑此文件，添加您要下载的Instagram URL")
        print("💡 然后运行: python instagram_batch_downloader.py -f instagram_urls_sample.csv")
        
    except Exception as e:
        print(f"❌ 创建示例文件失败: {e}")


if __name__ == "__main__":
    # 如果没有命令行参数，启动交互式模式
    if len(sys.argv) == 1:
        interactive_mode()
    else:
        main()