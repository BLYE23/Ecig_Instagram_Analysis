#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版Instagram图片下载器 - 回到最基本的Selenium实现
与批量下载器完全兼容
"""

import os
import re
import json
import time
import requests
from urllib.parse import urlparse
from dataclasses import dataclass
from typing import List, Dict, Optional, Any
from bs4 import BeautifulSoup
import logging
from datetime import datetime

# Selenium imports
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False

@dataclass
class InstagramPost:
    """Instagram帖子数据结构"""
    url: str
    username: str = ""
    caption: str = ""
    likes: int = 0
    comments: int = 0
    image_urls: List[str] = None
    actual_downloaded_images: int = 0
    
    def __post_init__(self):
        if self.image_urls is None:
            self.image_urls = []
    
    @property
    def post_id(self) -> str:
        """从URL提取帖子ID"""
        match = re.search(r'/p/([A-Za-z0-9_-]+)/', self.url)
        return match.group(1) if match else "unknown"
    
    @property
    def likes_count(self) -> int:
        """兼容性属性"""
        return self.likes
    
    @property
    def comments_count(self) -> int:
        """兼容性属性"""
        return self.comments
    
    @property
    def post_url(self) -> str:
        """兼容性属性"""
        return self.url
    
    @property
    def timestamp(self) -> str:
        """兼容性属性 - 返回当前时间作为下载时间戳"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

class InstagramScraper:
    """简化版Instagram爬虫 - 与批量下载器兼容"""
    
    def __init__(self, download_dir: str = "@0903", enable_selenium: bool = True):
        self.download_dir = download_dir
        self.enable_selenium = enable_selenium
        self.selenium_driver = None
        
        # 确保下载目录存在
        os.makedirs(download_dir, exist_ok=True)
        
        # 设置日志
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
    
    def _init_selenium(self):
        """初始化Selenium WebDriver - 最基本配置"""
        if not SELENIUM_AVAILABLE:
            raise Exception("Selenium未安装")
        
        try:
            # 最简单的Chrome配置
            chrome_options = Options()
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36')
            
            self.selenium_driver = webdriver.Chrome(options=chrome_options)
            self.logger.info("Selenium WebDriver初始化成功")
            return True
            
        except Exception as e:
            self.logger.error(f"Selenium初始化失败: {e}")
            return False
    
    def _extract_post_id(self, url: str) -> str:
        """从URL提取帖子ID"""
        match = re.search(r'/p/([A-Za-z0-9_-]+)/', url)
        return match.group(1) if match else "unknown"
    
    def _extract_username(self) -> str:
        """从页面提取用户名"""
        try:
            # 策略1: 从页面title提取
            title = self.selenium_driver.title
            if title and " (@" in title and ") • Instagram" in title:
                match = re.search(r'@([^)]+)', title)
                if match:
                    username = match.group(1)
                    self.logger.info(f"从title提取到用户名: {username}")
                    return username
            
            # 策略2: 从URL路径提取 (如果是用户页面)
            current_url = self.selenium_driver.current_url
            if '/p/' in current_url:
                # 尝试查找页面中的用户名链接
                try:
                    # 查找用户名链接
                    username_links = self.selenium_driver.find_elements(By.CSS_SELECTOR, "a[href^='/']")
                    for link in username_links[:10]:  # 只检查前10个链接
                        href = link.get_attribute('href')
                        if href and href.count('/') == 4 and '/p/' not in href:  # 用户链接格式
                            username = href.split('/')[-2] if href.endswith('/') else href.split('/')[-1]
                            if username and len(username) > 0 and not any(char in username for char in ['?', '&', '=']):
                                self.logger.info(f"从链接提取到用户名: {username}")
                                return username
                except:
                    pass
            
            # 策略3: 从meta标签提取
            try:
                meta_elements = self.selenium_driver.find_elements(By.TAG_NAME, "meta")
                for meta in meta_elements:
                    content = meta.get_attribute('content')
                    if content and '@' in content and 'Instagram' in content:
                        match = re.search(r'@([a-zA-Z0-9._]+)', content)
                        if match:
                            username = match.group(1)
                            self.logger.info(f"从meta标签提取到用户名: {username}")
                            return username
            except:
                pass
            
            # 策略4: 从当前URL提取 (最后的备用方案)
            if '/p/' in current_url:
                # 有些情况下URL可能包含用户信息
                url_parts = current_url.split('/')
                for i, part in enumerate(url_parts):
                    if part == 'p' and i > 0:
                        potential_username = url_parts[i-1]
                        if potential_username and potential_username not in ['www.instagram.com', 'instagram.com']:
                            self.logger.info(f"从URL路径提取到用户名: {potential_username}")
                            return potential_username
            
            self.logger.warning("未能提取到用户名，使用默认值")
            return "unknown_user"
            
        except Exception as e:
            self.logger.error(f"用户名提取失败: {e}")
            return "unknown_user"
    
    def _extract_engagement_data(self) -> tuple:
        """从页面提取点赞和评论数据"""
        try:
            likes = 0
            comments = 0
            
            # 策略1: 从页面文本中查找点赞数
            try:
                page_text = self.selenium_driver.page_source.lower()
                
                # 查找点赞数的各种模式
                like_patterns = [
                    r'"like_count":(\d+)',
                    r'"likes":{"count":(\d+)',
                    r'(\d+)\s*likes?',
                    r'liked by.*?(\d+)',
                ]
                
                for pattern in like_patterns:
                    matches = re.findall(pattern, page_text, re.IGNORECASE)
                    if matches:
                        # 取最大的数字作为点赞数（通常是最准确的）
                        potential_likes = [int(match) for match in matches if match.isdigit()]
                        if potential_likes:
                            likes = max(potential_likes)
                            self.logger.info(f"从页面提取到点赞数: {likes}")
                            break
                
                # 查找评论数的各种模式
                comment_patterns = [
                    r'"comment_count":(\d+)',
                    r'"comments":{"count":(\d+)',
                    r'(\d+)\s*comments?',
                    r'view all (\d+) comments',
                ]
                
                for pattern in comment_patterns:
                    matches = re.findall(pattern, page_text, re.IGNORECASE)
                    if matches:
                        potential_comments = [int(match) for match in matches if match.isdigit()]
                        if potential_comments:
                            comments = max(potential_comments)
                            self.logger.info(f"从页面提取到评论数: {comments}")
                            break
                            
            except Exception as e:
                self.logger.debug(f"从页面文本提取互动数据失败: {e}")
            
            # 策略2: 从页面元素中查找
            try:
                # 查找包含点赞信息的元素
                like_elements = self.selenium_driver.find_elements(By.XPATH, "//*[contains(text(), 'like') or contains(text(), 'Like')]")
                for element in like_elements[:5]:  # 只检查前5个
                    text = element.text
                    if text:
                        # 提取数字
                        numbers = re.findall(r'\d+', text)
                        if numbers and any(word in text.lower() for word in ['like', 'likes']):
                            potential_like = int(numbers[0])
                            if potential_like > likes:
                                likes = potential_like
                                self.logger.info(f"从元素提取到点赞数: {likes}")
                
                # 查找包含评论信息的元素
                comment_elements = self.selenium_driver.find_elements(By.XPATH, "//*[contains(text(), 'comment') or contains(text(), 'Comment')]")
                for element in comment_elements[:5]:  # 只检查前5个
                    text = element.text
                    if text:
                        numbers = re.findall(r'\d+', text)
                        if numbers and any(word in text.lower() for word in ['comment', 'comments']):
                            potential_comment = int(numbers[0])
                            if potential_comment > comments:
                                comments = potential_comment
                                self.logger.info(f"从元素提取到评论数: {comments}")
                                
            except Exception as e:
                self.logger.debug(f"从页面元素提取互动数据失败: {e}")
            
            # 策略3: 从JSON数据中提取（如果存在）
            try:
                scripts = self.selenium_driver.find_elements(By.TAG_NAME, "script")
                for script in scripts:
                    content = script.get_attribute('innerHTML')
                    if content and 'like_count' in content:
                        # 尝试提取JSON中的点赞数
                        like_matches = re.findall(r'"like_count":(\d+)', content)
                        if like_matches:
                            json_likes = max([int(match) for match in like_matches])
                            if json_likes > likes:
                                likes = json_likes
                                self.logger.info(f"从JSON提取到点赞数: {likes}")
                    
                    if content and 'comment_count' in content:
                        # 尝试提取JSON中的评论数
                        comment_matches = re.findall(r'"comment_count":(\d+)', content)
                        if comment_matches:
                            json_comments = max([int(match) for match in comment_matches])
                            if json_comments > comments:
                                comments = json_comments
                                self.logger.info(f"从JSON提取到评论数: {comments}")
                                
            except Exception as e:
                self.logger.debug(f"从JSON数据提取互动数据失败: {e}")
            
            if likes == 0 and comments == 0:
                self.logger.warning("未能提取到点赞和评论数据")
            
            return likes, comments
            
        except Exception as e:
            self.logger.error(f"提取互动数据失败: {e}")
            return 0, 0
    
    def scrape_post(self, url: str) -> Optional[InstagramPost]:
        """爬取单个Instagram帖子"""
        try:
            self.logger.info(f"开始爬取: {url}")
            
            # 初始化Selenium
            if not self.selenium_driver:
                if not self._init_selenium():
                    return None
            
            # 访问页面
            self.selenium_driver.get(url)
            
            # 简单等待
            wait = WebDriverWait(self.selenium_driver, 10)
            wait.until(EC.presence_of_element_located((By.TAG_NAME, "body")))
            time.sleep(5)  # 等待JavaScript
            
            # 提取数据
            post_id = self._extract_post_id(url)
            username = self._extract_username()
            likes, comments = self._extract_engagement_data()
            
            # 查找图片
            img_elements = self.selenium_driver.find_elements(By.TAG_NAME, "img")
            image_urls = []
            
            for img in img_elements:
                src = img.get_attribute('src')
                if src and ('scontent' in src or 'cdninstagram' in src):
                    # 过滤小图片
                    if not any(size in src for size in ['150x150', '44x44', '32x32', '56x56']):
                        image_urls.append(src)
                        break  # 只要第一张图片
            
            if not image_urls:
                self.logger.warning("未找到图片")
                return None

            # 下载图片
            downloaded_count = 0
            for i, img_url in enumerate(image_urls):
                filename = f"{post_id}_{i+1}.jpg"
                filepath = os.path.join(self.download_dir, filename)
                
                if self._download_image(img_url, filepath):
                    downloaded_count += 1
            
            # 创建帖子对象
            post = InstagramPost(
                url=url,
                username=username,
                caption="",
                likes=likes,
                comments=comments,
                image_urls=image_urls,
                actual_downloaded_images=downloaded_count
            )
            
            self.logger.info(f"成功下载 {downloaded_count} 张图片")
            return post
            
        except Exception as e:
            self.logger.error(f"爬取失败: {e}")
            return None
    
    def _download_image(self, url: str, filepath: str) -> bool:
        """下载图片"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
                'Referer': 'https://www.instagram.com/'
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            self.logger.info(f"图片下载成功: {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"图片下载失败: {e}")
            return False
    
    def close(self):
        """关闭Selenium"""
        if self.selenium_driver:
            self.selenium_driver.quit()
            self.selenium_driver = None

def main():
    """测试函数"""
    scraper = InstagramScraper("test_simple")
    
    try:
        # 测试URL
        test_url = "https://www.instagram.com/p/DNfIspWOt8W/"
        post = scraper.scrape_post(test_url)
        
        if post and post.actual_downloaded_images > 0:
            print(f"✅ 成功下载 {post.actual_downloaded_images} 张图片")
        else:
            print("❌ 下载失败")
            
    finally:
        scraper.close()

if __name__ == "__main__":
    main()