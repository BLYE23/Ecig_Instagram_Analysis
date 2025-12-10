# Instagram Batch Downloader

A powerful Instagram post batch downloader that supports downloading images and extracting metadata from Instagram posts without requiring login. The program includes robust error handling and safety mechanisms to ensure stable operation.

## ✨ Features

✅ **Batch Download**: Read URL lists from Excel/CSV files for batch downloading  
✅ **No Login Required**: Direct access to Instagram post data via post links  
✅ **Multi-format Support**: Supports .xlsx, .xls, .csv file formats  
✅ **Smart Encoding**: Automatic CSV file encoding detection (UTF-8, GBK, etc.)  
✅ **Image Download**: Automatically download all images from posts  
✅ **Data Extraction**: Extract captions, likes, comments, and other metadata  
✅ **Progress Tracking**: Real-time download progress and success rate display  
✅ **Robust Error Handling**: Multi-layer error handling and retry mechanisms  
✅ **Data Persistence**: Automatically save post metadata to JSON files  
✅ **Detailed Reports**: Generate comprehensive download statistics reports  
✅ **Logging**: Detailed operation logs for debugging  

## 🛡️ Safety Mechanisms

### 1. Network Request Safety
- Automatic retry for failed requests (up to 5 times)
- Smart backoff strategy to avoid IP blocking
- Request timeout protection (30 seconds)
- User-Agent rotation to prevent detection

### 2. HTML Parsing Safety
- Multiple HTML parser fallbacks (html.parser, lxml, html5lib)
- Multiple data extraction strategies
- HTML entity decoding
- Data validation and cleanup

### 3. File Download Safety
- Chunked download to prevent memory overflow
- Temporary file mechanism to prevent download interruption
- File integrity verification
- Duplicate download detection
- File size limit (50MB)

### 4. Error Handling Safety
- Global exception handling
- Detailed error logging
- Graceful error recovery
- Program interruption protection

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- Chrome browser (for Selenium functionality)

### Install Dependencies
```bash
pip install -r requirements.txt
```

## 📖 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare URL File

Create a file containing URL column:

| URL | Notes |
|-----|-------|
| https://www.instagram.com/p/DNqxMYNyxPu/ | Post 1 |
| https://www.instagram.com/p/AnotherID/ | Post 2 |

### 3. Run Batch Download

#### 🎯 Interactive Mode (Recommended)
```bash
python instagram_batch_downloader.py
```
The program will guide you through all settings.

#### ⚡ Command Line Mode
```bash
# Basic usage
python instagram_batch_downloader.py -f urls.csv

# Full parameters
python instagram_batch_downloader.py -f urls.xlsx -d my_downloads --delay 3
```

## 📋 Command Line Arguments

| Parameter | Description | Default |
|-----------|-------------|---------|
| `-f, --file` | Excel/CSV file path | Required |
| `-d, --download-dir` | Download directory | @0903 |
| `-c, --column` | URL column name | URL |
| `--delay` | Request interval (seconds) | 2.0 |
| `--create-sample` | Create sample CSV file | - |
| `-o, --output` | Enhanced Excel output filename | Auto-generated |
| `--no-excel` | Skip Excel generation, download images only | - |
| `--selenium` | Enable Selenium fallback (requires Chrome) | - |

## 💡 Usage Examples

```bash
# Download from CSV file to default directory
python instagram_batch_downloader.py -f my_urls.csv

# Specify download directory and delay
python instagram_batch_downloader.py -f urls.xlsx -d downloads --delay 3

# Custom URL column name
python instagram_batch_downloader.py -f data.csv --column Instagram_Link

# Enable Selenium fallback
python instagram_batch_downloader.py -f urls.csv --selenium

# Download images only without Excel generation
python instagram_batch_downloader.py -f urls.csv --no-excel
```

## 📁 Output Files

After program execution, the following files will be generated in the download directory:

```
@0903/
├── username_postid_01.jpg          # Downloaded image files
├── username_postid_02.jpg          # Additional images for multi-image posts
├── username_postid_metadata.json   # Individual post metadata
├── download_report.json            # Batch download statistics report
└── instagram_scraper.log           # Detailed operation log
```

### 📊 Download Report Format

`download_report.json` contains complete download statistics:

```json
{
  "summary": {
    "total_urls": 10,
    "successful_downloads": 8,
    "failed_downloads": 2,
    "downloaded_images": 15,
    "success_rate": 80.0,
    "download_dir": "/path/to/downloads"
  },
  "timestamp": "2024-12-19 15:30:45",
  "posts": [
    {
      "post_id": "DNqxMYNyxPu",
      "username": "ncsostupe", 
      "url": "https://www.instagram.com/p/DNqxMYNyxPu/",
      "likes": 1,
      "comments": 0,
      "images_count": 1
    }
  ]
}
```

## 🎯 Project Structure

```
@0903/
├── download_images_0903.py          # Core scraper engine
├── instagram_batch_downloader.py    # Batch download main program
├── requirements.txt                 # Python dependencies
├── README.md                        # Chinese documentation
└── README_EN.md                     # English documentation
```

## 🚀 Core Components

### 1. `download_images_0903.py` - Scraper Engine
- Enhanced HTTP session management
- Multi-strategy HTML parser
- Safe file download management
- Comprehensive error handling mechanisms

### 2. `instagram_batch_downloader.py` - Batch Downloader
- Excel/CSV file reading
- Batch URL processing
- Progress display and statistics
- Interactive and command-line modes

## 🔧 Error Handling

The program includes multi-layer error handling mechanisms:

1. **Network Errors**: Automatic retry with smart backoff
2. **Parsing Errors**: Multiple parsing strategies with data validation
3. **File Errors**: Temporary files with integrity checks
4. **Runtime Errors**: Global exception handling with logging

## ⚠️ Important Notes

⚠️ **Compliance**: Please comply with Instagram's Terms of Service and robots.txt rules  
⚠️ **Rate Limiting**: Avoid overly frequent requests, recommend 1-2 second intervals  
⚠️ **Network Environment**: Ensure stable network connection, some regions may require proxy  
⚠️ **Copyright Respect**: Downloaded content is for personal learning use only, not for commercial purposes  

## 🔍 Troubleshooting

### Common Issues

1. **Network Connection Errors**
   - Check network connection
   - Try using a proxy
   - Check firewall settings

2. **Parsing Failures**
   - Instagram may have updated page structure
   - Check log files for detailed error information
   - Try different post links

3. **Download Failures**
   - Check disk space
   - Confirm download directory permissions
   - Check specific errors in logs

### Log Analysis

The program generates detailed log files `instagram_scraper.log`, including:
- Request details
- Parsing process
- Download progress
- Error information

## 🛠️ Technical Implementation

### Core Components

1. **InstagramScraper**: Core Instagram data extraction engine
2. **InstagramBatchDownloader**: Batch processing and file management
3. **InstagramPost**: Data structure for post information
4. **SafeLogger**: Fault-tolerant logging system

### Data Extraction Strategies

The program uses multiple strategies to extract data, ensuring functionality even when Instagram page structure changes:

- **Image URLs**: meta tags → JSON data → img tags
- **Caption**: meta description → og:description → og:title  
- **Engagement Data**: Regular expression matching for number patterns
- **User Information**: URL parsing → meta tags → content parsing

## 📈 Performance Optimization

- **Concurrency Control**: Smart delay mechanism to prevent IP blocking
- **Memory Management**: Chunked download for large files, avoiding memory overflow
- **Caching Mechanism**: Skip already downloaded files
- **Encoding Optimization**: Automatic detection of optimal CSV encoding

## 🔧 Advanced Configuration

### Custom Delay Strategy
```python
# Create downloader with custom delay
downloader = InstagramBatchDownloader(delay=5.0)  # 5 second delay
```

### Handling Large Batches
For batches over 100 URLs:
1. Recommend setting longer delay times (3-5 seconds)
2. Process in batches of 50-100 URLs
3. Run in good network environment

## 📞 Technical Support

If you encounter issues:
1. Check `instagram_scraper.log` log file
2. Confirm stable network connection
3. Verify Instagram URL format is correct
4. Check file permissions and disk space

## 📄 Changelog

- **v2.0.0**: Batch Download Version
  - Added Excel/CSV file reading support
  - Implemented batch download functionality
  - Added progress tracking and statistics reports
  - Support for interactive and command-line modes
  
- **v1.0.0**: Base Version
  - HTML source code parsing based
  - Complete error handling mechanisms
  - Support for multiple data extraction strategies
  - Stable image download functionality

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is for educational purposes only. Please respect Instagram's Terms of Service and copyright laws.

## ⭐ Acknowledgments

- Thanks to the open-source community for the libraries used
- Special thanks to Instagram for providing the platform
- Thanks to all users for feedback and suggestions

---

**Disclaimer**: This tool is for educational and research purposes only. Users are responsible for complying with Instagram's Terms of Service and applicable laws. The developers are not responsible for any misuse of this tool.