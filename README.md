# Instagram Feature Identification & Analysis

This project focuses on analyzing Instagram content, specifically extracting and analyzing visual and textual features from images and captions. It includes tools for image downloading, feature extraction (using CLIP and Qwen-VL), emoji detection, hashtag analysis, and data labeling.

## Project Structure

The project is organized as follows:

- **`src/`**: Source code modules.
    - `CLIP_test/`: Scripts for CLIP model testing and feature extraction.
    - `data_process/`: Data processing scripts (cleaning, merging, analysis).
    - `instagram_download_code/`: Tools for downloading Instagram images.
    - `model_label/`: Model-based labeling (e.g., using Qwen-VL).
    - `utils/`: Utility functions.
- **`scripts/`**: Standalone execution scripts (e.g., `debug_emoji_detection.py`).
- **`notebooks/`**: Jupyter notebooks for interactive analysis and visualization.
- **`data/`**: Data storage (Excel, CSV, Images). **Note: This directory is not included in the repository for privacy reasons.**
- **`paddleenv/`**: Virtual environment configuration (excluded from repo).

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd instagram-analysis
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Running Scripts
Always run scripts from the project root directory to ensure file paths work correctly.

**Example: Hashtag Analysis**
```bash
python src/data_process/hashtag_analysis_complete.py
```

**Example: Emoji Detection Debugging**
```bash
python scripts/debug_emoji_detection.py
```

### Notebooks
Launch Jupyter Notebook from the root:
```bash
jupyter notebook
```
Navigate to the `notebooks/` directory to open specific notebooks.

## Data Privacy

**Important**: This repository does NOT contain any raw data, user information, or scraped images. All data files (Excel, CSV, Images) are stored in the local `data/` directory which is excluded from version control via `.gitignore` to protect privacy and comply with data protection standards.

If you have access to the dataset, place it in the `data/` directory following the structure expected by the scripts.

## License

[License Name]
