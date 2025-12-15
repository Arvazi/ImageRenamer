# Image AI Renamer

Automatically rename images using AI-generated descriptive captions. Powered by local vision-language models (Qwen2.5-VL) via MLX, optimized for Apple Silicon Macs.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![macOS](<https://img.shields.io/badge/platform-macOS%20(Apple%20Silicon)-lightgrey.svg>)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)

## Features

-   **AI-Powered Renaming**: Uses state-of-the-art vision-language models to understand image content
-   **Two Model Options**: Choose between quality (32B) or speed (7B)
-   **Batch Processing**: Process thousands of images with progress tracking
-   **Interrupt & Resume**: Press Ctrl+C to stop anytime, resume later with `--resume`
-   **Dry Run Mode**: Preview all changes before applying them
-   **Smart Filename Generation**: Sanitizes captions into clean, filesystem-safe names
-   **Duplicate Handling**: Automatically adds numeric suffixes for duplicate names
-   **Recursive Scanning**: Process entire directory trees
-   **Interactive GUI**: User-friendly graphical interface (optional)

## Requirements

-   macOS with Apple Silicon (M1/M2/M3/M4)
-   Python 3.10+
-   16GB+ RAM recommended (32GB+ for 32B model)

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ImageRenamer.git
cd ImageRenamer

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Command Line Interface

```bash
# Activate virtual environment
source .venv/bin/activate

# Preview changes (recommended first)
python rename_images.py /path/to/images --dry-run

# Run with 7B model (faster, ~3-5 sec/image)
python rename_images.py /path/to/images --model 7b

# Run with 32B model (better quality, ~15-20 sec/image)
python rename_images.py /path/to/images --model 32b
```

### Graphical Interface (Web-based)

```bash
python gui.py
# Open http://localhost:5050 in your browser
```

The web GUI provides:

-   Easy directory selection
-   Model and settings configuration
-   Real-time progress tracking
-   Live log output
-   Start/Stop controls

## CLI Options

| Flag              | Short | Description                                                         |
| ----------------- | ----- | ------------------------------------------------------------------- |
| `--model`         | `-m`  | Model to use: `32b` (best quality) or `7b` (faster). Default: `32b` |
| `--dry-run`       | `-n`  | Preview changes without renaming files                              |
| `--prompt`        | `-p`  | Custom prompt for caption generation                                |
| `--max-length`    |       | Maximum filename length in characters. Default: `60`                |
| `--limit`         | `-l`  | Limit number of files to process (for testing)                      |
| `--resume`        |       | Resume from checkpoint (skip already processed files)               |
| `--no-recursive`  | `-R`  | Do not search subdirectories                                        |
| `--no-checkpoint` |       | Disable checkpoint saving                                           |
| `--verbose`       | `-v`  | Show detailed progress                                              |

## Examples

### Basic Usage

```bash
# Rename all images in a folder
python rename_images.py ~/Pictures/vacation

# Preview what would be renamed
python rename_images.py ~/Pictures/vacation --dry-run
```

### Custom Captions

```bash
# Short filenames (4-5 words)
python rename_images.py /path/to/images --prompt "Write a 4-5 word filename, lowercase, no punctuation"

# Longer, more descriptive filenames
python rename_images.py /path/to/images --prompt "Write a descriptive filename, 8-10 words, lowercase only" --max-length 100
```

### Large Batch Processing

```bash
# Process thousands of images with resume capability
python rename_images.py /large/photo/library --model 7b --verbose

# If interrupted, resume later
python rename_images.py /large/photo/library --model 7b --resume
```

### Testing

```bash
# Test with just 10 images first
python rename_images.py /path/to/images --limit 10 --dry-run
```

## Interrupt & Resume

For large batches that may take hours or days:

1. **Start processing**: `python rename_images.py /path/to/images`
2. **Interrupt anytime**: Press `Ctrl+C` - progress is automatically saved
3. **Resume later**: `python rename_images.py /path/to/images --resume`

The checkpoint file (`.image_renamer_checkpoint.json`) is saved in the target directory.

## Processing Time Estimates

| Model | Time per Image | 1,000 Images | 10,000 Images |
| ----- | -------------- | ------------ | ------------- |
| 7B    | ~3-5 sec       | ~1-1.5 hours | ~10-15 hours  |
| 32B   | ~15-20 sec     | ~4-6 hours   | ~40-60 hours  |

_Times vary based on image size and complexity. Large images are automatically resized._

## Model Comparison

| Aspect   | 7B Model                     | 32B Model                  |
| -------- | ---------------------------- | -------------------------- |
| Speed    | Fast (~3-5 sec/img)          | Slower (~15-20 sec/img)    |
| Quality  | Good                         | Excellent                  |
| Memory   | ~5GB                         | ~20GB                      |
| Use Case | Large batches, quick results | When accuracy matters most |

## How It Works

1. **Scan**: Recursively finds all images (jpg, png, webp, gif, bmp, tiff)
2. **Analyze**: Each image is processed by the vision-language model
3. **Caption**: AI generates a descriptive caption based on image content
4. **Sanitize**: Caption is converted to a clean filename (lowercase, underscores)
5. **Rename**: Files are renamed with duplicate handling

## Troubleshooting

### Out of Memory Errors

Large images are automatically resized to prevent memory issues. If you still encounter OOM errors:

-   Use the 7B model instead of 32B: `--model 7b`
-   Close other applications to free memory
-   Process fewer files at once: `--limit 100`

### Slow Processing

-   Use the 7B model for faster processing
-   Ensure you're running on Apple Silicon (not Rosetta)
-   Check that MLX Metal acceleration is working

### Checkpoint Issues

If the checkpoint file is corrupted:

```bash
# Delete checkpoint and start fresh
rm /path/to/images/.image_renamer_checkpoint.json
python rename_images.py /path/to/images
```

## Project Structure

```
ImageRenamer/
├── rename_images.py    # Main CLI script
├── gui.py              # Graphical interface
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Dependencies

-   `mlx-vlm` - MLX Vision-Language Models
-   `torch` & `torchvision` - PyTorch (for model loading)
-   `Pillow` - Image processing
-   `tqdm` - Progress bars
-   `flask` - Web GUI

## License

MIT License - See LICENSE file for details.

## Acknowledgments

-   [MLX-VLM](https://github.com/Blaizzy/mlx-vlm) - MLX implementation of vision-language models
-   [Qwen2.5-VL](https://github.com/QwenLM/Qwen2-VL) - The underlying vision-language model
-   Apple MLX team for the amazing ML framework for Apple Silicon
