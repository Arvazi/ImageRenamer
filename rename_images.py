#!/usr/bin/env python3
"""
Image AI Renamer - Rename images using AI-generated captions.

Uses MLX-VLM with Qwen2.5-VL models to analyze images and generate
descriptive filenames based on image content.
"""

import argparse
import json
import os
import re
import signal
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image
from tqdm import tqdm

# Global flag for graceful shutdown
_shutdown_requested = False

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp', '.tiff', '.tif'}

# Model configurations
MODELS = {
    '32b': 'mlx-community/Qwen2.5-VL-32B-Instruct-4bit',
    '7b': 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit',
}

DEFAULT_PROMPT = "Write a short filename caption for this image, 4 to 7 words, no punctuation, lowercase only."


def find_images(directory: Path, recursive: bool = True) -> List[Path]:
    """Find all image files in a directory (optionally recursive)."""
    images = []
    
    if recursive:
        for ext in IMAGE_EXTENSIONS:
            images.extend(directory.rglob(f'*{ext}'))
            images.extend(directory.rglob(f'*{ext.upper()}'))
    else:
        for ext in IMAGE_EXTENSIONS:
            images.extend(directory.glob(f'*{ext}'))
            images.extend(directory.glob(f'*{ext.upper()}'))
    
    # Remove duplicates and sort
    images = sorted(set(images))
    
    # Filter out macOS metadata files (._* files) and other hidden files
    images = [img for img in images if not img.name.startswith('._') and not img.name.startswith('.')]
    
    return images


def sanitize_filename(caption: str, max_length: int = 60) -> str:
    """
    Convert AI caption to a clean filename.
    
    - Lowercase
    - Replace spaces with underscores
    - Remove special characters
    - Limit length
    """
    # Convert to lowercase
    filename = caption.lower().strip()
    
    # Remove common artifacts from AI responses
    filename = filename.strip('"\'')
    filename = re.sub(r'^(caption:|filename:|title:)\s*', '', filename, flags=re.IGNORECASE)
    
    # Replace spaces and dashes with underscores
    filename = re.sub(r'[\s\-]+', '_', filename)
    
    # Keep only alphanumeric and underscores
    filename = re.sub(r'[^a-z0-9_]', '', filename)
    
    # Remove multiple consecutive underscores
    filename = re.sub(r'_+', '_', filename)
    
    # Remove leading/trailing underscores
    filename = filename.strip('_')
    
    # Limit length
    if len(filename) > max_length:
        # Try to cut at word boundary
        filename = filename[:max_length]
        if '_' in filename:
            filename = filename.rsplit('_', 1)[0]
    
    # Fallback if empty
    if not filename:
        filename = 'unnamed_image'
    
    return filename


def get_unique_filename(base_name: str, extension: str, used_names: Set[str], directory: Path) -> str:
    """
    Generate a unique filename by adding numeric suffix if needed.
    
    Tracks used names within the same directory to handle duplicates.
    """
    candidate = f"{base_name}{extension}"
    
    # Check both our tracking set and actual filesystem
    counter = 1
    while candidate.lower() in used_names or (directory / candidate).exists():
        candidate = f"{base_name}_{counter}{extension}"
        counter += 1
    
    return candidate


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global _shutdown_requested
    _shutdown_requested = True
    print("\n\n⚠️  Shutdown requested... finishing current image and saving progress.")


def setup_signal_handlers():
    """Setup signal handlers for graceful shutdown."""
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def load_checkpoint(checkpoint_path: Path) -> Dict:
    """Load progress from checkpoint file."""
    if checkpoint_path and checkpoint_path.exists():
        try:
            with open(checkpoint_path, 'r') as f:
                data = json.load(f)
                print(f"📂 Loaded checkpoint: {len(data.get('processed', {}))} files already processed")
                return data
        except (json.JSONDecodeError, IOError) as e:
            print(f"⚠️  Could not load checkpoint: {e}")
    return {'processed': {}, 'version': 1}


def save_checkpoint(checkpoint_path: Path, data: Dict):
    """Save progress to checkpoint file (atomic write)."""
    if not checkpoint_path:
        return
    
    # Write to temp file first, then rename (atomic on most systems)
    temp_path = checkpoint_path.with_suffix('.tmp')
    try:
        with open(temp_path, 'w') as f:
            json.dump(data, f, indent=2)
        temp_path.replace(checkpoint_path)
    except IOError as e:
        print(f"⚠️  Could not save checkpoint: {e}")


def load_model(model_name: str):
    """Load MLX-VLM model and processor."""
    print(f"\n🔄 Loading model: {model_name}")
    print("   This may take a few minutes on first run (downloading model)...\n")
    
    from mlx_vlm import load
    from mlx_vlm.utils import load_config
    
    model, processor = load(model_name)
    config = load_config(model_name)
    
    print("✅ Model loaded successfully!\n")
    return model, processor, config


def resize_image_if_needed(image_path: Path, max_size: int = 1024) -> Optional[Path]:
    """
    Resize image if it's too large to prevent out-of-memory errors.
    Returns path to temporary resized image, or None if no resize needed.
    """
    import tempfile
    
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            
            # If image is small enough, no need to resize
            if width <= max_size and height <= max_size:
                return None
            
            # Calculate new size maintaining aspect ratio
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            
            # Resize and save to temp file
            resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Convert to RGB if necessary (for PNG with transparency, etc.)
            if resized.mode in ('RGBA', 'P'):
                resized = resized.convert('RGB')
            
            # Save to temp file with same extension
            suffix = image_path.suffix.lower()
            if suffix not in ['.jpg', '.jpeg']:
                suffix = '.jpg'  # Default to jpg for temp files
            
            temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            resized.save(temp_file.name, quality=85)
            
            return Path(temp_file.name)
    except Exception:
        return None


def generate_caption(
    model, 
    processor, 
    config, 
    image_path: Path, 
    prompt: str,
    max_tokens: int = 60,
    temperature: float = 0.0
) -> str:
    """Generate a caption for an image using the VLM."""
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template
    
    # Resize large images to prevent OOM errors
    temp_path = resize_image_if_needed(image_path)
    process_path = temp_path if temp_path else image_path
    
    try:
        # Apply chat template
        formatted_prompt = apply_chat_template(processor, config, prompt, num_images=1)
        
        # Generate caption
        result = generate(
            model,
            processor,
            formatted_prompt,
            [str(process_path)],
            max_tokens=max_tokens,
            temperature=temperature,
            verbose=False
        )
        
        # Extract text from GenerationResult object
        if hasattr(result, 'text'):
            return result.text.strip()
        return str(result).strip()
    finally:
        # Clean up temp file
        if temp_path and temp_path.exists():
            temp_path.unlink()


def process_images(
    images: List[Path],
    model,
    processor,
    config,
    prompt: str,
    dry_run: bool = False,
    checkpoint_path: Optional[Path] = None,
    verbose: bool = False,
    max_length: int = 60
) -> Tuple[int, int, int]:
    """
    Process all images and rename them based on AI captions.
    
    Returns: (success_count, skipped_count, error_count)
    """
    global _shutdown_requested
    
    # Load checkpoint if available
    checkpoint = load_checkpoint(checkpoint_path) if checkpoint_path else {'processed': {}}
    
    # Track used names per directory
    used_names_per_dir: Dict[str, Set[str]] = {}
    
    success_count = 0
    skipped_count = 0
    error_count = 0
    interrupted = False
    
    # Results for dry-run display
    rename_plan: List[Tuple[Path, str]] = []
    
    # Count already processed for accurate progress
    already_processed = sum(1 for img in images if str(img.absolute()) in checkpoint.get('processed', {}))
    if already_processed > 0:
        print(f"⏭️  Skipping {already_processed} already processed files")
    
    # Process images with progress bar
    pbar = tqdm(images, desc="Processing images", unit="img")
    
    for image_path in pbar:
        # Check for shutdown request
        if _shutdown_requested:
            print("\n💾 Saving progress before exit...")
            if checkpoint_path and not dry_run:
                save_checkpoint(checkpoint_path, checkpoint)
            interrupted = True
            break
        
        try:
            # Check if already processed
            image_key = str(image_path.absolute())
            if image_key in checkpoint['processed']:
                skipped_count += 1
                continue
            
            # Validate image can be opened
            try:
                with Image.open(image_path) as img:
                    img.verify()
            except Exception as e:
                if verbose:
                    tqdm.write(f"⚠️  Skipping invalid image: {image_path} ({e})")
                skipped_count += 1
                continue
            
            # Get directory for tracking used names
            dir_key = str(image_path.parent)
            if dir_key not in used_names_per_dir:
                # Initialize with existing files in directory
                used_names_per_dir[dir_key] = {
                    f.name.lower() for f in image_path.parent.iterdir() if f.is_file()
                }
            
            # Generate caption
            pbar.set_postfix({'status': 'generating caption...'})
            caption = generate_caption(model, processor, config, image_path, prompt)
            
            if verbose:
                tqdm.write(f"📝 Caption for {image_path.name}: {caption}")
            
            # Sanitize filename
            new_base = sanitize_filename(caption, max_length=max_length)
            extension = image_path.suffix.lower()
            
            # Get unique filename
            new_filename = get_unique_filename(
                new_base, 
                extension, 
                used_names_per_dir[dir_key],
                image_path.parent
            )
            new_path = image_path.parent / new_filename
            
            # Track this name as used
            used_names_per_dir[dir_key].add(new_filename.lower())
            
            if dry_run:
                # Just record the plan
                rename_plan.append((image_path, new_filename))
                success_count += 1
            else:
                # Perform actual rename
                if image_path != new_path:
                    image_path.rename(new_path)
                    
                    # Update checkpoint
                    checkpoint['processed'][image_key] = {
                        'new_name': new_filename,
                        'caption': caption
                    }
                    
                    # Save checkpoint after each file (for resume capability)
                    if checkpoint_path:
                        save_checkpoint(checkpoint_path, checkpoint)
                    
                    if verbose:
                        tqdm.write(f"✅ {image_path.name} → {new_filename}")
                    
                    success_count += 1
                else:
                    skipped_count += 1
            
            pbar.set_postfix({'status': 'done', 'file': new_filename[:20]})
            
        except Exception as e:
            error_count += 1
            if verbose:
                tqdm.write(f"❌ Error processing {image_path}: {e}")
    
    pbar.close()
    
    # Final checkpoint save
    if checkpoint_path and not dry_run:
        save_checkpoint(checkpoint_path, checkpoint)
    
    if interrupted:
        print("\n" + "="*50)
        print("⏸️  INTERRUPTED - Progress saved!")
        print("="*50)
        print(f"   Run again with --resume to continue from where you left off.")
        print(f"   Checkpoint: {checkpoint_path}")
        print("="*50)
    
    # Display dry-run results
    if dry_run and rename_plan:
        print("\n" + "="*60)
        print("DRY RUN - Proposed Changes:")
        print("="*60 + "\n")
        
        for old_path, new_name in rename_plan:
            rel_path = old_path.parent.name if old_path.parent.name else "."
            print(f"  📁 {rel_path}/")
            print(f"     {old_path.name}")
            print(f"     → {new_name}\n")
        
        print("="*60)
        print(f"Total: {len(rename_plan)} files would be renamed")
        print("="*60)
        print("\nRun without --dry-run to apply these changes.")
    
    return success_count, skipped_count, error_count


def main():
    parser = argparse.ArgumentParser(
        description="Rename images using AI-generated captions (MLX-VLM + Qwen2.5-VL)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preview changes (recommended first)
  python rename_images.py /path/to/images --dry-run

  # Rename with default 32B model (best quality)
  python rename_images.py /path/to/images

  # Use faster 7B model
  python rename_images.py /path/to/images --model 7b

  # Custom caption prompt
  python rename_images.py /path/to/images --prompt "Describe in 3 words"

  # Resume interrupted processing
  python rename_images.py /path/to/images --resume
        """
    )
    
    parser.add_argument(
        'directory',
        type=Path,
        help='Directory containing images to rename'
    )
    
    parser.add_argument(
        '--model', '-m',
        choices=['32b', '7b'],
        default='32b',
        help='Model to use: 32b (best quality, slower) or 7b (faster). Default: 32b'
    )
    
    parser.add_argument(
        '--dry-run', '-n',
        action='store_true',
        help='Preview changes without renaming files'
    )
    
    parser.add_argument(
        '--prompt', '-p',
        default=DEFAULT_PROMPT,
        help='Custom prompt for caption generation'
    )
    
    parser.add_argument(
        '--no-recursive', '-R',
        action='store_true',
        help='Do not search subdirectories'
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from checkpoint (skip already processed files)'
    )
    
    parser.add_argument(
        '--no-checkpoint',
        action='store_true',
        help='Disable checkpoint saving'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed progress'
    )
    
    parser.add_argument(
        '--max-length',
        type=int,
        default=60,
        help='Maximum filename length in characters (default: 60)'
    )
    
    parser.add_argument(
        '--limit', '-l',
        type=int,
        default=None,
        help='Limit the number of files to process (useful for testing)'
    )
    
    args = parser.parse_args()
    
    # Validate directory
    if not args.directory.exists():
        print(f"❌ Error: Directory not found: {args.directory}")
        sys.exit(1)
    
    if not args.directory.is_dir():
        print(f"❌ Error: Not a directory: {args.directory}")
        sys.exit(1)
    
    # Find images
    print(f"\n🔍 Scanning for images in: {args.directory}")
    images = find_images(args.directory, recursive=not args.no_recursive)
    
    if not images:
        print("❌ No images found!")
        sys.exit(1)
    
    print(f"📷 Found {len(images)} images")
    
    # Apply limit if specified
    if args.limit and args.limit < len(images):
        images = images[:args.limit]
        print(f"⚡ Limited to {args.limit} files for testing")
    
    # Checkpoint file
    checkpoint_path = None
    if not args.no_checkpoint:
        checkpoint_path = args.directory / '.image_renamer_checkpoint.json'
        if args.resume and checkpoint_path.exists():
            print(f"📂 Resuming from checkpoint: {checkpoint_path}")
    
    # Setup signal handlers for graceful shutdown
    setup_signal_handlers()
    
    # Load model
    model_name = MODELS[args.model]
    model, processor, config = load_model(model_name)
    
    # Process images
    print(f"\n{'🔬 DRY RUN MODE' if args.dry_run else '🚀 PROCESSING'}")
    print(f"   Model: {args.model} ({model_name})")
    print(f"   Prompt: {args.prompt[:50]}...")
    print(f"   Max filename length: {args.max_length} characters")
    print("\n   Press Ctrl+C to stop and save progress.\n")
    
    success, skipped, errors = process_images(
        images=images,
        model=model,
        processor=processor,
        config=config,
        prompt=args.prompt,
        dry_run=args.dry_run,
        checkpoint_path=checkpoint_path,
        verbose=args.verbose,
        max_length=args.max_length
    )
    
    # Summary
    print("\n" + "="*40)
    print("Summary:")
    print("="*40)
    print(f"  ✅ Processed: {success}")
    print(f"  ⏭️  Skipped:   {skipped}")
    print(f"  ❌ Errors:    {errors}")
    print("="*40)
    
    if not args.dry_run and success > 0:
        print("\n✨ Done! Images have been renamed.")
        if checkpoint_path and checkpoint_path.exists():
            print(f"   Checkpoint saved: {checkpoint_path}")


if __name__ == '__main__':
    main()

