#!/usr/bin/env python3
"""
Image AI Renamer - Web-based GUI

A user-friendly web interface for the Image AI Renamer tool.
Run this script and open http://localhost:5000 in your browser.
"""

import json
import os
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

# Import the core functionality from rename_images
from rename_images import (
    DEFAULT_PROMPT,
    MODELS,
    find_images,
    generate_caption,
    get_unique_filename,
    load_checkpoint,
    load_model,
    sanitize_filename,
    save_checkpoint,
)

from PIL import Image

app = Flask(__name__)

# Global state
state = {
    'processing': False,
    'stop_requested': False,
    'model': None,
    'processor': None,
    'config': None,
    'current_model': None,
    'progress': 0,
    'total': 0,
    'current_file': '',
    'status': 'Ready',
    'logs': [],
    'results': {
        'success': 0,
        'skipped': 0,
        'errors': 0
    }
}

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Image AI Renamer</title>
    <style>
        :root {
            --bg-primary: #1a1a2e;
            --bg-secondary: #16213e;
            --bg-card: #0f3460;
            --accent: #e94560;
            --accent-hover: #ff6b6b;
            --text-primary: #eaeaea;
            --text-secondary: #a0a0a0;
            --success: #4ade80;
            --warning: #fbbf24;
            --error: #ef4444;
            --border-radius: 12px;
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, var(--bg-primary) 0%, var(--bg-secondary) 100%);
            min-height: 100vh;
            color: var(--text-primary);
            padding: 40px 20px;
        }
        
        .container {
            max-width: 900px;
            margin: 0 auto;
        }
        
        header {
            text-align: center;
            margin-bottom: 40px;
        }
        
        h1 {
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 10px;
            background: linear-gradient(90deg, var(--accent), #ff9a9e);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        .subtitle {
            color: var(--text-secondary);
            font-size: 1.1rem;
        }
        
        .card {
            background: var(--bg-card);
            border-radius: var(--border-radius);
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
        }
        
        .card-title {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 16px;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        label {
            display: block;
            margin-bottom: 8px;
            font-size: 0.9rem;
            color: var(--text-secondary);
        }
        
        input[type="text"], input[type="number"], select, textarea {
            width: 100%;
            padding: 12px 16px;
            border: 2px solid rgba(255, 255, 255, 0.1);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.05);
            color: var(--text-primary);
            font-size: 1rem;
            transition: border-color 0.3s, background 0.3s;
        }
        
        input:focus, select:focus, textarea:focus {
            outline: none;
            border-color: var(--accent);
            background: rgba(255, 255, 255, 0.08);
        }
        
        textarea {
            resize: vertical;
            min-height: 80px;
        }
        
        .row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        
        @media (max-width: 600px) {
            .row {
                grid-template-columns: 1fr;
            }
        }
        
        .checkbox-group {
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
        }
        
        .checkbox-item {
            display: flex;
            align-items: center;
            gap: 8px;
            cursor: pointer;
        }
        
        .checkbox-item input[type="checkbox"] {
            width: 20px;
            height: 20px;
            accent-color: var(--accent);
        }
        
        .btn {
            padding: 14px 28px;
            border: none;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        
        .btn-primary {
            background: linear-gradient(135deg, var(--accent), #ff6b6b);
            color: white;
        }
        
        .btn-primary:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(233, 69, 96, 0.4);
        }
        
        .btn-secondary {
            background: rgba(255, 255, 255, 0.1);
            color: var(--text-primary);
        }
        
        .btn-secondary:hover:not(:disabled) {
            background: rgba(255, 255, 255, 0.15);
        }
        
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .button-group {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
        }
        
        .progress-container {
            margin-bottom: 16px;
        }
        
        .progress-bar {
            height: 8px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 4px;
            overflow: hidden;
            margin-bottom: 8px;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--accent), #ff9a9e);
            border-radius: 4px;
            transition: width 0.3s;
        }
        
        .progress-text {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            color: var(--text-secondary);
        }
        
        .status {
            font-size: 1rem;
            margin-bottom: 8px;
        }
        
        .status.processing {
            color: var(--warning);
        }
        
        .status.complete {
            color: var(--success);
        }
        
        .log-container {
            background: rgba(0, 0, 0, 0.3);
            border-radius: 8px;
            padding: 16px;
            max-height: 300px;
            overflow-y: auto;
            font-family: 'Monaco', 'Menlo', 'Consolas', monospace;
            font-size: 0.85rem;
            line-height: 1.6;
        }
        
        .log-entry {
            margin-bottom: 4px;
            word-break: break-all;
        }
        
        .log-success { color: var(--success); }
        .log-warning { color: var(--warning); }
        .log-error { color: var(--error); }
        .log-info { color: var(--text-secondary); }
        
        .stats {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
            margin-top: 16px;
        }
        
        .stat-item {
            text-align: center;
            padding: 16px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 8px;
        }
        
        .stat-value {
            font-size: 2rem;
            font-weight: 700;
        }
        
        .stat-label {
            font-size: 0.85rem;
            color: var(--text-secondary);
            margin-top: 4px;
        }
        
        .stat-success .stat-value { color: var(--success); }
        .stat-warning .stat-value { color: var(--warning); }
        .stat-error .stat-value { color: var(--error); }
        
        .hint {
            font-size: 0.85rem;
            color: var(--text-secondary);
            margin-top: 4px;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🖼️ Image AI Renamer</h1>
            <p class="subtitle">Rename images using AI-generated descriptive captions</p>
        </header>
        
        <div class="card">
            <div class="card-title">📁 Directory</div>
            <div class="form-group">
                <input type="text" id="directory" placeholder="/path/to/your/images" />
                <p class="hint">Enter the full path to your image directory</p>
            </div>
        </div>
        
        <div class="card">
            <div class="card-title">⚙️ Settings</div>
            
            <div class="row">
                <div class="form-group">
                    <label>Model</label>
                    <select id="model">
                        <option value="7b">7B - Fast (~3-5 sec/image)</option>
                        <option value="32b">32B - Best Quality (~15-20 sec/image)</option>
                    </select>
                </div>
                
                <div class="form-group">
                    <label>Max Filename Length</label>
                    <input type="number" id="maxLength" value="60" min="20" max="200" />
                </div>
            </div>
            
            <div class="form-group">
                <label>Caption Prompt</label>
                <textarea id="prompt">{{ default_prompt }}</textarea>
            </div>
            
            <div class="form-group">
                <div class="checkbox-group">
                    <label class="checkbox-item">
                        <input type="checkbox" id="dryRun" checked />
                        <span>Dry Run (preview only)</span>
                    </label>
                    <label class="checkbox-item">
                        <input type="checkbox" id="recursive" checked />
                        <span>Include subdirectories</span>
                    </label>
                    <label class="checkbox-item">
                        <input type="checkbox" id="resume" />
                        <span>Resume from checkpoint</span>
                    </label>
                </div>
            </div>
            
            <div class="button-group">
                <button class="btn btn-primary" id="startBtn" onclick="startProcessing()">
                    ▶ Start Processing
                </button>
                <button class="btn btn-secondary" id="stopBtn" onclick="stopProcessing()" disabled>
                    ⏹ Stop
                </button>
            </div>
        </div>
        
        <div class="card">
            <div class="card-title">📊 Progress</div>
            
            <div class="status" id="status">Ready</div>
            
            <div class="progress-container">
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill" style="width: 0%"></div>
                </div>
                <div class="progress-text">
                    <span id="progressText">0 / 0 images</span>
                    <span id="currentFile"></span>
                </div>
            </div>
            
            <div class="stats">
                <div class="stat-item stat-success">
                    <div class="stat-value" id="successCount">0</div>
                    <div class="stat-label">Processed</div>
                </div>
                <div class="stat-item stat-warning">
                    <div class="stat-value" id="skippedCount">0</div>
                    <div class="stat-label">Skipped</div>
                </div>
                <div class="stat-item stat-error">
                    <div class="stat-value" id="errorCount">0</div>
                    <div class="stat-label">Errors</div>
                </div>
            </div>
        </div>
        
        <div class="card">
            <div class="card-title" style="justify-content: space-between;">
                <span>📝 Log</span>
                <button class="btn btn-secondary" style="padding: 8px 16px; font-size: 0.85rem;" onclick="clearLog()">
                    Clear
                </button>
            </div>
            <div class="log-container" id="logContainer"></div>
        </div>
    </div>
    
    <script>
        let pollInterval = null;
        
        function startProcessing() {
            const data = {
                directory: document.getElementById('directory').value,
                model: document.getElementById('model').value,
                maxLength: parseInt(document.getElementById('maxLength').value),
                prompt: document.getElementById('prompt').value,
                dryRun: document.getElementById('dryRun').checked,
                recursive: document.getElementById('recursive').checked,
                resume: document.getElementById('resume').checked
            };
            
            if (!data.directory) {
                alert('Please enter a directory path');
                return;
            }
            
            fetch('/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            })
            .then(response => response.json())
            .then(result => {
                if (result.error) {
                    alert(result.error);
                } else {
                    document.getElementById('startBtn').disabled = true;
                    document.getElementById('stopBtn').disabled = false;
                    startPolling();
                }
            });
        }
        
        function stopProcessing() {
            fetch('/stop', { method: 'POST' })
                .then(response => response.json())
                .then(() => {
                    document.getElementById('stopBtn').disabled = true;
                });
        }
        
        function startPolling() {
            if (pollInterval) clearInterval(pollInterval);
            pollInterval = setInterval(updateStatus, 500);
        }
        
        function stopPolling() {
            if (pollInterval) {
                clearInterval(pollInterval);
                pollInterval = null;
            }
        }
        
        function updateStatus() {
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    // Update progress
                    const percent = data.total > 0 ? (data.progress / data.total * 100) : 0;
                    document.getElementById('progressFill').style.width = percent + '%';
                    document.getElementById('progressText').textContent = 
                        data.progress + ' / ' + data.total + ' images';
                    document.getElementById('currentFile').textContent = data.current_file;
                    
                    // Update status
                    const statusEl = document.getElementById('status');
                    statusEl.textContent = data.status;
                    statusEl.className = 'status ' + (data.processing ? 'processing' : 'complete');
                    
                    // Update stats
                    document.getElementById('successCount').textContent = data.results.success;
                    document.getElementById('skippedCount').textContent = data.results.skipped;
                    document.getElementById('errorCount').textContent = data.results.errors;
                    
                    // Update logs
                    const logContainer = document.getElementById('logContainer');
                    logContainer.innerHTML = data.logs.map(log => {
                        let cls = 'log-info';
                        if (log.includes('✅')) cls = 'log-success';
                        else if (log.includes('❌')) cls = 'log-error';
                        else if (log.includes('⚠️')) cls = 'log-warning';
                        return '<div class="log-entry ' + cls + '">' + escapeHtml(log) + '</div>';
                    }).join('');
                    logContainer.scrollTop = logContainer.scrollHeight;
                    
                    // Update buttons
                    if (!data.processing) {
                        document.getElementById('startBtn').disabled = false;
                        document.getElementById('stopBtn').disabled = true;
                        stopPolling();
                    }
                });
        }
        
        function clearLog() {
            fetch('/clear_logs', { method: 'POST' });
            document.getElementById('logContainer').innerHTML = '';
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        // Initial status check
        updateStatus();
    </script>
</body>
</html>
'''


def log(message: str):
    """Add a log message."""
    state['logs'].append(message)
    # Keep only last 500 logs
    if len(state['logs']) > 500:
        state['logs'] = state['logs'][-500:]


@app.route('/')
def index():
    """Render the main page."""
    return render_template_string(HTML_TEMPLATE, default_prompt=DEFAULT_PROMPT)


@app.route('/status')
def status():
    """Get current processing status."""
    return jsonify({
        'processing': state['processing'],
        'progress': state['progress'],
        'total': state['total'],
        'current_file': state['current_file'],
        'status': state['status'],
        'logs': state['logs'][-100:],  # Last 100 logs
        'results': state['results']
    })


@app.route('/start', methods=['POST'])
def start():
    """Start processing images."""
    if state['processing']:
        return jsonify({'error': 'Already processing'})
    
    data = request.json
    directory = data.get('directory', '')
    
    if not directory:
        return jsonify({'error': 'No directory specified'})
    
    if not Path(directory).exists():
        return jsonify({'error': f'Directory not found: {directory}'})
    
    # Start processing in background thread
    thread = threading.Thread(
        target=process_images_thread,
        args=(
            directory,
            data.get('model', '7b'),
            data.get('maxLength', 60),
            data.get('prompt', DEFAULT_PROMPT),
            data.get('dryRun', True),
            data.get('recursive', True),
            data.get('resume', False)
        ),
        daemon=True
    )
    thread.start()
    
    return jsonify({'status': 'started'})


@app.route('/stop', methods=['POST'])
def stop():
    """Stop processing."""
    state['stop_requested'] = True
    log("⚠️ Stop requested...")
    return jsonify({'status': 'stopping'})


@app.route('/clear_logs', methods=['POST'])
def clear_logs():
    """Clear log messages."""
    state['logs'] = []
    return jsonify({'status': 'cleared'})


def process_images_thread(directory: str, model_key: str, max_length: int,
                          prompt: str, dry_run: bool, recursive: bool, resume: bool):
    """Background thread for processing images."""
    try:
        state['processing'] = True
        state['stop_requested'] = False
        state['progress'] = 0
        state['total'] = 0
        state['current_file'] = ''
        state['results'] = {'success': 0, 'skipped': 0, 'errors': 0}
        
        directory_path = Path(directory)
        
        # Find images
        log("🔍 Scanning for images...")
        state['status'] = 'Scanning...'
        images = find_images(directory_path, recursive=recursive)
        
        if not images:
            log("❌ No images found!")
            state['status'] = 'No images found'
            return
        
        state['total'] = len(images)
        log(f"📷 Found {len(images)} images")
        
        # Load checkpoint
        checkpoint_path = directory_path / '.image_renamer_checkpoint.json'
        checkpoint = {'processed': {}}
        
        if resume:
            checkpoint = load_checkpoint(checkpoint_path)
        
        # Load model if needed
        model_name = MODELS[model_key]
        
        if state['model'] is None or state['current_model'] != model_key:
            log(f"🔄 Loading model: {model_name}")
            log("   This may take a few minutes on first run...")
            state['status'] = 'Loading model...'
            
            state['model'], state['processor'], state['config'] = load_model(model_name)
            state['current_model'] = model_key
            log("✅ Model loaded!")
        
        # Process images
        log(f"\n{'🔬 DRY RUN MODE' if dry_run else '🚀 PROCESSING'}")
        state['status'] = 'Processing...'
        
        used_names_per_dir = {}
        
        for i, image_path in enumerate(images):
            if state['stop_requested']:
                log("\n⏸️ Stopped by user")
                break
            
            state['progress'] = i + 1
            state['current_file'] = image_path.name[:40]
            
            try:
                # Check if already processed
                image_key = str(image_path.absolute())
                if image_key in checkpoint['processed']:
                    state['results']['skipped'] += 1
                    continue
                
                # Validate image
                try:
                    with Image.open(image_path) as img:
                        img.verify()
                except Exception:
                    state['results']['skipped'] += 1
                    continue
                
                # Get directory for tracking used names
                dir_key = str(image_path.parent)
                if dir_key not in used_names_per_dir:
                    used_names_per_dir[dir_key] = {
                        f.name.lower() for f in image_path.parent.iterdir() if f.is_file()
                    }
                
                # Generate caption
                caption = generate_caption(
                    state['model'],
                    state['processor'],
                    state['config'],
                    image_path,
                    prompt
                )
                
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
                    log(f"📝 {image_path.name} → {new_filename}")
                    state['results']['success'] += 1
                else:
                    if image_path != new_path:
                        image_path.rename(new_path)
                        
                        checkpoint['processed'][image_key] = {
                            'new_name': new_filename,
                            'caption': caption
                        }
                        save_checkpoint(checkpoint_path, checkpoint)
                        
                        log(f"✅ {image_path.name} → {new_filename}")
                        state['results']['success'] += 1
                    else:
                        state['results']['skipped'] += 1
                
            except Exception as e:
                state['results']['errors'] += 1
                log(f"❌ Error: {image_path.name} - {e}")
        
        # Summary
        log("\n" + "="*50)
        log("Summary:")
        log(f"  ✅ Processed: {state['results']['success']}")
        log(f"  ⏭️  Skipped:   {state['results']['skipped']}")
        log(f"  ❌ Errors:    {state['results']['errors']}")
        log("="*50)
        
        if dry_run and state['results']['success'] > 0:
            log(f"\n📋 {state['results']['success']} files would be renamed.")
            log("   Uncheck 'Dry Run' to apply changes.")
        
        state['status'] = 'Complete!'
        
    except Exception as e:
        log(f"❌ Error: {e}")
        state['status'] = 'Error'
        import traceback
        log(traceback.format_exc())
    
    finally:
        state['processing'] = False


def main():
    """Main entry point."""
    port = 5050  # Using 5050 to avoid conflict with macOS AirPlay (port 5000)
    
    print("\n" + "="*50)
    print("🖼️  Image AI Renamer - Web GUI")
    print("="*50)
    print(f"\nOpen your browser to: http://localhost:{port}")
    print("\nPress Ctrl+C to stop the server.\n")
    
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)


if __name__ == '__main__':
    main()
