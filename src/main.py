import yaml
import json
import os
import sys
import logging
import torch

# Patch torch.load to bypass weights_only=True default in PyTorch 2.6+
_original_load = torch.load
def safe_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_load(*args, **kwargs)
torch.load = safe_load

from src.pipeline import Pipeline

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("main")

def main():
    cameras_file = "config/cameras.yaml"
    lines_file = "config/lines.json"
    
    if not os.path.exists(cameras_file):
        logger.error(f"Config file not found: {cameras_file}")
        sys.exit(1)
        
    with open(cameras_file, 'r') as f:
        config = yaml.safe_load(f)
        
    cameras = config.get("cameras", [])
    if not cameras:
        logger.error("No cameras configured.")
        sys.exit(1)
        
    # For this script, we'll just run the first camera configured.
    # To run multiple, you would spawn Pipeline in separate processes.
    cam_config = cameras[0]
    cam_id = cam_config['id']
    
    if not os.path.exists(lines_file):
        logger.error(f"Lines config not found: {lines_file}. Please run src/tools/line_editor.py first.")
        sys.exit(1)
        
    with open(lines_file, 'r') as f:
        lines_data = json.load(f)
        
    if cam_id not in lines_data:
        logger.error(f"No line configuration found for camera {cam_id} in {lines_file}. Please run the line editor tool.")
        sys.exit(1)
        
    line_config = lines_data[cam_id]
    
    pipeline = Pipeline(cam_config, line_config)
    pipeline.run()

if __name__ == "__main__":
    main()
