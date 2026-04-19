import os
import glob
from tqdm import tqdm

src_base = '../SynthImgCap/MSCOCO-SD/images'
dest_dir = '../SynC/annotations/pcmnet/images'

os.makedirs(dest_dir, exist_ok=True)

# Find all split directories
split_dirs = glob.glob(os.path.join(src_base, "split_*_jpg"))

total_linked = 0
total_skipped = 0

for split_dir in split_dirs:
    print(f"Processing directory: {split_dir}")
    images = glob.glob(os.path.join(split_dir, "*.jpg"))
    
    for img_path in tqdm(images):
        img_name = os.path.basename(img_path)
        dest_path = os.path.join(dest_dir, img_name)
        
        # Check if symlink already exists
        if os.path.exists(dest_path) or os.path.islink(dest_path):
            total_skipped += 1
            continue
            
        try:
            os.symlink(img_path, dest_path)
            total_linked += 1
        except Exception as e:
            print(f"Failed to link {img_path}: {e}")

print(f"Done! Newly linked: {total_linked}. Skipped (already existed): {total_skipped}.")
