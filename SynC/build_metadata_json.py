import os
import json
from glob import glob

def build_metadata(input_dir, output_dir):
    """
    Reads image_ids_*.txt and prompts_*.txt from input_dir and builds 
    meta_images.json and meta_gt_captions.json in output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    images_list = []
    gt_captions_dict = {}
    
    # Process all image_ids_*.txt and prompts_*.txt pairs
    image_id_files = sorted(glob(os.path.join(input_dir, 'image_ids_*.txt')))
    
    for id_file in image_id_files:
        # Get corresponding prompt file
        file_idx = id_file.split('_')[-1].split('.')[0]
        prompt_file = os.path.join(input_dir, f'prompts_{file_idx}.txt')
        
        if not os.path.exists(prompt_file):
            print(f"Warning: Prompt file {prompt_file} not found. Skipping {id_file}.")
            continue
            
        print(f"Processing pair: {os.path.basename(id_file)} and {os.path.basename(prompt_file)}")
        
        with open(id_file, 'r', encoding='utf-8') as f_id, open(prompt_file, 'r', encoding='utf-8') as f_prompt:
            ids = [line.strip() for line in f_id.readlines()]
            prompts = [line.strip() for line in f_prompt.readlines()]
            
            # Ensure 1-to-1 mapping
            if len(ids) != len(prompts):
                print(f"Warning: Line count mismatch in part {file_idx}. IDs: {len(ids)}, Prompts: {len(prompts)}.")
                # We'll iter up to the minimum length to avoid out of bounds
                
            for img_id, prompt in zip(ids, prompts):
                img_name = f"{img_id}.jpg"
                images_list.append(img_name)
                gt_captions_dict[img_name] = prompt

    # Save meta_images.json
    images_output_path = os.path.join(output_dir, 'meta_images.json')
    print(f"Saving {len(images_list)} image IDs to {images_output_path}...")
    with open(images_output_path, 'w', encoding='utf-8') as f:
        json.dump(images_list, f, indent=4)
        
    # Save meta_gt_captions.json
    captions_output_path = os.path.join(output_dir, 'meta_gt_captions.json')
    print(f"Saving {len(gt_captions_dict)} captions to {captions_output_path}...")
    with open(captions_output_path, 'w', encoding='utf-8') as f:
        json.dump(gt_captions_dict, f, indent=4)
        
    print("Done!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build JSON metadata for SynC")
    parser.add_argument("--input_dir", default="../SynthImgCap/MSCOCO-SD/misc", help="Directory containing txt files")
    parser.add_argument("--output_dir", default="annotations/pcmnet", help="Directory to save json files")
    args = parser.parse_args()
    
    build_metadata(args.input_dir, args.output_dir)