import os
import json
import numpy as np
import pickle
from tqdm import tqdm
import glob

# 配置路径
MISC_DIR = "../../SD_COCO/misc"
NPZ_FEATURE_DIR = "../../features/SD_COCO/ViT_B32/_sp0"
OUTPUT_DIR = "../../annotations/pcmnet/"

def load_txt_captions(misc_dir):
    """提取 txt 格式的 caption，返回 {image_id_str: caption} 字典"""
    id2caption = {}
    
    # 找到所有的 image_ids_*.txt 文件
    id_files = sorted(glob.glob(os.path.join(misc_dir, "image_ids_*.txt")))
    
    for id_file in id_files:
        # 获取对应的 prompts_*.txt
        prompt_file = id_file.replace("image_ids_", "prompts_")
        
        if not os.path.exists(prompt_file):
            print(f"Warning: {prompt_file} does not exist, skipping.")
            continue
            
        print(f"Loading paired files: {id_file} & {prompt_file}")
        
        with open(id_file, 'r', encoding='utf-8') as f_id, \
             open(prompt_file, 'r', encoding='utf-8') as f_p:
            
            # 逐行读取，将换行符去掉
            ids = [line.strip() for line in f_id.readlines()]
            prompts = [line.strip() for line in f_p.readlines()]
            
            if len(ids) != len(prompts):
                print(f"Warning: Length mismatch in {id_file} and {prompt_file}")
            
            for img_id, cap in zip(ids, prompts):
                if img_id and cap:
                    id2caption[img_id] = cap
                    
    return id2caption

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 解析原始 txt 标注
    id2caption = load_txt_captions(MISC_DIR)
    print(f"Total loaded captions from txt: {len(id2caption)}")
    
    # 2. 扫描已有的 NPZ 文件
    print(f"Scanning npz features in {NPZ_FEATURE_DIR}...")
    npz_files = [f for f in os.listdir(NPZ_FEATURE_DIR) if f.endswith('.npz')]
    npz_files.sort() # 保证顺序一致
    
    meta_images = []
    meta_gt_captions = {}
    image_features = []
    pcmnet_format = []
    
    print("Processing features and aligning with captions...")
    for npz_file in tqdm(npz_files):
        img_id_str = npz_file.replace('.npz', '')  # 比如 '6000000'
        image_name = f"{img_id_str}.jpg"          # 伪造带后缀的文件名适配 SynC

        # 尝试从字典匹配 caption
        caption = id2caption.get(img_id_str, None)
        if caption is None:
            # 如果没有对应的 caption 则跳过
            continue
            
        # 3. 读取 npz 中的特征向量
        npz_path = os.path.join(NPZ_FEATURE_DIR, npz_file)
        data = np.load(npz_path)
        
        # 提取全局特征 (g_feature), 它的维度是 (1, 512) 
        # 将它压平为一维 (512,) 以防止后续按批次堆叠时出现额外维度
        feat = data['g_feature'].reshape(-1)
        
        meta_images.append(image_name)
        meta_gt_captions[image_name] = caption
        image_features.append(feat)
        
        # 构建 PCM-Net 专属底层格式
        pcmnet_format.append({
            'image_id': img_id_str,
            'caption': caption
        })

    # 如果有成功对齐的文件，才会执行堆叠
    if len(image_features) == 0:
        print("Error: No aligned features found. Please check paths and NPZ files.")
        return

    # 合并为 Numpy 归一化的特征矩阵形状维 (N, dim)
    image_features = np.stack(image_features, axis=0)
    image_features /= np.linalg.norm(image_features, axis=1).reshape(-1, 1)

    # 4. 写入 SynC 需要的结果文件
    print(f"\nTotal aligned items: {len(meta_images)}")
    print(f"Saving merged dataset into {OUTPUT_DIR} ...")
    
    # meta_images.json
    with open(os.path.join(OUTPUT_DIR, 'meta_images.json'), 'w') as f:
        json.dump(meta_images, f)
        
    # meta_gt_captions.json
    with open(os.path.join(OUTPUT_DIR, 'meta_gt_captions.json'), 'w') as f:
        json.dump(meta_gt_captions, f, indent=2)
        
    # image_features_ViTB32.npy
    np.save(os.path.join(OUTPUT_DIR, 'image_features_ViT-B32.npy'), image_features)
    
    # mscoco_caption_anno_train_ViTB32.pkl (供 PCM-Net 使用的字典格式)
    with open(os.path.join(OUTPUT_DIR, 'mscoco_caption_anno_train_ViT-B32.pkl'), 'wb') as f:
        pickle.dump(pcmnet_format, f)
    
    print("Done! 🎉")

if __name__ == '__main__':
    main()
