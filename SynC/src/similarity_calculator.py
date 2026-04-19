import os
import torch
import numpy as np
from tqdm import tqdm
from nltk.stem import WordNetLemmatizer
import nltk
from .utils import simRetrievalGetPath, simClipsGetPath


def simRetrieval(knn_image, gt_caption_features, args):
    # require Isyn, Cgt embedding
    similarity_path, index_path = simRetrievalGetPath(args)

    if not os.path.exists(similarity_path):
        similarity = []
        index = []
        datasource_caption_features = gt_caption_features

        if args.mapping_strategy == 'oneToOne':
            for i in tqdm(range(len(gt_caption_features))):
                retrieved_captions = knn_image[i]
                retrieved_features = [torch.tensor(datasource_caption_features[n]) for n in retrieved_captions] # gt_caption_features -> datasetore_caption_features
                retrieved_features = torch.stack(retrieved_features, dim=0).to(args.device)

                caption_feature = torch.tensor(gt_caption_features[i]).to(args.device)
                sim = retrieved_features @ caption_feature
                sim = max(sim)
                similarity.append(float(sim.cpu()))
                index.append(i)
                    
        elif args.mapping_strategy in ['oneToMany']:
            # 建立全局只读特征字典，仅发生一次内存到显存的转移
            global_source_features = torch.tensor(datasource_caption_features, dtype=torch.half, device=args.device)
            global_gt_features = torch.tensor(gt_caption_features, dtype=torch.half, device=args.device)

            # 收集目标特征在字典中的行号ID
            for i in tqdm(range(len(gt_caption_features))):
                neighbor = args.knn_text[i]
                
                # 收集ID索引，不提取实际特征
                curr_indices = []
                for neigh in neighbor:
                    retrieved_captions = knn_image[neigh]
                    curr_indices.append(retrieved_captions) # 注意这里是 append 保持二维
                
                # 将当前索引转换成 Tensor 形状是 [Num_Neighbors, K_Retrieved]
                curr_indices_tensor = torch.tensor(curr_indices, dtype=torch.long, device=args.device)

                # curr_retrieved 形状是 [Num_Neighbors, K_Retrieved, Feature_Dim]
                curr_retrieved = global_source_features[curr_indices_tensor]
                
                # 查询特征 [Feature_Dim]
                curr_gt = global_gt_features[i]
                
                # 计算相似度，矩阵乘后形状: [Num_Neighbors, K_Retrieved]
                sim = curr_retrieved @ curr_gt
                
                # 对每个邻居组(K_Retrieved)取最大相似度，结果降维为 [Num_Neighbors]
                sim, _ = torch.max(sim, dim=1) 
                
                # 运算后将数据拉回CPU进行处理
                sim_cpu = sim.cpu().numpy()

                idx = np.argmax(sim_cpu)
                similarity.append(float(sim_cpu[idx]))
                index.append(neighbor[idx])

        similarity = np.array(similarity)
        index = np.array(index)
        np.save(similarity_path, similarity)
        np.save(index_path, index)
    else:
        similarity = np.load(similarity_path)
        index = np.load(index_path)

    return list(zip(similarity, index))

def simClips(image_features, gt_caption_features, args):
    # require Isyn, Cgt embedding
    similarity_path, index_path = simClipsGetPath(args)

    if not os.path.exists(similarity_path):
        similarity = []
        index = []
        if args.mapping_strategy == 'oneToOne':
            for i in tqdm(range(len(image_features))):
                sim = image_features[i] @ gt_caption_features[i].T
                similarity.append(sim)
                index.append(i)
                    
        elif args.mapping_strategy in ['oneToMany']:
            im_feats = torch.tensor(image_features).to(args.device)
            cap_feats = torch.tensor(gt_caption_features).to(args.device)
            for i in tqdm(range(len(im_feats))):
                neighbor = args.knn_text[i]
                text_emb = cap_feats[i]
                image_emb = torch.stack([im_feats[neigh] for neigh in neighbor], dim=0)

                sim = text_emb @ image_emb.T
                sim = sim.cpu()
                idx = np.argmax(sim)

                similarity.append(sim[idx])
                index.append(neighbor[idx])

        similarity = np.array(similarity)
        index = np.array(index)
        np.save(similarity_path, similarity)
        np.save(index_path, index)
    else:
        similarity = np.load(similarity_path)
        index = np.load(index_path)

    return list(zip(similarity, index))

