import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import random

# Custom Dataset for WSIs
class WSIDataset(Dataset):
    def __init__(self, wsi_paths, labels, device, use_cell_ratios=True, use_single_cell=-1, seed=7, nsamples=15000, split='train'):
        """
        Dataset for WSIs
        Args:
            wsi_paths: list of paths to WSI .npy files
            labels: list of labels for each WSI
        """
        random.seed(seed)
        self.wsi_paths = wsi_paths
        # if use_cell_ratios:
        #     self.wsi_paths = [s.replace("dataset", "dataset_with_types") for s in self.wsi_paths]
        # self.wsi_paths = [s.replace("dataset", "dataset_with_cell_types") for s in self.wsi_paths]
        self.labels = labels
        self.device = device
        self.use_cell_ratios = use_cell_ratios
        self.use_single_cell = use_single_cell
        self.nsamples = nsamples
        self.split = split

    def __len__(self):
        return len(self.wsi_paths)
        
    def __getitem__(self, idx):
        # Load WSI dictionary from .npy file
        wsi_dict = np.load(self.wsi_paths[idx], allow_pickle=True).item()
        label = self.labels[idx]
        
        # Convert numpy arrays to tensors
        processed_dict = {}
        for coords, patch_data in wsi_dict.items():

            cell_embs = patch_data['cell_embeddings']
            if len(cell_embs) == 0:
                continue

            if self.use_cell_ratios:
                processed_dict[coords] = {
                    'patch_coords': torch.from_numpy(np.array(coords)).float().to(self.device),
                    'patch_embeddings': torch.from_numpy(patch_data['patch_embeddings']).float().to(self.device),
                    'cell_embeddings': torch.from_numpy(np.array(patch_data['cell_embeddings'])).float().to(self.device),
                    'cell_centroids': torch.from_numpy(np.array(patch_data['cell_centroids'])).float().to(self.device),
                    'cell_types': torch.from_numpy(np.array(patch_data['cell_types'])).float().to(self.device)
                }
            elif not self.use_single_cell == -1:
                # Convert cells_in_patch to numpy array if it isn't already
                cells_in_patch = np.array(patch_data['cells_in_patch'])
                
                # Find indices where cells_in_patch equals self.use_single_cell
                matching_indices = np.where(cells_in_patch == self.use_single_cell)[0]
                
                # Filter the arrays to only include the matching cells
                filtered_cell_embeddings = np.array(patch_data['cell_embeddings'])[matching_indices]
                filtered_cell_centroids = np.array(patch_data['cell_centroids'])[matching_indices]
                
                processed_dict[coords] = {
                    'patch_coords': torch.from_numpy(np.array(coords)).float().to(self.device),
                    'patch_embeddings': torch.from_numpy(patch_data['patch_embeddings']).float().to(self.device),
                    'cell_embeddings': torch.from_numpy(filtered_cell_embeddings).float().to(self.device),
                    'cell_centroids': torch.from_numpy(filtered_cell_centroids).float().to(self.device)
                }
            else:
                processed_dict[coords] = {
                    'patch_coords': torch.from_numpy(np.array(coords)).float().to(self.device),
                    'patch_embeddings': torch.from_numpy(patch_data['patch_embeddings']).float().to(self.device),
                    'cell_embeddings': torch.from_numpy(np.array(patch_data['cell_embeddings'])).float().to(self.device),
                    'cell_centroids': torch.from_numpy(np.array(patch_data['cell_centroids'])).float().to(self.device)
                }

        # If there are more than nsamples patches, randomly sample nsamples
        if len(processed_dict) > self.nsamples and self.split == 'train':
            sampled_keys = random.sample(list(processed_dict.keys()), self.nsamples)
            processed_dict = {k: processed_dict[k] for k in sampled_keys}
            

            
        return processed_dict, label