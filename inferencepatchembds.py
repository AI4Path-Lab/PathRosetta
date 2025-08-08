import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import argparse
from torch.utils.data import DataLoader
import logging
from datetime import datetime
from sklearn.metrics import roc_auc_score

# Import model and dataset classes
from models.mymodel import WSIClassifier
from dataset.mydataset import WSIDataset

def setup_logging(args):
    """Set up logging configuration"""
    # Create log directory if it doesn't exist
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
    
    # Create log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = os.path.join(args.log_dir, f'inference_{timestamp}_{args.fold_idx}_{args.split}.log')
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    # Log initial setup information
    logging.info(f"Starting inference run at {timestamp}")
    logging.info("Command line arguments:")
    for arg, value in vars(args).items():
        logging.info(f"{arg}: {value}")
    
    return log_filename

def load_model(args, fold_idx, epoch):
    """
    Load model for a specific fold and epoch
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = WSIClassifier(
        patch_dim=args.patch_dim,
        cell_dim=args.cell_dim,
        hidden_dim1=args.hidden_dim1,
        hidden_dim2=args.hidden_dim2,
        hidden_dim3=args.hidden_dim3,
        num_classes=args.num_classes,
        distance_metric=args.distance_metric,
        use_spatial_bias=args.use_spatial_bias,
        use_cell_ratios=args.use_cell_ratios,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
        aggregation_method=args.aggregation_method
    )
    
    checkpoint_path = os.path.join(args.save, f"fold_{fold_idx}", f"{epoch}ep_checkpoint.pth.tar")
    
    if checkpoint_path is None:
        logging.error(f"No checkpoint found for fold {fold_idx}, epoch {epoch}")
        raise FileNotFoundError(f"No checkpoint found for fold {fold_idx}, epoch {epoch}")
    
    logging.info(f"Loading model from {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path)
    if 'state_dict' in checkpoint:
        print("state_dict")
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    logging.info(f"Successfully loaded checkpoint for fold {fold_idx}, epoch {epoch}")
    
    model.cuda()
    model.eval()
    
    return model

def run_inference(args):
    """
    Run inference for each fold and save results
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create output directories
    os.makedirs(args.patch_embeddings_dir, exist_ok=True)
    
    # Dictionary to map fold to epoch
    fold_to_epoch = {
        0: 8,
        1: 11,
        2: 2,
        3: 9,
        4: 11
    }
    
    # Process each fold
    for fold_idx in range(args.nfold):
        if not fold_idx==args.fold_idx:
            continue
        fold_num = fold_idx + 1  # Fold numbering starts from 1
        logging.info(f"Processing fold {fold_num}/{args.nfold}")
        
        # Load model for this fold
        model = load_model(args, fold_idx, fold_to_epoch[fold_idx])

        # Process each split (train, val, test)
        for split in ['train', 'val', 'test']:
            if not split==args.split:
                continue
            logging.info(f"Processing {split} split for fold {fold_num}")
            
            # Load dataset
            dataset_df = pd.read_csv(f"{args.folds_dir}fold{fold_num}_{split}.csv")
            wsi_paths = dataset_df["embeddings_filename"].tolist()
            wsi_labels = dataset_df["recurrence"].tolist()
            
            # Create dataset and dataloader
            dataset = WSIDataset(wsi_paths, wsi_labels, device)
            dataloader = DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=False
            )

            # Run inference
            with torch.no_grad():
                for i, data in enumerate(dataloader):
                    wsi_dict, target = data
                    target = target.cuda().float()
                    
                    try:
                        # Forward pass
                        output, attention_weights, slide_embeddings, W_matrix, samples, patch_embeddings = model(wsi_dict)
                        output = output.view(-1).float()

                        # Get filename from the original paths list
                        full_path = wsi_paths[i]
                        filename = os.path.basename(full_path)
                        filename_base = os.path.splitext(filename)[0]

                        # Process patch embeddings for test set only
                        if split == "test":
                            # Create dictionary to store patch coords and embeddings
                            patch_dict = {}
                            
                            # Convert patch embeddings tensor to numpy
                            patch_embeddings_np = patch_embeddings.squeeze(0).cpu().numpy()  # shape: (num_of_patches, 768)
                            
                            # Get the coordinates from wsi_dict in order
                            coords_list = list(wsi_dict.keys())
                            
                            # Map coordinates to embeddings
                            for idx, coords in enumerate(coords_list):
                                # Extract patch coordinates as key
                                coords_tuple = tuple(coords) if isinstance(coords, list) else coords
                                
                                # Get the corresponding embedding from model output
                                patch_embedding = patch_embeddings_np[idx]
                                
                                # Store in dictionary
                                patch_dict[coords_tuple] = patch_embedding
                            
                            # Save the dictionary to .npy file
                            patch_embeddings_file = os.path.join(
                                args.patch_embeddings_dir, 
                                f"{filename_base}.npy"
                            )
                            np.save(patch_embeddings_file, patch_dict)
                            logging.info(f"Saved patch embeddings dictionary for {filename_base}")

                        
                        logging.info(f"Processed {i+1}/{len(dataloader)} - {filename}")
                    except Exception as e:
                        logging.error(f"Error processing sample {i}: {str(e)}")
                        continue
            logging.info(f"Finished processing {split} split for fold {fold_num}")
    logging.info(f"Finished processing fold {fold_num}")
    logging.info("Inference completed for all folds and splits.")
    logging.info("All patch embeddings saved successfully.")
    logging.info("Inference completed successfully.")

def main():
    parser = argparse.ArgumentParser(description='Inference for Lung Cancer Recurrence Prediction')
    
    parser.add_argument('--arch', default='WSIClassifier', type=str,
                        help='architecture')
    parser.add_argument('--data', default='WSIDataset', type=str,
                        help='dataset')    
    parser.add_argument('--seed', default=7, type=int,
                        help='torch random seed')                
    parser.add_argument('--nfold', default=5, type=int,
                        help='number of fold')                         
    parser.add_argument('--fold_idx', default=0, type=int,
                        help='fold idx')                                
    parser.add_argument('--split', default='test', type=str,
                        help='split type')                    
    parser.add_argument('-b', '--batch_size', default=1, type=int,
                        help='batch size')          
    parser.add_argument('--epochs', default=100, type=int,
                        help='number of epochs')   
    parser.add_argument('--patch_dim', default=1536, type=int,
                        help='patch dim')   
    parser.add_argument('--cell_dim', default=1280, type=int,
                        help='cell dim')         
    parser.add_argument('--hidden_dim1', default=768, type=int,
                        help='hidden layer dim')        
    parser.add_argument('--hidden_dim2', default=512, type=int,
                        help='hidden layer dim')            
    parser.add_argument('--hidden_dim3', default=256, type=int,
                        help='hidden layer dim')              
    parser.add_argument('--num_classes', default=2, type=int,
                        help='number of classes')    
    parser.add_argument('--distance_metric', default='euclidean', type=str, 
                        help='distance metric for spatial bias')  
    parser.add_argument('--use_spatial_bias', action='store_true', 
                        default=True, help='use spatial bias')  
    parser.add_argument('--use_cell_ratios', action='store_true', 
                        default=False, help='use cell ratios')                            
    parser.add_argument('--code', default='cellpatchxmil_biaspluscell_proj_3', type=str,
                        help='exp code')                        
    parser.add_argument('-t', '--threshold', default=0.5, type=float,
                        help='accuracy threshold') 
    parser.add_argument('--lr', default=5e-5, type=float, 
                        help='init learning rate')  
    parser.add_argument('--dropout', default=0.1, type=float, 
                        help='droupout rate')   
    parser.add_argument('--reg', type=float, default=1e-5,
                        help='weight decay (default: 1e-5)')
    parser.add_argument('--weighted_sample', action='store_true', 
                        default=False, help='enable weighted sampling')                    
    parser.add_argument('--freq', default=100, type=int, 
                        help='training log display frequency')                              
    parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                        help='evaluate model on validation set')  
    parser.add_argument('--pretrained', default='', type=str, 
                        help='pretrained model for validate')                        
    parser.add_argument('--pw', default=1, type=int, 
                        help='factor to multiply ratio of positive class by it')        
    parser.add_argument('--patience', default=20, type=int, 
                        help='early stopping patience') 
    parser.add_argument('--stop_epoch', default=5, type=int, 
                        help='start epoch to activate early stopping counting') 
    parser.add_argument('--monitor', default='auc', type=str, 
                        help='value to monitor for early stopping')                     
    parser.add_argument('--num_workers', default=0, type=int, 
                        help='number of workers')                     
    parser.add_argument('--projection_dim', default=2, type=int, 
                        help='attention weights projection dimension')                     
    parser.add_argument('--aggregation_method', default='norm', type=str, 
                        help='aggregation method')

    # I/O directories
    parser.add_argument('--folds_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/folds_dir/", type=str, 
                        help='labels csv file path')
    parser.add_argument('--log_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/logs/", type=str, 
                        help='directory to store log files')
    parser.add_argument('--save', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/results//cellpatchxmil_spatial_bias_proj_2/runs/cellpatchxmil_spatial_bias_proj_2_s7", type=str, 
                        help='directory to load models from')
    parser.add_argument('--patch_embeddings_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/inference_proj2/patch_embeddings/", type=str, 
                    help='directory to save patch embeddings dictionaries')
    
    args = parser.parse_args()
    
    # Set up logging
    log_file = setup_logging(args)
    logging.info(f"Log file created at: {log_file}")
    
    # Run inference
    run_inference(args)

if __name__ == '__main__':
    main()