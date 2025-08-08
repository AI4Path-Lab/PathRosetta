import numpy as np
import pandas as pd
import os
import argparse
import logging
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def setup_logging(args):
    """Set up logging configuration"""
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = os.path.join(args.log_dir, f'linear_probing_{timestamp}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    logging.info(f"Starting linear probing at {timestamp}")
    logging.info("Command line arguments:")
    for arg, value in vars(args).items():
        logging.info(f"{arg}: {value}")
    
    return log_filename

def load_patch_embeddings(file_path):
    """Load patch embeddings dictionary from .npy file"""
    try:
        patch_dict = np.load(file_path, allow_pickle=True).item()
        return patch_dict
    except Exception as e:
        logging.error(f"Error loading {file_path}: {str(e)}")
        return None

def linear_probing_per_fold(args):
    """Perform linear probing for each fold separately"""
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    for fold_idx in range(args.nfold):
        fold_num = fold_idx + 1
        logging.info(f"Processing fold {fold_num}/{args.nfold}")
        
        # Load test set CSV
        test_csv_path = os.path.join(args.folds_dir, f"fold{fold_num}_test.csv")
        test_df = pd.read_csv(test_csv_path)
        
        # Collect all patch embeddings and labels
        all_patch_embeddings = []
        all_patch_labels = []
        all_slide_names = []
        all_patch_coords = []
        
        for idx, row in test_df.iterrows():
            slide_path = row["embeddings_filename"]
            slide_name = os.path.splitext(os.path.basename(slide_path))[0]
            slide_label = row["recurrence"]
            
            # Load patch embeddings for this slide
            patch_embeddings_path = os.path.join(args.patch_embeddings_dir, f"{slide_name}.npy")
            
            if not os.path.exists(patch_embeddings_path):
                logging.warning(f"Patch embeddings not found for {slide_name}")
                continue
            
            patch_dict = load_patch_embeddings(patch_embeddings_path)
            if patch_dict is None:
                continue
            
            # Extract embeddings and coordinates
            for coords, embedding in patch_dict.items():
                all_patch_embeddings.append(embedding)
                all_patch_labels.append(slide_label)
                all_slide_names.append(slide_name)
                all_patch_coords.append(coords)
        
        # Convert to numpy arrays
        X = np.array(all_patch_embeddings)
        y = np.array(all_patch_labels)
        
        logging.info(f"Fold {fold_num}: Collected {len(X)} patches from {len(test_df)} slides")
        
        # Train linear probe
        logging.info(f"Training linear probe for fold {fold_num}")
        clf = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
        clf.fit(X, y)
        
        # Get probabilities for each patch
        probs = clf.predict_proba(X)[:, 1]  # Probability of class 1
        
        # Save results per slide
        slide_results = {}
        for i in range(len(all_slide_names)):
            slide_name = all_slide_names[i]
            coords = all_patch_coords[i]
            prob = probs[i]
            
            if slide_name not in slide_results:
                slide_results[slide_name] = []
            
            slide_results[slide_name].append({
                'x': coords[0] if isinstance(coords, tuple) else coords,
                'y': coords[1] if isinstance(coords, tuple) and len(coords) > 1 else None,
                'probability': prob
            })
        
        # Save CSV file for each slide
        for slide_name, results in slide_results.items():
            df_slide = pd.DataFrame(results)
            output_path = os.path.join(args.output_dir, f"{slide_name}.csv")
            df_slide.to_csv(output_path, index=False)
            logging.info(f"Saved probabilities for {slide_name} to {output_path}")
        
        logging.info(f"Completed linear probing for fold {fold_num}")
    
    logging.info("Linear probing completed for all folds")

def main():
    parser = argparse.ArgumentParser(description='Linear Probing on Patch Embeddings')
    
    parser.add_argument('--nfold', default=5, type=int,
                        help='number of folds')
    parser.add_argument('--folds_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/folds_dir/", type=str, 
                        help='directory containing fold CSVs')
    parser.add_argument('--patch_embeddings_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/inference_proj2/patch_embeddings/", type=str, 
                        help='directory containing patch embeddings')
    parser.add_argument('--output_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/linear_probing_results/", type=str, 
                        help='directory to save probability CSVs')
    parser.add_argument('--log_dir', default="/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/logs/", type=str, 
                        help='directory to store log files')
    
    args = parser.parse_args()
    
    # Set up logging
    log_file = setup_logging(args)
    logging.info(f"Log file created at: {log_file}")
    
    # Run linear probing
    linear_probing_per_fold(args)

if __name__ == '__main__':
    main()