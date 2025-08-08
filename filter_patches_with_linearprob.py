import os
import numpy as np
import pandas as pd
import glob

# Define paths
npy_dir = '/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/dataset_with_cell_types'
csv_dir = '/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/linear_probing_results'
output_dir = '/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/filtered_dataset'

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Get all .npy files
npy_files = glob.glob(os.path.join(npy_dir, '*.npy'))

print(f"Found {len(npy_files)} .npy files to process")

for npy_file in npy_files:
    try:
        # Get base filename
        base_filename = os.path.basename(npy_file).replace('.npy', '')
        csv_file = os.path.join(csv_dir, base_filename + '.csv')
        
        # Check if corresponding csv exists
        if not os.path.exists(csv_file):
            print(f"CSV file not found for {npy_file}")
            continue
        
        # Load npy file as dictionary
        data_dict = np.load(npy_file, allow_pickle=True).item()
        
        # Read csv file (handle spaces in CSV if present)
        df = pd.read_csv(csv_file, skipinitialspace=True)
        
        # Find top 20% and bottom 20% probabilities
        prob_values = df['probability'].values
        top_threshold = np.percentile(prob_values, 80)  # top 20% means 80th percentile
        bottom_threshold = np.percentile(prob_values, 20)  # bottom 20% means 20th percentile
        
        # Create subset df with top and bottom 20%
        subset_df = df[(df['probability'] >= top_threshold) | (df['probability'] <= bottom_threshold)]
        
        # Create filtered dictionary
        filtered_dict = {}
        
        # Convert x,y to (np.int64(x), np.int64(y)) format and filter
        for _, row in subset_df.iterrows():
            key = (np.int64(row['x']), np.int64(row['y']))
            if key in data_dict:
                filtered_dict[key] = data_dict[key]
            else:
                print(f"Key {key} not found in data_dict for {base_filename}")
                continue
        
        # Save filtered dictionary with same format/structure as original
        output_file = os.path.join(output_dir, os.path.basename(npy_file))
        np.save(output_file, filtered_dict)
        
        print(f"Processed {base_filename}:")
        print(f"  - Original entries: {len(data_dict)}")
        print(f"  - Filtered entries: {len(filtered_dict)}")
        print(f"  - Top threshold: {top_threshold:.4f}")
        print(f"  - Bottom threshold: {bottom_threshold:.4f}")
        print(f"  - Subset size: {len(subset_df)}")
        
    except Exception as e:
        print(f"Error processing {npy_file}: {str(e)}")
        continue

print("\nFiltering complete!")
print(f"Filtered files saved to: {output_dir}")