import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from models.mymodel import WSIClassifier
from dataset.mydataset import WSIDataset
from torch.utils.data import DataLoader
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Mapping from fold to best epoch
best_model_epochs = {0: 13, 1: 12, 2: 16, 3: 2, 4: 3}
model_dir_template = "/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/results/{code}/runs/{code}_s{seed}/fold_{fold}/{epoch}ep_checkpoint.pth.tar"
folds_dir = "/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/lungcancer/folds_dir/"
encoder = "univ2_all"
code = "cellpatchxall_spatial_proj1"
seed = 7

output_slide_dir = "cellpatchxall_spatial_proj1/slide_embeddings"
output_attn_dir = "cellpatchxall_spatial_proj1/cellpatchattn"
os.makedirs(output_slide_dir, exist_ok=True)
os.makedirs(output_attn_dir, exist_ok=True)

save_csv_dir = "cellpatchxall_spatial_proj1/foldwise_results"
os.makedirs(save_csv_dir, exist_ok=True)

args_dict = dict(
    patch_dim=1536,
    cell_dim=1280,
    hidden_dim1=512,
    hidden_dim2=256,
    hidden_dim3=128,
    num_classes=2,
    dropout=0.1,
    projection_dim=1,
    aggregation_method='norm',
    distance_metric='euclidean',
    use_spatial_bias=True,
    use_cell_ratios=False,
    use_patch_embeddings=True,
    patch_embeddings_only=False,
    mil='att'
)

for fold, epoch in best_model_epochs.items():
    print(f"=== Fold {fold} ===")

    # Load test set
    test_csv = os.path.join(folds_dir, f"fold{fold+1}_test.csv")
    df = pd.read_csv(test_csv)
    df['embeddings_filename'] = df['embeddings_filename'].str.replace(
        'dataset', f'dataset_{encoder}', regex=False)
    df = df[df['embeddings_filename'].apply(os.path.exists)].reset_index(drop=True)

    test_paths = df['embeddings_filename'].tolist()
    test_labels = df['recurrence'].tolist()
    test_wsis = df['wsi'].tolist() if 'wsi' in df.columns else [os.path.basename(f).split('.')[0] for f in test_paths]

    # Dataset and Loader
    dataset = WSIDataset(test_paths, test_labels, device, False, -1, seed, 15000)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # Model
    model = WSIClassifier(**args_dict, lowkeysetlength=4000, highkeysetlength=4000)
    model_path = model_dir_template.format(code=code, seed=seed, fold=fold, epoch=epoch)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    model.eval()

    fold_results = []

    with torch.no_grad():
        for i, (inputs, target) in tqdm(enumerate(loader), total=len(loader)):
            target = target.item()
            wsi_name = test_wsis[i]

            # Forward pass
            output, attn_weights, slide_emb, _, _, _, cellpatchattn = model(inputs)

            logit = output.item()
            prob = torch.sigmoid(output).item()
            pred = int(prob >= 0.5)
            correct = int(pred == target)

            # Save embeddings and attention
            np.save(os.path.join(output_slide_dir, f"{wsi_name}.npy"), slide_emb.cpu().numpy())
            np.save(os.path.join(output_attn_dir, f"{wsi_name}.npy"), cellpatchattn)

            # Append results
            fold_results.append({
                "wsi": wsi_name,
                "target": target,
                "output": logit,
                "prob": prob,
                "prediction": pred,
                "correct": correct
            })

    # Save per-fold CSV
    result_df = pd.DataFrame(fold_results)
    result_df.to_csv(os.path.join(save_csv_dir, f"cellpatchxall_spatial_proj1results_fold{fold}.csv"), index=False)
    print(f"Saved results for fold {fold}")

print("Inference completed.")
