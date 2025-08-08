import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader

class SpatialAwareAttention(nn.Module):
    def __init__(self, cell_dim=1280, hidden_dim=768, distance_metric='euclidean', use_spatial_bias=True, dropout=0.1):
        super(SpatialAwareAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.distance_metric = distance_metric
        self.use_spatial_bias = use_spatial_bias
        
        # Projection matrices for Q, K, V
        self.query_proj = nn.Linear(cell_dim, hidden_dim)
        self.key_proj = nn.Linear(cell_dim, hidden_dim)
        self.value_proj = nn.Linear(cell_dim, hidden_dim)
        
        # Layer normalizations
        self.pre_norm = nn.LayerNorm(cell_dim)
        self.post_norm = nn.LayerNorm(hidden_dim)
        
        # CLS token (randomly initialized)
        self.cls_token = nn.Parameter(torch.randn(1, 1, cell_dim))
        
        # Dropout for attention
        self.dropout = nn.Dropout(dropout)
        
    def compute_distance_matrix(self, centroids):
        """
        Compute pairwise distances between cell centroids
        Args:
            centroids: tensor of shape [batch_size, num_cells, 2]
        Returns:
            distance_matrix: tensor of shape [batch_size, num_cells+1, num_cells+1]
        """
        batch_size, num_cells, _ = centroids.shape
        
        # # Include a dummy centroid for the CLS token (positioned at origin)
        # cls_centroid = torch.zeros(batch_size, 1, 2).to(centroids.device)
        # all_centroids = torch.cat([cls_centroid, centroids], dim=1)  # [batch_size, num_cells+1, 2]
        
        if self.distance_metric == 'euclidean':
            # # Compute pairwise euclidean distances
            # x = all_centroids.unsqueeze(2)  # [batch_size, num_cells+1, 1, 2]
            # y = all_centroids.unsqueeze(1)  # [batch_size, 1, num_cells+1, 2]
            x = centroids.unsqueeze(2)  # [batch_size, num_cells+1, 1, 2]
            y = centroids.unsqueeze(1)  # [batch_size, 1, num_cells+1, 2]
            distance_matrix = torch.sqrt(torch.sum((x - y) ** 2, dim=-1) + 1e-8)  # [batch_size, num_cells+1, num_cells+1]
        elif self.distance_metric == 'manhattan':
            # # Compute pairwise manhattan distances
            # x = all_centroids.unsqueeze(2)  # [batch_size, num_cells+1, 1, 2]
            # y = all_centroids.unsqueeze(1)  # [batch_size, 1, num_cells+1, 2]
            x = centroids.unsqueeze(2)  # [batch_size, num_cells+1, 1, 2]
            y = centroids.unsqueeze(1)  # [batch_size, 1, num_cells+1, 2]
            distance_matrix = torch.sum(torch.abs(x - y), dim=-1)  # [batch_size, num_cells+1, num_cells+1]
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")
            
        return distance_matrix
        
    def forward(self, patch_coords, cell_embeddings, centroids):
        """
        Args:
            cell_embeddings: tensor of shape [batch_size, num_cells, cell_dim]
            centroids: tensor of shape [batch_size, num_cells, 2]
        Returns:
            cls_token_embedding: tensor of shape [batch_size, hidden_dim]
        """
        batch_size, num_cells, cell_dim = cell_embeddings.shape
        
        # Apply pre-normalization
        cell_embeddings = self.pre_norm(cell_embeddings)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # [batch_size, 1, cell_dim]
        x = torch.cat([cls_tokens, cell_embeddings], dim=1)  # [batch_size, num_cells+1, cell_dim]
        
        # Project to Q, K, V
        q = self.query_proj(x)  # [batch_size, num_cells+1, hidden_dim]
        k = self.key_proj(x)  # [batch_size, num_cells+1, hidden_dim]
        v = self.value_proj(x)  # [batch_size, num_cells+1, hidden_dim]
        
        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float32))
        
        # Add spatial bias if enabled
        if self.use_spatial_bias:
            
            cls_centroid = patch_coords.unsqueeze(0)
            all_centroids = torch.cat([cls_centroid, centroids], dim=1)  # [batch_size, num_cells+1, 2]

            # Compute distance matrix
            distance_matrix = self.compute_distance_matrix(all_centroids)
            
            # Convert distances to bias (negative distance as bias to discourage attention for far away cells)
            spatial_bias = -distance_matrix  # [batch_size, num_cells+1, num_cells+1]
            
            # Add bias to attention scores
            attn_scores = attn_scores + spatial_bias
        
        # Apply softmax and dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # Compute weighted sum of values
        context = torch.matmul(attn_probs, v)  # [batch_size, num_cells+1, hidden_dim]
        
        # Apply post-normalization
        context = self.post_norm(context)
        
        # Return the CLS token embedding only
        cls_token_embedding = context[:, 0, :]  # [batch_size, hidden_dim]
        return cls_token_embedding, attn_probs
        
class TensorFusion(nn.Module):
    def __init__(self, dim1=768, dim2=768, output_dim=768):
        super(TensorFusion, self).__init__()
        # Tensor fusion will create a representation of size (dim1+1)*(dim2+1)
        # We'll project it back to output_dim
        self.projection = nn.Linear((dim1+1)*(dim2+1), output_dim)
        
    def forward(self, x1, x2):
        """
        Tensor fusion of two vectors
        Args:
            x1: tensor of shape [batch_size, dim1]
            x2: tensor of shape [batch_size, dim2]
        Returns:
            fused: tensor of shape [batch_size, output_dim]
        """
        batch_size = x1.shape[0]
        
        # Append 1 to both vectors to include bias
        x1_aug = torch.cat([x1, torch.ones(batch_size, 1).to(x1.device)], dim=1)  # [batch_size, dim1+1]
        x2_aug = torch.cat([x2, torch.ones(batch_size, 1).to(x2.device)], dim=1)  # [batch_size, dim2+1]
        
        # Compute outer product for each sample in the batch
        fusion = torch.bmm(x1_aug.unsqueeze(2), x2_aug.unsqueeze(1))  # [batch_size, dim1+1, dim2+1]
        fusion = fusion.view(batch_size, -1)  # [batch_size, (dim1+1)*(dim2+1)]
        
        # Project to output dimension
        output = self.projection(fusion)  # [batch_size, output_dim]
        return output

class PatchProcessor(nn.Module):
    def __init__(self, patch_dim=1536, cell_dim=1280, hidden_dim=768, distance_metric='euclidean', use_spatial_bias=True, use_cell_ratios=True, use_patch_embeddings=True, patch_embeddings_only=False):
        super(PatchProcessor, self).__init__()

        self.use_cell_ratios = use_cell_ratios
        self.use_patch_embeddings = use_patch_embeddings
        self.patch_embeddings_only = patch_embeddings_only

        if not self.patch_embeddings_only:
            # Cell-level attention
            self.cell_attention = SpatialAwareAttention(
                cell_dim=cell_dim,
                hidden_dim=hidden_dim,
                distance_metric=distance_metric,
                use_spatial_bias=use_spatial_bias
            )

        # Patch embedding projection (only needed if use_patch_embeddings is True)
        if self.use_patch_embeddings:
            self.patch_projection = nn.Linear(patch_dim, hidden_dim)

        if not self.patch_embeddings_only:
            if self.use_cell_ratios:
                # cls embedding projection
                self.cls_projection = nn.Linear(hidden_dim+5, hidden_dim)
            
            # Tensor fusion (only needed if use_patch_embeddings is True)
            if self.use_patch_embeddings:
                self.fusion = TensorFusion(hidden_dim, hidden_dim, hidden_dim)
        
    def forward(self, patch_coords, patch_embedding, cell_embeddings, cell_centroids, cell_ratios=None):
        """
        Process a single patch with its cells
        Args:
            patch_embedding: tensor of shape [batch_size, patch_dim]
            cell_embeddings: tensor of shape [batch_size, num_cells, cell_dim]
            cell_centroids: tensor of shape [batch_size, num_cells, 2]
        Returns:
            patch_repr: tensor of shape [batch_size, hidden_dim]
        """
        if not self.patch_embeddings_only:
            # Get CLS token from cell attention
            cls_token, cellprobs = self.cell_attention(patch_coords, cell_embeddings, cell_centroids)  # [batch_size, hidden_dim]

            if self.use_cell_ratios:
                cls_token = torch.cat((cls_token, cell_ratios), dim=1)
                cls_token = self.cls_projection(cls_token)

            # If not using patch embeddings, return the CLS token directly
            if not self.use_patch_embeddings:
                return cls_token, cellprobs
            else:
                # Project patch embedding
                patch_proj = self.patch_projection(patch_embedding)
                # If using patch embeddings, return the fusion of CLS token and patch embedding
                patch_repr = self.fusion(cls_token, patch_proj)  # [batch_size, hidden_dim]
                return patch_repr, cellprobs

        if self.patch_embeddings_only:
            if self.use_patch_embeddings:
                # Project patch embedding
                patch_proj = self.patch_projection(patch_embedding)  # [batch_size, hidden_dim]
                return patch_proj, None
        
        # # Fuse CLS token with patch embedding
        # patch_repr = self.fusion(cls_token, patch_proj)  # [batch_size, hidden_dim]
        
        # return patch_repr

class AttentionMIL(nn.Module):
    def __init__(self, input_dim=768, hidden_dim1=512, hidden_dim2=256, 
                 projection_dim=1, num_classes=2, dropout=0.1, 
                 aggregation_method='norm'):
        super(AttentionMIL, self).__init__()

        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.projection_dim = projection_dim
        self.aggregation_method = aggregation_method

        # Feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
        )

        # Dual attention mechanism
        self.attention_V = nn.Sequential(
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.Tanh()
        )

        self.attention_U = nn.Sequential(
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.Sigmoid()
        )

        # Projection matrix instead of single vector
        self.attention_weights = nn.Linear(hidden_dim2, projection_dim, bias=False)
        
        # Optional: For dimension reduction from projection_dim to 1
        if self.aggregation_method == 'learnable':
            self.projection_aggregator = nn.Linear(projection_dim, 1, bias=False)

        # Classification layer
        self.classifier = nn.Sequential(
            nn.Linear(in_features=hidden_dim1, out_features=1)
        )

    def forward(self, x):
        """
        Apply attention-based MIL with multidimensional projection
        Args:
            x: tensor of shape [batch_size, num_patches, input_dim]
        Returns:
            logits: tensor of shape [batch_size, num_classes]
            attn_weights: tensor of shape [batch_size, 1, num_patches]
            M: tensor of shape [batch_size, hidden_dim1]
        """
        # Extract features
        x = self.feature_extractor(x)  # [batch_size, num_patches, hidden_dim1]

        # Compute attention scores
        A_V = self.attention_V(x)  # [batch_size, num_patches, hidden_dim2]
        A_U = self.attention_U(x)  # [batch_size, num_patches, hidden_dim2]
        
        # Project to higher dimensional space
        A_proj = self.attention_weights(A_V * A_U)  # [batch_size, num_patches, projection_dim]
        
        # Aggregate projection to scalar attention scores
        if self.projection_dim == 1:
            # Original case, no aggregation needed
            A = A_proj
        elif self.aggregation_method == 'norm':
            # L2 norm of projection vectors
            A = torch.norm(A_proj, dim=2, keepdim=True)  # [batch_size, num_patches, 1]
        elif self.aggregation_method == 'learnable':
            # Learnable aggregation from projection_dim to 1
            A = self.projection_aggregator(A_proj)  # [batch_size, num_patches, 1]
        
        A = A.permute(0, 2, 1)  # [batch_size, 1, num_patches]
        A = F.softmax(A, dim=2)  # Softmax over patches

        # Compute weighted sum of patch representations
        M = torch.matmul(A, x)  # [batch_size, 1, hidden_dim1]
        M = M.view(-1, self.hidden_dim1)  # [batch_size, hidden_dim1]

        # Classify WSI representation
        Y_prob = self.classifier(M)

        # Get the attention weights matrix W
        W = self.attention_weights.weight.transpose(0, 1)  # [hidden_dim2, projection_dim]

        return Y_prob, A, M, W, A_V * A_U

        # return Y_prob, A, M

class CASiiHead(nn.Module):
    def __init__(self, inputd=1024, hd=512, k=10, A_dim=3200, tau=1):
        super(CASiiHead, self).__init__()

        self.hd = hd
        self.k = k
        self.tau = tau
        self.WQ = nn.Sequential(nn.Linear(inputd, hd), nn.Tanh())
        self.WK = nn.Sequential(nn.Linear(inputd, hd), nn.Tanh())
        self.WV = nn.Sequential(nn.Linear(inputd, hd), nn.ReLU())

        self.WA = nn.Linear(A_dim, 1)

        self.classifier = nn.Sequential(
            nn.Linear(in_features=hd, out_features=1)
        )

    def metafusion(self, A):
        A = self.WA(A).squeeze(-1) # m
        topq, _ = torch.topk(A, int(self.k), dim=-1) # top-k query logits
        botq, _ = torch.topk(A, int(self.k), dim=-1, largest=False) # bot-k quesry logits
        A = F.softmax(A/self.tau, dim=1).unsqueeze(2) # mx1
        return A, topq, botq

    def forward(self, x):
        query, key = x
        value = self.WV(query) # mxhd
        query = self.WQ(query) # mxhd 
        key = self.WK(key) # mxhd
        
        q_norm = F.normalize(query, p=2, dim=2) # mxhd
        k_norm = F.normalize(key, p=2, dim=2) # nxhd

        # Top-k keys
        k_norm = k_norm.transpose(2, 1) # hdxn
        A = torch.matmul(q_norm, k_norm) # mxn
        
        # metafusion
        A, topq, botq = self.metafusion(A) # mx1

        # Aggregation
        A = A.permute(0, 2, 1) # 1xm
        z = torch.matmul(A, value) # 1xhd
        z = z.view(-1, self.hd) # hd
        

        Y_prob = self.classifier(z)

        return Y_prob, A


class CASii_MB(nn.Module):
    def __init__(self, inputd=768, hd=512, n_head=2, A_dims=[4000, 4000], k=1, tau=1):
        super(CASii_MB, self).__init__()

        self.hd = hd
        self.k = k
        self.tau = tau
        self.n_head = n_head

        self.heads = nn.ModuleList([CASiiHead(inputd=inputd, hd=hd, k=k, A_dim=d) for d in A_dims])
        
    def forward(self, x):
        logits = torch.empty(1, self.n_head).float().cuda()
        As = [None] * self.n_head
        for c in range(self.n_head):
            logits[0, c], As[c] = self.heads[c]([x[0], x[c+1]])
        Y_hat = torch.topk(logits, 1, dim = 1)[1]
        # Y_prob = F.softmax(logits, dim = 1)

        return Y_hat, logits, As

class WSIClassifier(nn.Module):
    def __init__(self, patch_dim=1536, cell_dim=1280, hidden_dim1=768, hidden_dim2=512, hidden_dim3=256, num_classes=2, 
                 distance_metric='euclidean', use_spatial_bias=True, dropout=0.1, use_cell_ratios=True, 
                 projection_dim=1, aggregation_method='norm', use_patch_embeddings=True, patch_embeddings_only=False, mil='att', lowkeysetlength=0, highkeysetlength=0):
        super(WSIClassifier, self).__init__()

        #Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_cell_ratios = use_cell_ratios
        self.use_patch_embeddings = use_patch_embeddings
        self.patch_embeddings_only = patch_embeddings_only
        self.mil = mil
        self.lowkeysetlength = lowkeysetlength
        self.highkeysetlength = highkeysetlength
        
        # Patch processor
        self.patch_processor = PatchProcessor(
            patch_dim=patch_dim,
            cell_dim=cell_dim,
            hidden_dim=hidden_dim1,
            distance_metric=distance_metric,
            use_spatial_bias=use_spatial_bias,
            use_cell_ratios=use_cell_ratios,
            use_patch_embeddings=use_patch_embeddings,
            patch_embeddings_only=patch_embeddings_only
        )
        
        if self.mil == 'att':
            # Attention MIL
            self.attention_mil = AttentionMIL(
                input_dim=hidden_dim1,
                hidden_dim1=hidden_dim2,
                hidden_dim2=hidden_dim3,
                num_classes=num_classes,
                dropout=dropout,
                aggregation_method=aggregation_method, 
                projection_dim=projection_dim
            )
        elif self.mil == 'casii':
            # CASii MIL
            self.attention_mil = CASii_MB(
                inputd=hidden_dim1,
                hd=hidden_dim2,
                n_head=2,
                A_dims=[self.lowkeysetlength, self.highkeysetlength],
                k=1,
                tau=1
            )

        
    def forward(self, x):
        """
        Forward pass for a WSI
        Args:
            wsi_dict: dictionary of patches, each containing:
                - patch_embedding: tensor of shape [patch_dim]
                - cell_embeddings: tensor of shape [num_cells, cell_dim]
                - cell_centroids: tensor of shape [num_cells, 2]
        Returns:
            logits: tensor of shape [1, num_classes]
            attn_weights: tensor of shape [1, num_patches, 1]
        """
        if self.mil == 'casii':
            wsi_dict, lowkeyset, highkeyset = x
        elif self.mil == 'att':
            wsi_dict = x
        # # Initialize patch embeddings list
        # patch_embeddings = []
        # cellpatchattn = {}
        
        # # Process each patch
        # for coords, patch_data in wsi_dict.items():

        #     # cell_embs = patch_data['cell_embeddings']

        #     # # Skip patches without cells or with empty cell tensors
        #     # if cell_embs is None or cell_embs.shape[0] == 0 or cell_embs.numel() == 0:
        #     #     # print(f"Skipping patch at {coords} with no cells or empty tensor")
        #     #     continue

        #     # Get patch data
        #     # patch_emb = patch_data['patch_embeddings'].to(self.device)  # [1, patch_dim]
        #     # cell_embs = patch_data['cell_embeddings'].to(self.device)  # [1, num_cells, cell_dim]
        #     # cell_cents = patch_data['cell_centroids'].to(self.device)  # [1, num_cells, 2]
        #     patch_coords = patch_data['patch_coords']
        #     patch_emb = patch_data['patch_embeddings']  # [1, patch_dim]
        #     cell_embs = patch_data['cell_embeddings']  # [1, num_cells, cell_dim]
        #     cell_cents = patch_data['cell_centroids'] # [1, num_cells, 2]
        #     if self.use_cell_ratios:
        #         cell_ratios = patch_data['cell_types']
            
        #     # Process patch
        #     if self.use_cell_ratios:
        #         patch_repr, cellprobs = self.patch_processor(patch_coords, patch_emb, cell_embs, cell_cents, cell_ratios)  # [1, hidden_dim]
        #     else:
        #         patch_repr, cellprobs = self.patch_processor(patch_coords, patch_emb, cell_embs, cell_cents)  # [1, hidden_dim]
        #     patch_embeddings.append(patch_repr)
        #     cellpatchattn[patch_coords]['cellattention'] = cellprobs
        #     cellpatchattn[patch_coords]['cellcentroids'] = cell_cents
            
        # # Concatenate all patch embeddings
        # if not patch_embeddings:
        #     raise ValueError("No valid patches with cells found in the WSI")
            
        # patch_embeddings = torch.cat(patch_embeddings, dim=0).unsqueeze(0)  # [1, num_patches, hidden_dim]
        
        # # Apply attention MIL
        # # logits, attn_weights = self.attention_mil(patch_embeddings)  # [1, num_classes], [1, num_patches, 1]
        # if self.mil == 'casii':
        #     Y_hat, logits, As = self.attention_mil((patch_embeddings, lowkeyset, highkeyset))
        #     return Y_hat, logits, As, patch_embeddings
        # elif self.mil == 'att':
        #     Y_prob, attn_weights, slide_embeddings, W_matrix, samples = self.attention_mil(patch_embeddings)  # [1, num_classes], [1, num_patches, 1]
        #     for coords, patch_data in wsi_dict.items():
        #     return Y_prob, attn_weights, slide_embeddings, W_matrix, samples, patch_embeddings
        # Initialize patch embeddings list
        patch_embeddings = []
        cellpatchattn = {}
        coords_list = []  # to keep the patch_coords in order

        # Process each patch
        for coords, patch_data in wsi_dict.items():
            patch_coords = patch_data['patch_coords']
            patch_emb = patch_data['patch_embeddings']  # [1, patch_dim]
            cell_embs = patch_data['cell_embeddings']  # [1, num_cells, cell_dim]
            cell_cents = patch_data['cell_centroids']  # [1, num_cells, 2]
            if self.use_cell_ratios:
                cell_ratios = patch_data['cell_types']
            
            # Process patch
            if self.use_cell_ratios:
                patch_repr, cellprobs = self.patch_processor(patch_coords, patch_emb, cell_embs, cell_cents, cell_ratios)
            else:
                patch_repr, cellprobs = self.patch_processor(patch_coords, patch_emb, cell_embs, cell_cents)
            
            patch_embeddings.append(patch_repr)
            coords_list.append(patch_coords)  # preserve order

            # Initialize nested dictionary for this patch
            cellpatchattn[patch_coords] = {
                'cellattention': cellprobs,
                'cellcentroids': cell_cents
            }

        # Concatenate all patch embeddings
        if not patch_embeddings:
            raise ValueError("No valid patches with cells found in the WSI")

        patch_embeddings = torch.cat(patch_embeddings, dim=0).unsqueeze(0)  # [1, num_patches, hidden_dim]

        # Apply attention MIL
        if self.mil == 'casii':
            Y_hat, logits, As = self.attention_mil((patch_embeddings, lowkeyset, highkeyset))
            return Y_hat, logits, As, patch_embeddings

        elif self.mil == 'att':
            Y_prob, attn_weights, slide_embeddings, W_matrix, samples = self.attention_mil(patch_embeddings)  # [1, num_patches, 1]
            print("Attention weights shape:", attn_weights.shape)

            # Assign attention weights to cellpatchattn
            attn_weights = attn_weights.squeeze(0).squeeze(0)  # [num_patches]
            print("Attention weights shape:", attn_weights.shape)

            for i, coords in enumerate(coords_list):
                cellpatchattn[coords]['patch_attention'] = attn_weights[i].item()

            return Y_prob, attn_weights, slide_embeddings, W_matrix, samples, patch_embeddings, cellpatchattn
