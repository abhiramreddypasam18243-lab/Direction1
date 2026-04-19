import os
import torch
from Cream.EfficientViT.classification.model.efficientvit import EfficientViT

def perform_reduced_group_surgery():
    print("[*] Starting Reduced-Group Weight Surgery...")
    
    base_weight_path = 'weights/efficientvit_m4.pth'
    new_weight_path = 'weights/efficientvit_m4_reduced_init.pth'
    
    if not os.path.exists(base_weight_path):
        raise FileNotFoundError(f"Cannot find base weights at {base_weight_path}")

    # 1. Build the target 2-Head Architecture
    print("    -> Building 2-Head architecture...")
    model_cfg = {
        'img_size': 224, 'patch_size': 16,
        'embed_dim': [128, 256, 384],
        'depth': [1, 2, 3],
        'window_size': [7, 7, 7],
        'kernels': [7, 5, 3, 3],
        'num_heads': [2, 2, 2] # The crucial reduction
    }
    target_model = EfficientViT(num_classes=1000, distillation=False, **model_cfg)
    target_state = target_model.state_dict()

    # 2. Load the base 4-Head weights
    print("    -> Loading base 4-Head weights...")
    base_state_dict = torch.load(base_weight_path, map_location='cpu')
    if 'model' in base_state_dict: 
        base_state_dict = base_state_dict['model']
    elif 'state_dict' in base_state_dict: 
        base_state_dict = base_state_dict['state_dict']

    # 3. Perform the Surgical Filter
    print("    -> Splicing compatible weights...")
    spliced_state_dict = {}
    pruned_count = 0
    kept_count = 0

    for key, base_tensor in base_state_dict.items():
        if key in target_state:
            if base_tensor.shape == target_state[key].shape:
                spliced_state_dict[key] = base_tensor
                kept_count += 1
            else:
                # Shape mismatch (e.g., 4 heads vs 2 heads). 
                # We use the target model's randomly initialized tensor instead.
                spliced_state_dict[key] = target_state[key]
                pruned_count += 1
        else:
            # Key doesn't exist in target model at all
            pass 

    # Ensure all target keys are present (catch anything missed)
    for key in target_state.keys():
        if key not in spliced_state_dict:
            spliced_state_dict[key] = target_state[key]

    print(f"    -> Surgery Stats: {kept_count} tensors retained | {pruned_count} attention tensors reset.")

    # 4. Save the new hybrid state dictionary
    print("    -> Saving new weights...")
    torch.save({'model': spliced_state_dict}, new_weight_path)
    
    print(f"[+] Reduced-Group Surgery Complete!")
    print(f"    -> Saved ready-to-train weights to: {new_weight_path}")

if __name__ == '__main__':
    perform_reduced_group_surgery()