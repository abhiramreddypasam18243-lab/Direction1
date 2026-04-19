import os
import torch
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import argparse
import types
from tqdm import tqdm

# Import from the local Cream repository structure
from Cream.EfficientViT.classification.model.efficientvit import EfficientViT, CascadedGroupAttention

# ==========================================
# 1. ARCHITECTURE MONKEY-PATCHING
# ==========================================

def custom_cga_forward(self, x):
    """
    A dynamically injected forward pass for CascadedGroupAttention.
    Calculates Inter-Group Cosine Similarity safely and supports MHSA bypass.
    """
    B, C, H, W = x.shape
    current_ab = self.attention_biases[:, self.attention_bias_idxs]
    feats_in = x.chunk(len(self.qkvs), dim=1)
    feats_out = []
    attns = []
    
    feat = feats_in[0]
    for i, qkv in enumerate(self.qkvs):
        # Variant Control: Use Cascade or bypass it for pure MHSA
        if getattr(self, 'use_cascade', True) and i > 0:
            feat = feat + feats_in[i]
        elif not getattr(self, 'use_cascade', True):
            feat = feats_in[i]
            
        feat = qkv(feat)
        q, k, v = feat.view(B, -1, H, W).split([self.key_dim, self.key_dim, self.d], dim=1)
        q = self.dws[i](q)
        q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
        
        attn = (q.transpose(-2, -1) @ k) * self.scale + current_ab[i]
        attn = attn.softmax(dim=-1)
        
        if not self.training:
            attns.append(attn.detach())
            
        feat = (v @ attn.transpose(-2, -1)).view(B, self.d, H, W)
        feats_out.append(feat)
        
    x = self.proj(torch.cat(feats_out, 1))
    
    # Calculate Inter-Group Cosine Similarity (Appendix A.4)
    if not self.training and len(attns) > 1 and hasattr(self, 'track_similarity') and self.track_similarity:
        attns_tensor = torch.stack(attns, dim=1) # Shape: (B, G, N, N)
        G = attns_tensor.shape[1]
        
        # CPU TRANSFER: Guarantees 0% risk of GPU OOM during evaluation
        flat_attns = attns_tensor.view(B, G, -1).cpu() 
        
        flat_attns_norm = F.normalize(flat_attns, p=2, dim=-1)
        sim_matrix = torch.bmm(flat_attns_norm, flat_attns_norm.transpose(1, 2))
        
        mask = torch.triu(torch.ones(G, G, device=flat_attns.device), diagonal=1).bool()
        batch_sims = sim_matrix[:, mask].mean().item() 
        
        self.accumulated_sim += batch_sims * B
        self.accumulated_samples += B
        
        # AGGRESSIVE CLEANUP
        del attns_tensor, flat_attns, flat_attns_norm, sim_matrix, mask

    return x


def apply_cga_patch(model, variant_type="standard"):
    patched_count = 0
    for module in model.modules():
        if isinstance(module, CascadedGroupAttention):
            module.forward = types.MethodType(custom_cga_forward, module)
            module.track_similarity = True
            module.accumulated_sim = 0.0
            module.accumulated_samples = 0
            
            if variant_type == "mhsa":
                module.use_cascade = False
            else:
                module.use_cascade = True
                
            patched_count += 1
    print(f"[*] Patched {patched_count} CascadedGroupAttention modules for '{variant_type}' variant.")


# ==========================================
# 2. MODEL BUILDER
# ==========================================

def build_model(variant, weight_path, device):
    print(f"[*] Building EfficientViT M4 - Variant: {variant.upper()}")
    
    model_cfg = {
        'img_size': 224, 'patch_size': 16,
        'embed_dim': [128, 256, 384],
        'depth': [1, 2, 3],
        'window_size': [7, 7, 7],
        'kernels': [7, 5, 3, 3]
    }
    
    if variant == "reduced_group":
        model_cfg['num_heads'] = [2, 2, 2]
        print("[!] Note: Reduced group alters channel dims. Weights will drop. (Retraining required for fair ablation).")
    else:
        model_cfg['num_heads'] = [4, 4, 4]

    model = EfficientViT(num_classes=1000, distillation=False, **model_cfg)
    
    if os.path.exists(weight_path):
        print(f"[*] Loading weights from {weight_path}...")
        state_dict = torch.load(weight_path, map_location='cpu')
        
        if 'model' in state_dict: state_dict = state_dict['model']
        elif 'state_dict' in state_dict: state_dict = state_dict['state_dict']
        
        # --- THE FIX: Pre-filter the dictionary for shape mismatches ---
        model_state = model.state_dict()
        filtered_state_dict = {}
        mismatched_keys = 0
        
        for k, v in state_dict.items():
            if k in model_state and v.shape != model_state[k].shape:
                mismatched_keys += 1
                continue # Skip this weight, let it remain randomly initialized
            filtered_state_dict[k] = v
            
        if mismatched_keys > 0:
            print(f"[!] Filtered out {mismatched_keys} parameter tensors due to shape mismatch.")

        # Now load the cleanly filtered dictionary
        missing, unexpected = model.load_state_dict(filtered_state_dict, strict=False)
        # ---------------------------------------------------------------
        
        if len(missing) > 0:
            print(f"[WARNING] {len(missing)} keys missing during load!")
            if variant == "reduced_group":
                print(f"    -> Expected behavior for reduced_group zero-shot. Model requires training on ImageNet-1K.")
    else:
        print(f"[WARNING] Weights not found at {weight_path}. Using random init.")

    apply_cga_patch(model, variant_type=variant)
    
    model.to(device)
    model.eval()
    return model

def get_in1k_classes(data_dir):
    """Dynamically finds the 1000 ImageNet WNIDs to build a label mapping."""
    path_c = os.path.join(data_dir, 'imagenet-c')
    if os.path.exists(path_c):
        for root, dirs, files in os.walk(path_c):
            # Find the first directory level that contains exactly 1000 class folders
            if len(dirs) == 1000:
                return sorted(dirs)
    raise ValueError("Could not find a directory in imagenet-c with 1000 folders to map classes.")


# ==========================================
# 3. EVALUATION PIPELINE
# ==========================================

def evaluate_dataset(model, dataloader, device, desc="Evaluating", subset_mapping=None):
    correct = 0
    total = 0
    
    with torch.inference_mode():
        for images, labels in tqdm(dataloader, desc=desc, leave=False, unit="batch"):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(images)
            
            # THE FIX: Slice the 1000 logits down to the 200 subset classes
            if subset_mapping is not None:
                outputs = outputs[:, subset_mapping]
                
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    return (correct / total) * 100.0 if total > 0 else 0.0

def get_mean_cosine_similarity(model):
    total_sim = 0.0
    layer_count = 0
    
    for module in model.modules():
        if isinstance(module, CascadedGroupAttention) and module.track_similarity:
            if module.accumulated_samples > 0:
                layer_mean = module.accumulated_sim / module.accumulated_samples
                total_sim += layer_mean
                layer_count += 1
            
            module.accumulated_sim = 0.0
            module.accumulated_samples = 0
            
    if layer_count == 0: return 0.0
    return total_sim / layer_count


# ==========================================
# 4. MAIN EXECUTION
# ==========================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Direction 1: CGA Robustness')
    parser.add_argument('--variant', type=str, default='standard', choices=['standard', 'mhsa', 'reduced_group'])
    parser.add_argument('--weights', type=str, default='weights/efficientvit_m4.pth')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")

    val_transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    model = build_model(args.variant, args.weights, device)
    results = {}

    # Get the 1000 base classes to map ImageNet-A and R
    print("\n[*] Extracting original ImageNet-1K class mappings...")
    in1k_classes = get_in1k_classes(args.data_dir)

    path_a = os.path.join(args.data_dir, 'imagenet-a')
    if os.path.exists(path_a):
        print("\n[*] Evaluating ImageNet-A...")
        loader_a = DataLoader(ImageFolder(path_a, transform=val_transform), batch_size=args.batch_size, shuffle=False, num_workers=4)
        mapping_a = [in1k_classes.index(c) for c in loader_a.dataset.classes]
        acc_a = evaluate_dataset(model, loader_a, device, desc="ImageNet-A", subset_mapping=mapping_a)
        sim_a = get_mean_cosine_similarity(model)
        results['ImageNet-A'] = {'Acc': acc_a, 'Sim': sim_a}
        print(f"    -> Acc: {acc_a:.2f}%, Cosine Sim: {sim_a:.4f}")

    path_r = os.path.join(args.data_dir, 'imagenet-r')
    if os.path.exists(path_r):
        print("\n[*] Evaluating ImageNet-R...")
        loader_r = DataLoader(ImageFolder(path_r, transform=val_transform), batch_size=args.batch_size, shuffle=False, num_workers=4)
        mapping_r = [in1k_classes.index(c) for c in loader_r.dataset.classes]
        acc_r = evaluate_dataset(model, loader_r, device, desc="ImageNet-R", subset_mapping=mapping_r)
        sim_r = get_mean_cosine_similarity(model)
        results['ImageNet-R'] = {'Acc': acc_r, 'Sim': sim_r}
        print(f"    -> Acc: {acc_r:.2f}%, Cosine Sim: {sim_r:.4f}")

    path_c = os.path.join(args.data_dir, 'imagenet-c')
    if os.path.exists(path_c):
        print("\n[*] Evaluating ImageNet-C (Blur Corruptions)...")
        corruptions = [d for d in os.listdir(path_c) if os.path.isdir(os.path.join(path_c, d))]
        
        total_c_acc = 0.0
        total_c_sim = 0.0
        c_count = 0
        
        for corruption in corruptions:
            for severity in range(1, 6):
                sev_path = os.path.join(path_c, corruption, str(severity))
                if not os.path.exists(sev_path): continue
                
                loader_c = DataLoader(ImageFolder(sev_path, transform=val_transform), batch_size=args.batch_size, shuffle=False, num_workers=4)
                
                # Dynamic description for the progress bar
                desc = f"IN-C {corruption[:6]} S{severity}" 
                acc_c = evaluate_dataset(model, loader_c, device, desc=desc)
                sim_c = get_mean_cosine_similarity(model)
                
                # CACHE CLEAR: Prevents VRAM fragmentation across 75 evaluations
                torch.cuda.empty_cache() 
                
                total_c_acc += acc_c
                total_c_sim += sim_c
                c_count += 1
                print(f"    -> {corruption} (Sev {severity}): Acc: {acc_c:.2f}%, Sim: {sim_c:.4f}")
                
        if c_count > 0:
            results['ImageNet-C (Mean Acc)'] = total_c_acc / c_count
            results['ImageNet-C (Mean Sim)'] = total_c_sim / c_count
            print(f"    => Mean ImageNet-C Blur Accuracy: {results['ImageNet-C (Mean Acc)']:.2f}%")
            print(f"    => Mean ImageNet-C Blur Similarity: {results['ImageNet-C (Mean Sim)']:.4f}")

    print("\n" + "="*40)
    print("FINAL ABLATION RESULTS:")
    print("="*40)
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"{k}: Acc={v['Acc']:.2f}%, Sim={v['Sim']:.4f}")
        else:
            print(f"{k}: {v:.4f}")