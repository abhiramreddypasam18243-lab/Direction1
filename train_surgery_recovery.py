import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import argparse
import types
from tqdm import tqdm

from Cream.EfficientViT.classification.model.efficientvit import EfficientViT, CascadedGroupAttention

# ==========================================
# 1. ARCHITECTURE PATCH (For MHSA Variant)
# ==========================================
def custom_cga_forward_train(self, x):
    """ Simplified forward pass specifically for MHSA training. """
    B, C, H, W = x.shape
    trainingab = self.attention_biases[:, self.attention_bias_idxs]
    feats_in = x.chunk(len(self.qkvs), dim=1)
    feats_out = []
    
    feat = feats_in[0]
    for i, qkv in enumerate(self.qkvs):
        if getattr(self, 'use_cascade', True) and i > 0:
            feat = feat + feats_in[i]
        elif not getattr(self, 'use_cascade', True):
            feat = feats_in[i]
            
        feat = qkv(feat)
        q, k, v = feat.view(B, -1, H, W).split([self.key_dim, self.key_dim, self.d], dim=1)
        q = self.dws[i](q)
        q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
        
        attn = (q.transpose(-2, -1) @ k) * self.scale + (trainingab[i] if self.training else self.ab[i])
        attn = attn.softmax(dim=-1)
        feat = (v @ attn.transpose(-2, -1)).view(B, self.d, H, W)
        feats_out.append(feat)
        
    x = self.proj(torch.cat(feats_out, 1))
    return x

def apply_mhsa_patch(model):
    patched_count = 0
    for module in model.modules():
        if isinstance(module, CascadedGroupAttention):
            module.forward = types.MethodType(custom_cga_forward_train, module)
            module.use_cascade = False
            patched_count += 1
    print(f"[*] Patched {patched_count} CGA modules to pure MHSA for training.")

# ==========================================
# 2. MODEL BUILDER
# ==========================================
def build_training_model(variant, device):
    print(f"[*] Building Model for Fine-Tuning: {variant.upper()}")
    
    model_cfg = {
        'img_size': 224, 'patch_size': 16,
        'embed_dim': [128, 256, 384],
        'depth': [1, 2, 3],
        'window_size': [7, 7, 7],
        'kernels': [7, 5, 3, 3]
    }
    
    if variant == "reduced_group":
        model_cfg['num_heads'] = [2, 2, 2]
        weight_path = 'weights/efficientvit_m4_reduced_init.pth'
    elif variant == "mhsa":
        model_cfg['num_heads'] = [4, 4, 4]
        weight_path = 'weights/efficientvit_m4_mhsa_init.pth'
    else:
        raise ValueError("This script is only for fine-tuning mhsa or reduced_group.")

    model = EfficientViT(num_classes=1000, distillation=False, **model_cfg)
    
    print(f"[*] Loading initialized weights from {weight_path}...")
    state_dict = torch.load(weight_path, map_location='cpu')
    if 'model' in state_dict: state_dict = state_dict['model']
    model.load_state_dict(state_dict)

    if variant == "mhsa":
        apply_mhsa_patch(model)
        
    model.to(device)
    return model

# ==========================================
# 3. TRAINING LOOP
# ==========================================
def train_model(model, train_loader, val_loader, device, variant, epochs=5):
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    
    best_acc = 0.0
    save_path = f'weights/efficientvit_m4_{variant}_finetuned.pth'

    for epoch in range(epochs):
        print(f"\n[Epoch {epoch+1}/{epochs}]")
        
        # --- TRAINING ---
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        train_pbar = tqdm(train_loader, desc="Training", leave=False)
        for images, labels in train_pbar:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            train_pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'Acc': f"{(correct/total)*100:.1f}%"})
            
        train_acc = 100. * correct / total
        print(f"Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")
        
        # --- VALIDATION ---
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.inference_mode():
            val_pbar = tqdm(val_loader, desc="Validating", leave=False)
            for images, labels in val_pbar:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
        val_acc = 100. * correct / total
        print(f"Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            print(f"[*] New best validation accuracy! Saving to {save_path}...")
            torch.save({'model': model.state_dict()}, save_path)
            
        # GPU Memory Hygiene
        torch.cuda.empty_cache()

    print(f"\n[+] Fine-tuning complete. Best Clean 1K Val Acc: {best_acc:.2f}%")

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Surgery Recovery Fine-Tuning')
    parser.add_argument('--variant', type=str, required=True, choices=['mhsa', 'reduced_group'])
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device} with Mixed Precision (AMP)")

    path_1k = os.path.join(args.data_dir, 'imagenet-1k')
    if not os.path.exists(path_1k):
        raise FileNotFoundError(f"Cannot find ImageNet-1K at {path_1k}")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_train_dataset = ImageFolder(path_1k, transform=train_transform)
    full_val_dataset = ImageFolder(path_1k, transform=val_transform)

    dataset_size = len(full_train_dataset)
    train_size = int(0.8 * dataset_size)
    val_size = dataset_size - train_size
    
    # --- DEEPSEEK FIX: Extract raw indices from the Subset objects ---
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(range(dataset_size), [train_size, val_size], generator=generator)

    train_dataset = Subset(full_train_dataset, train_subset.indices)
    val_dataset = Subset(full_val_dataset, val_subset.indices)
    # -----------------------------------------------------------------

    print(f"[*] Dataset Split: {len(train_dataset)} Training | {len(val_dataset)} Validation")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = build_training_model(args.variant, device)
    
    train_model(model, train_loader, val_loader, device, args.variant, epochs=args.epochs)