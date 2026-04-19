import os
import cv2
import torch
import types
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import argparse

# The official Grad-CAM library
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from Cream.EfficientViT.classification.model.efficientvit import EfficientViT, CascadedGroupAttention

# ==========================================
# 1. ARCHITECTURE PATCH (For MHSA Variant)
# ==========================================
def custom_cga_forward_train(self, x):
    """ Simplified forward pass specifically for MHSA training/eval. """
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
    for module in model.modules():
        if isinstance(module, CascadedGroupAttention):
            module.forward = types.MethodType(custom_cga_forward_train, module)
            module.use_cascade = False

# ==========================================
# 2. MODEL BUILDER
# ==========================================
def build_eval_model(variant, weight_path, device):
    model_cfg = {
        'img_size': 224, 'patch_size': 16,
        'embed_dim': [128, 256, 384],
        'depth': [1, 2, 3],
        'window_size': [7, 7, 7],
        'kernels': [7, 5, 3, 3]
    }
    
    if variant == "reduced_group":
        model_cfg['num_heads'] = [2, 2, 2]
    else:
        model_cfg['num_heads'] = [4, 4, 4]

    model = EfficientViT(num_classes=1000, distillation=False, **model_cfg)
    
    state_dict = torch.load(weight_path, map_location='cpu')
    if 'model' in state_dict: state_dict = state_dict['model']
    elif 'state_dict' in state_dict: state_dict = state_dict['state_dict']
    
    model.load_state_dict(state_dict, strict=False)

    if variant == "mhsa":
        apply_mhsa_patch(model)
        
    model.to(device)
    model.eval()
    return model

# ==========================================
# 3. TARGET LAYER FINDER
# ==========================================
def get_target_layer(model):
    """ Finds the final projection layer in the last CGA block. """
    target = None
    for m in model.modules():
        if isinstance(m, CascadedGroupAttention):
            target = m.proj # This is a Conv2d layer perfectly suited for Grad-CAM
    if target is None:
        raise ValueError("Could not find a CascadedGroupAttention layer in the model.")
    return [target]

# ==========================================
# 4. MAIN VISUALIZATION
# ==========================================
def visualize(image_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")

    # Load and prep image
    raw_img = Image.open(image_path).convert('RGB')
    raw_img_resized = raw_img.resize((224, 224))
    rgb_img = np.float32(raw_img_resized) / 255
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(raw_img_resized).unsqueeze(0).to(device)

    variants = {
        'Standard (CGA)': ('standard', 'weights/efficientvit_m4.pth'),
        'MHSA (Finetuned)': ('mhsa', 'weights/efficientvit_m4_mhsa_finetuned.pth'),
        'Reduced (Finetuned)': ('reduced_group', 'weights/efficientvit_m4_reduced_group_finetuned.pth')
    }
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(raw_img_resized)
    axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0].axis('off')

    for i, (name, (var, weight_path)) in enumerate(variants.items()):
        print(f"[*] Processing {name}...")
        
        # Build model and setup Grad-CAM
        model = build_eval_model(var, weight_path, device)
        target_layers = get_target_layer(model)
        
        # Determine the top predicted class for this specific model to use as the CAM target
        with torch.no_grad():
            preds = model(input_tensor)
            pred_class = preds.argmax(dim=1).item()
            
        print(f"    -> Predicted Class ID: {pred_class}")

        cam = GradCAM(model=model, target_layers=target_layers)
        targets = [ClassifierOutputTarget(pred_class)]
        
        # Generate the heatmap
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]
        
        # Overlay heatmap on image
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        
        axes[i+1].imshow(visualization)
        axes[i+1].set_title(f"{name}\nPred: {pred_class}", fontsize=14, fontweight='bold')
        axes[i+1].axis('off')

    plt.tight_layout()
    save_path = 'attention_gradcam_comparison.png'
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"\n[+] Visualization complete! Saved to: {save_path}")
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Grad-CAM Visualization')
    # Default to a random validation image if none provided
    parser.add_argument('--image', type=str, default='data/imagenet-1k/n01440764/ILSVRC2012_val_00000293.JPEG', 
                        help='Path to the image to visualize')
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"[!] Warning: Default image not found at {args.image}. Please provide a valid path using --image.")
    else:
        visualize(args.image)