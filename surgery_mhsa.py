import os
import torch
import shutil

def perform_mhsa_surgery():
    print("[*] Starting MHSA Weight Surgery...")
    
    base_weight_path = 'weights/efficientvit_m4.pth'
    new_weight_path = 'weights/efficientvit_m4_mhsa_init.pth'
    
    if not os.path.exists(base_weight_path):
        raise FileNotFoundError(f"Cannot find base weights at {base_weight_path}")

    # For MHSA, the matrix dimensions are identical to Standard CGA. 
    # The surgery happens in the forward pass (disabling the cascade).
    # We create a dedicated checkpoint copy to keep your training pipeline clean and isolated.
    shutil.copy2(base_weight_path, new_weight_path)
    
    print(f"[+] MHSA Surgery Complete!")
    print(f"    -> Saved ready-to-train weights to: {new_weight_path}")
    print(f"    -> Note: Ensure 'use_cascade=False' is set in your MHSA training script's forward pass.")

if __name__ == '__main__':
    perform_mhsa_surgery()  