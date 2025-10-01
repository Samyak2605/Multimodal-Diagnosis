#!/usr/bin/env python3
"""
Script to create mock chest X-ray images for testing the Multimodal Medical Diagnosis System.
This creates synthetic chest X-ray images to replace the missing MIMIC-CXR dataset.
"""

import os
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import seaborn as sns

def create_mock_chest_xray(width=512, height=512, noise_level=0.1, add_abnormalities=False):
    """
    Create a mock chest X-ray image with realistic features.
    
    Args:
        width: Image width
        height: Image height
        noise_level: Amount of noise to add (0-1)
        add_abnormalities: Whether to add simulated abnormalities
    
    Returns:
        PIL Image object
    """
    # Create base image with chest X-ray like appearance
    img = np.zeros((height, width), dtype=np.uint8)
    
    # Add background gradient (darker at edges, lighter in center)
    y, x = np.ogrid[:height, :width]
    center_x, center_y = width // 2, height // 2
    distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    max_distance = np.sqrt(center_x**2 + center_y**2)
    gradient = 1 - (distance / max_distance) * 0.3
    img = (gradient * 255).astype(np.uint8)
    
    # Add rib cage structure
    for i in range(8):  # 8 ribs on each side
        # Left ribs
        start_x = width // 4
        end_x = width // 2 - 20
        start_y = height // 4 + i * 25
        end_y = start_y + 10
        
        # Create rib-like structure
        for j in range(5):
            y_pos = start_y + j * 2
            if y_pos < height:
                img[y_pos, start_x:end_x] = np.maximum(img[y_pos, start_x:end_x], 
                                                      np.uint8(255 - i * 15 - j * 5))
        
        # Right ribs
        start_x = width // 2 + 20
        end_x = 3 * width // 4
        for j in range(5):
            y_pos = start_y + j * 2
            if y_pos < height:
                img[y_pos, start_x:end_x] = np.maximum(img[y_pos, start_x:end_x], 
                                                      np.uint8(255 - i * 15 - j * 5))
    
    # Add spine
    spine_x = width // 2
    spine_width = 15
    img[:, spine_x-spine_width//2:spine_x+spine_width//2] = 200
    
    # Add heart shadow
    heart_center_x = width // 2 + 30
    heart_center_y = height // 2 - 20
    heart_width = 80
    heart_height = 100
    
    # Create heart shape
    for y in range(max(0, heart_center_y - heart_height//2), 
                   min(height, heart_center_y + heart_height//2)):
        for x in range(max(0, heart_center_x - heart_width//2), 
                       min(width, heart_center_x + heart_width//2)):
            # Simple heart shape approximation
            if ((x - heart_center_x) / (heart_width/2))**2 + ((y - heart_center_y) / (heart_height/2))**2 <= 1:
                img[y, x] = min(255, img[y, x] + 30)
    
    # Add lung fields
    # Left lung
    left_lung_center_x = width // 4
    left_lung_center_y = height // 2
    left_lung_width = 120
    left_lung_height = 200
    
    for y in range(max(0, left_lung_center_y - left_lung_height//2), 
                   min(height, left_lung_center_y + left_lung_height//2)):
        for x in range(max(0, left_lung_center_x - left_lung_width//2), 
                       min(width, left_lung_center_x + left_lung_width//2)):
            if ((x - left_lung_center_x) / (left_lung_width/2))**2 + ((y - left_lung_center_y) / (left_lung_height/2))**2 <= 1:
                img[y, x] = max(0, img[y, x] - 20)
    
    # Right lung
    right_lung_center_x = 3 * width // 4
    right_lung_center_y = height // 2
    right_lung_width = 120
    right_lung_height = 200
    
    for y in range(max(0, right_lung_center_y - right_lung_height//2), 
                   min(height, right_lung_center_y + right_lung_height//2)):
        for x in range(max(0, right_lung_center_y - right_lung_width//2), 
                       min(width, right_lung_center_x + right_lung_width//2)):
            if ((x - right_lung_center_x) / (right_lung_width/2))**2 + ((y - right_lung_center_y) / (right_lung_height/2))**2 <= 1:
                img[y, x] = max(0, img[y, x] - 20)
    
    # Add abnormalities if requested
    if add_abnormalities:
        # Add some random abnormalities
        if np.random.random() > 0.5:
            # Add consolidation (white patches)
            patch_x = np.random.randint(50, width - 50)
            patch_y = np.random.randint(50, height - 50)
            patch_size = np.random.randint(20, 40)
            img[patch_y:patch_y+patch_size, patch_x:patch_x+patch_size] = 255
        
        if np.random.random() > 0.7:
            # Add pleural effusion (white line at bottom)
            effusion_y = height - 30
            img[effusion_y:effusion_y+10, 50:width-50] = 255
    
    # Add noise
    noise = np.random.normal(0, noise_level * 255, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Convert to PIL Image
    pil_img = Image.fromarray(img, mode='L')
    
    # Convert to RGB
    pil_img = pil_img.convert('RGB')
    
    return pil_img

def create_mock_dataset():
    """Create mock dataset with images and updated CSV file."""
    
    # Read the original CSV
    df = pd.read_csv('reflacx_with_clinical.csv', index_col=0)
    
    # Create images directory
    os.makedirs('mock_images', exist_ok=True)
    
    # Update image paths and create mock images
    new_image_paths = []
    
    print(f"Creating {len(df)} mock chest X-ray images...")
    
    for idx, row in df.iterrows():
        # Create new image path
        image_filename = f"mock_cxr_{idx:04d}.jpg"
        image_path = os.path.join('mock_images', image_filename)
        new_image_paths.append(image_path)
        
        # Determine if this case has abnormalities (based on labels)
        has_abnormalities = any(row[col] > 0 for col in [
            'Atelectasis', 'Consolidation', 'Enlarged cardiac silhouette', 
            'Pleural abnormality', 'Pulmonary edema'
        ])
        
        # Create mock image
        mock_img = create_mock_chest_xray(
            width=512, 
            height=512, 
            noise_level=0.1,
            add_abnormalities=has_abnormalities
        )
        
        # Save image
        mock_img.save(image_path, 'JPEG', quality=95)
        
        if (idx + 1) % 50 == 0:
            print(f"Created {idx + 1}/{len(df)} images...")
    
    # Update the dataframe with new image paths
    df['image_path'] = new_image_paths
    
    # Save updated CSV
    df.to_csv('reflacx_with_clinical_mock.csv')
    
    print(f"Created mock dataset with {len(df)} images")
    print(f"Images saved in: mock_images/")
    print(f"Updated CSV saved as: reflacx_with_clinical_mock.csv")
    
    return df

if __name__ == "__main__":
    create_mock_dataset()
