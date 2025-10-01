#!/usr/bin/env python3
"""
Test script for model inference and prediction capabilities.
"""

import torch
import numpy as np
from PIL import Image
from data.dataset import REFLACXWithClinicalDataset
from model.xami import XAMIMultiCocatModal

def test_inference():
    """Test model inference on a sample image."""
    print("🔍 Testing Model Inference")
    print("=" * 40)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load dataset
    print("\n📊 Loading dataset...")
    dataset = REFLACXWithClinicalDataset(image_size=256)
    print(f"Dataset loaded! Size: {len(dataset)} samples")
    
    # Create model
    print("\n🧠 Creating model...")
    model = XAMIMultiCocatModal(
        dataset,
        device,
        use_clinical=True,
        model_dim=32,
        embeding_dim=64,
        dropout=0.2,
        pretrained=True,
        detach_image=True,
        use_image=True,
    )
    model = model.to(device)
    model.eval()  # Set to evaluation mode
    print("Model created and set to evaluation mode!")
    
    # Test inference on a few samples
    print("\n🔬 Testing inference on sample data...")
    
    with torch.no_grad():
        for i in range(min(3, len(dataset))):
            print(f"\n--- Sample {i+1} ---")
            
            # Get sample data
            sample = dataset[i]
            images, (clinical_numerical, clinical_categorical), labels = dataset.collate_fn([sample], mode='test')
            
            # Move to device
            images = images.to(device)
            clinical_numerical = clinical_numerical.to(device)
            for key in clinical_categorical:
                clinical_categorical[key] = clinical_categorical[key].to(device)
            
            # Get prediction
            outputs = model(images, (clinical_numerical, clinical_categorical))
            predictions = torch.sigmoid(outputs)
            
            # Convert to numpy for display
            pred_np = predictions.cpu().numpy()[0]
            labels_np = labels.numpy()[0]
            
            print(f"True labels: {labels_np}")
            print(f"Predictions: {pred_np}")
            print(f"Predicted diseases: {[dataset.labels_cols[j] for j in range(len(pred_np)) if pred_np[j] > 0.5]}")
            
            # Calculate accuracy for this sample
            pred_binary = (pred_np > 0.5).astype(int)
            accuracy = np.mean(pred_binary == labels_np)
            print(f"Sample accuracy: {accuracy:.2%}")
    
    print("\n✅ Inference test completed successfully!")
    print("\n📋 Model Summary:")
    print(f"   - Total parameters: {model.num_all_params():,}")
    print(f"   - Input image size: 256x256")
    print(f"   - Number of disease classes: {len(dataset.labels_cols)}")
    print(f"   - Disease classes: {dataset.labels_cols}")
    print(f"   - Clinical features: {len(dataset.clinical_numerical_cols)} numerical + {len(dataset.clinical_categorical_cols)} categorical")

if __name__ == "__main__":
    test_inference()
