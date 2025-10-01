#!/usr/bin/env python3
"""
Flask Backend API for Multimodal Medical Diagnosis System
Provides REST API endpoints for chest X-ray diagnosis
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import torch
import numpy as np
from PIL import Image
import io
import base64
import os
import json
from datetime import datetime

# Import our model and dataset classes
from data.dataset import REFLACXWithClinicalDataset
from model.xami import XAMIMultiCocatModal

app = Flask(__name__)
CORS(app)

# Global variables for model and dataset
model = None
dataset = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_model():
    """Load the trained model and dataset"""
    global model, dataset
    
    print("🔄 Loading model and dataset...")
    
    # Load dataset
    dataset = REFLACXWithClinicalDataset(image_size=256)
    
    # Create model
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
    model.eval()
    
    print("✅ Model loaded successfully!")

@app.route('/')
def index():
    """Serve the main web interface"""
    return render_template('index.html')

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': device,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/diagnose', methods=['POST'])
def diagnose():
    """Diagnose chest X-ray image with clinical data"""
    try:
        # Get the uploaded image
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        # Get clinical data from form
        clinical_data = {
            'age': float(request.form.get('age', 50)),
            'gender': int(request.form.get('gender', 0)),  # 0: Male, 1: Female
            'temperature': float(request.form.get('temperature', 98.6)),
            'heartrate': float(request.form.get('heartrate', 80)),
            'resprate': float(request.form.get('resprate', 16)),
            'o2sat': float(request.form.get('o2sat', 98)),
            'sbp': float(request.form.get('sbp', 120)),
            'dbp': float(request.form.get('dbp', 80)),
            'pain': float(request.form.get('pain', 0)),
            'acuity': float(request.form.get('acuity', 3))
        }
        
        # Process image
        image = Image.open(image_file).convert('RGB')
        image = image.resize((256, 256))
        
        # Convert to tensor
        transform = dataset.test_transform
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Prepare clinical data
        clinical_numerical = torch.tensor([
            clinical_data['age'], clinical_data['temperature'], 
            clinical_data['heartrate'], clinical_data['resprate'],
            clinical_data['o2sat'], clinical_data['sbp'], 
            clinical_data['dbp'], clinical_data['pain'], clinical_data['acuity']
        ]).float().unsqueeze(0).to(device)
        
        clinical_categorical = {
            'gender': torch.tensor([clinical_data['gender']]).to(device)
        }
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor, (clinical_numerical, clinical_categorical))
            predictions = torch.sigmoid(outputs)
            pred_probs = predictions.cpu().numpy()[0]
        
        # Format results
        diseases = dataset.labels_cols
        results = []
        
        for i, disease in enumerate(diseases):
            results.append({
                'disease': disease,
                'probability': float(pred_probs[i]),
                'predicted': bool(pred_probs[i] > 0.5)
            })
        
        # Sort by probability (highest first)
        results.sort(key=lambda x: x['probability'], reverse=True)
        
        return jsonify({
            'success': True,
            'predictions': results,
            'clinical_data': clinical_data,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Diagnosis failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/sample_data')
def get_sample_data():
    """Get sample clinical data for testing"""
    return jsonify({
        'age': 65,
        'gender': 0,  # Male
        'temperature': 101.2,
        'heartrate': 95,
        'resprate': 22,
        'o2sat': 94,
        'sbp': 140,
        'dbp': 90,
        'pain': 7,
        'acuity': 2
    })

@app.route('/api/diseases')
def get_diseases():
    """Get list of diseases the model can detect"""
    return jsonify({
        'diseases': dataset.labels_cols if dataset else [],
        'description': 'Chest X-ray abnormality detection'
    })

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    # Load model on startup
    load_model()
    
    print("🚀 Starting Multimodal Medical Diagnosis System Web App")
    print(f"📱 Frontend: http://localhost:8080")
    print(f"🔧 Backend API: http://localhost:8080/api/")
    print(f"💻 Device: {device}")
    
    app.run(host='0.0.0.0', port=8080, debug=True)
