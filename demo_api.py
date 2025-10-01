#!/usr/bin/env python3
"""
Demo script to test the Multimodal Medical Diagnosis System API
"""

import requests
import json
from PIL import Image
import io

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:8080"
    
    print("🔍 Testing Multimodal Medical Diagnosis System API")
    print("=" * 60)
    
    # Test health endpoint
    print("\n1. Testing Health Check...")
    try:
        response = requests.get(f"{base_url}/api/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ API is healthy!")
            print(f"   - Status: {data['status']}")
            print(f"   - Model loaded: {data['model_loaded']}")
            print(f"   - Device: {data['device']}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        return
    
    # Test diseases endpoint
    print("\n2. Testing Diseases List...")
    try:
        response = requests.get(f"{base_url}/api/diseases")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Diseases loaded: {len(data['diseases'])} diseases")
            for disease in data['diseases']:
                print(f"   - {disease}")
        else:
            print(f"❌ Diseases endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Error getting diseases: {e}")
    
    # Test sample data endpoint
    print("\n3. Testing Sample Data...")
    try:
        response = requests.get(f"{base_url}/api/sample_data")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Sample data loaded:")
            for key, value in data.items():
                print(f"   - {key}: {value}")
        else:
            print(f"❌ Sample data endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Error getting sample data: {e}")
    
    # Test diagnosis with a sample image
    print("\n4. Testing Diagnosis with Sample Image...")
    try:
        # Create a simple test image (you can replace this with a real chest X-ray)
        test_image = Image.new('RGB', (256, 256), color='white')
        
        # Save to bytes
        img_byte_arr = io.BytesIO()
        test_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        # Prepare form data
        files = {'image': ('test_image.jpg', img_byte_arr, 'image/jpeg')}
        data = {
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
        }
        
        response = requests.post(f"{base_url}/api/diagnose", files=files, data=data)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Diagnosis completed successfully!")
            print(f"   - Clinical data: {result['clinical_data']}")
            print(f"   - Predictions:")
            for pred in result['predictions']:
                status = "⚠️ DETECTED" if pred['predicted'] else "✅ Normal"
                print(f"     - {pred['disease']}: {pred['probability']:.1%} {status}")
        else:
            print(f"❌ Diagnosis failed: {response.status_code}")
            print(f"   Response: {response.text}")
    except Exception as e:
        print(f"❌ Error during diagnosis: {e}")
    
    print("\n🎉 API Testing Complete!")
    print(f"\n🌐 Web Interface: {base_url}")
    print(f"📚 API Documentation:")
    print(f"   - Health: GET {base_url}/api/health")
    print(f"   - Diseases: GET {base_url}/api/diseases")
    print(f"   - Sample Data: GET {base_url}/api/sample_data")
    print(f"   - Diagnose: POST {base_url}/api/diagnose")

if __name__ == "__main__":
    test_api()
