#!/usr/bin/env python3
"""
Comprehensive API Testing for Multimodal Medical Diagnosis System
Tests all endpoints with different scenarios and edge cases
"""

import requests
import json
from PIL import Image, ImageDraw
import io
import time

def create_test_image(scenario="normal"):
    """Create different test images for different scenarios"""
    img = Image.new('RGB', (256, 256), color='white')
    draw = ImageDraw.Draw(img)
    
    if scenario == "normal":
        # Normal chest X-ray simulation
        draw.rectangle([50, 50, 200, 200], outline='black', width=2)
        draw.ellipse([100, 100, 150, 150], outline='black', width=2)
    elif scenario == "abnormal":
        # Abnormal chest X-ray with white patches (consolidation)
        draw.rectangle([50, 50, 200, 200], outline='black', width=2)
        draw.ellipse([100, 100, 150, 150], outline='black', width=2)
        draw.rectangle([120, 120, 140, 140], fill='white')  # Consolidation
        draw.rectangle([80, 80, 100, 100], fill='white')    # Another abnormality
    elif scenario == "severe":
        # Severe abnormalities
        draw.rectangle([50, 50, 200, 200], outline='black', width=2)
        draw.ellipse([100, 100, 150, 150], outline='black', width=2)
        draw.rectangle([110, 110, 160, 160], fill='white')  # Large consolidation
        draw.rectangle([60, 60, 90, 90], fill='white')      # Multiple abnormalities
        draw.rectangle([170, 170, 190, 190], fill='white')
    
    return img

def test_health_endpoint():
    """Test the health check endpoint"""
    print("🔍 Testing Health Check Endpoint")
    print("-" * 40)
    
    try:
        response = requests.get("http://localhost:8080/api/health")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Health Check PASSED")
            print(f"   - Status: {data['status']}")
            print(f"   - Model Loaded: {data['model_loaded']}")
            print(f"   - Device: {data['device']}")
            print(f"   - Timestamp: {data['timestamp']}")
            return True
        else:
            print(f"❌ Health Check FAILED: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health Check ERROR: {e}")
        return False

def test_diseases_endpoint():
    """Test the diseases list endpoint"""
    print("\n🔍 Testing Diseases Endpoint")
    print("-" * 40)
    
    try:
        response = requests.get("http://localhost:8080/api/diseases")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Diseases Endpoint PASSED")
            print(f"   - Description: {data['description']}")
            print(f"   - Number of Diseases: {len(data['diseases'])}")
            print("   - Diseases List:")
            for i, disease in enumerate(data['diseases'], 1):
                print(f"     {i}. {disease}")
            return True
        else:
            print(f"❌ Diseases Endpoint FAILED: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Diseases Endpoint ERROR: {e}")
        return False

def test_sample_data_endpoint():
    """Test the sample data endpoint"""
    print("\n🔍 Testing Sample Data Endpoint")
    print("-" * 40)
    
    try:
        response = requests.get("http://localhost:8080/api/sample_data")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Sample Data Endpoint PASSED")
            print("   - Sample Clinical Data:")
            for key, value in data.items():
                print(f"     - {key}: {value}")
            return True
        else:
            print(f"❌ Sample Data Endpoint FAILED: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Sample Data Endpoint ERROR: {e}")
        return False

def test_diagnosis_endpoint(scenario="normal", clinical_data=None):
    """Test the diagnosis endpoint with different scenarios"""
    print(f"\n🔍 Testing Diagnosis Endpoint - {scenario.upper()} Scenario")
    print("-" * 50)
    
    try:
        # Create test image
        test_image = create_test_image(scenario)
        
        # Save to bytes
        img_byte_arr = io.BytesIO()
        test_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        # Default clinical data if not provided
        if clinical_data is None:
            clinical_data = {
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
        
        # Prepare request
        files = {'image': (f'{scenario}_test.jpg', img_byte_arr, 'image/jpeg')}
        
        print(f"   - Image: {scenario} chest X-ray simulation")
        print(f"   - Clinical Data: {clinical_data}")
        
        # Send request
        start_time = time.time()
        response = requests.post("http://localhost:8080/api/diagnose", 
                               files=files, data=clinical_data)
        end_time = time.time()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response Time: {end_time - start_time:.2f} seconds")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Diagnosis Endpoint PASSED")
            print(f"   - Success: {data['success']}")
            print(f"   - Timestamp: {data['timestamp']}")
            print("   - Disease Predictions:")
            
            for i, pred in enumerate(data['predictions'], 1):
                status = "⚠️ DETECTED" if pred['predicted'] else "✅ Normal"
                print(f"     {i}. {pred['disease']}: {pred['probability']:.1%} {status}")
            
            return True
        else:
            print(f"❌ Diagnosis Endpoint FAILED: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f"❌ Diagnosis Endpoint ERROR: {e}")
        return False

def test_edge_cases():
    """Test edge cases and error handling"""
    print("\n🔍 Testing Edge Cases and Error Handling")
    print("-" * 50)
    
    # Test 1: Missing image
    print("\n1. Testing Missing Image...")
    try:
        response = requests.post("http://localhost:8080/api/diagnose", 
                               data={'age': 50, 'gender': 0})
        print(f"   Status Code: {response.status_code}")
        if response.status_code == 400:
            print("   ✅ Correctly handled missing image")
        else:
            print("   ❌ Should return 400 for missing image")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 2: Invalid clinical data
    print("\n2. Testing Invalid Clinical Data...")
    try:
        test_image = create_test_image("normal")
        img_byte_arr = io.BytesIO()
        test_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        files = {'image': ('test.jpg', img_byte_arr, 'image/jpeg')}
        data = {'age': 'invalid', 'gender': 'invalid'}  # Invalid data types
        
        response = requests.post("http://localhost:8080/api/diagnose", 
                               files=files, data=data)
        print(f"   Status Code: {response.status_code}")
        if response.status_code == 200:
            print("   ✅ Server handled invalid data gracefully")
        else:
            print("   ❌ Server should handle invalid data")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Test 3: Large image
    print("\n3. Testing Large Image...")
    try:
        large_image = Image.new('RGB', (1024, 1024), color='white')
        img_byte_arr = io.BytesIO()
        large_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        files = {'image': ('large_test.jpg', img_byte_arr, 'image/jpeg')}
        data = {'age': 50, 'gender': 0, 'temperature': 98.6}
        
        response = requests.post("http://localhost:8080/api/diagnose", 
                               files=files, data=data)
        print(f"   Status Code: {response.status_code}")
        if response.status_code == 200:
            print("   ✅ Successfully processed large image")
        else:
            print("   ❌ Failed to process large image")
    except Exception as e:
        print(f"   ❌ Error: {e}")

def test_performance():
    """Test API performance with multiple requests"""
    print("\n🔍 Testing API Performance")
    print("-" * 40)
    
    try:
        # Create test image
        test_image = create_test_image("normal")
        img_byte_arr = io.BytesIO()
        test_image.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        
        files = {'image': ('perf_test.jpg', img_byte_arr, 'image/jpeg')}
        data = {'age': 50, 'gender': 0, 'temperature': 98.6}
        
        # Test multiple requests
        num_requests = 5
        total_time = 0
        successful_requests = 0
        
        print(f"   - Running {num_requests} consecutive requests...")
        
        for i in range(num_requests):
            start_time = time.time()
            response = requests.post("http://localhost:8080/api/diagnose", 
                                   files=files, data=data)
            end_time = time.time()
            
            request_time = end_time - start_time
            total_time += request_time
            
            if response.status_code == 200:
                successful_requests += 1
                print(f"     Request {i+1}: {request_time:.2f}s ✅")
            else:
                print(f"     Request {i+1}: {request_time:.2f}s ❌")
        
        avg_time = total_time / num_requests
        success_rate = (successful_requests / num_requests) * 100
        
        print(f"\n   📊 Performance Summary:")
        print(f"     - Total Time: {total_time:.2f}s")
        print(f"     - Average Time: {avg_time:.2f}s")
        print(f"     - Success Rate: {success_rate:.1f}%")
        print(f"     - Requests/sec: {1/avg_time:.2f}")
        
        return success_rate == 100.0
        
    except Exception as e:
        print(f"   ❌ Performance Test ERROR: {e}")
        return False

def main():
    """Run comprehensive API tests"""
    print("🚀 COMPREHENSIVE API TESTING")
    print("=" * 60)
    print("Testing Multimodal Medical Diagnosis System API")
    print("=" * 60)
    
    # Test results
    results = []
    
    # Test all endpoints
    results.append(("Health Check", test_health_endpoint()))
    results.append(("Diseases List", test_diseases_endpoint()))
    results.append(("Sample Data", test_sample_data_endpoint()))
    
    # Test diagnosis with different scenarios
    results.append(("Diagnosis - Normal", test_diagnosis_endpoint("normal")))
    results.append(("Diagnosis - Abnormal", test_diagnosis_endpoint("abnormal")))
    results.append(("Diagnosis - Severe", test_diagnosis_endpoint("severe")))
    
    # Test with different clinical data
    young_patient = {'age': 25, 'gender': 1, 'temperature': 98.6, 'heartrate': 70, 
                    'resprate': 16, 'o2sat': 99, 'sbp': 110, 'dbp': 70, 'pain': 2, 'acuity': 4}
    results.append(("Diagnosis - Young Patient", test_diagnosis_endpoint("normal", young_patient)))
    
    elderly_patient = {'age': 85, 'gender': 0, 'temperature': 102.5, 'heartrate': 110, 
                      'resprate': 28, 'o2sat': 88, 'sbp': 160, 'dbp': 95, 'pain': 9, 'acuity': 1}
    results.append(("Diagnosis - Elderly Patient", test_diagnosis_endpoint("abnormal", elderly_patient)))
    
    # Test edge cases
    test_edge_cases()
    
    # Test performance
    results.append(("Performance Test", test_performance()))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:<30} {status}")
        if result:
            passed += 1
    
    print("-" * 60)
    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success Rate: {(passed/total)*100:.1f}%")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! API is working perfectly!")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Check the output above for details.")
    
    print("\n🌐 Web Interface: http://localhost:8080")
    print("📚 API Documentation: http://localhost:8080/api/")

if __name__ == "__main__":
    main()
