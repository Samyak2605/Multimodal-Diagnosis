# 🏥 Multimodal Medical Diagnosis System - Complete Web Application

A complete web application for AI-powered chest X-ray analysis with clinical data integration, featuring both a modern web interface and REST API.

## 🚀 **LIVE DEMO - NOW RUNNING!**

### **🌐 Web Interface**
- **Frontend**: http://localhost:8080
- **Backend API**: http://localhost:8080/api/
- **Status**: ✅ **RUNNING NOW**

### **📱 Features**
- **Upload chest X-ray images** (JPG, PNG, etc.)
- **Enter clinical data** (age, vitals, symptoms)
- **Real-time AI diagnosis** with probability scores
- **Beautiful responsive interface**
- **REST API** for integration
- **Sample data loading** for testing

## 🏗️ **System Architecture**

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Frontend  │    │  Flask Backend  │    │   AI Model      │
│   (HTML/CSS/JS) │◄──►│   (REST API)    │◄──►│  (DenseNet-121) │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
    ┌─────────┐            ┌─────────────┐        ┌─────────────┐
    │ Browser │            │ Clinical    │        │ Chest X-Ray │
    │ Upload  │            │ Data        │        │ Processing  │
    └─────────┘            └─────────────┘        └─────────────┘
```

## 🛠️ **Quick Start**

### **1. Start the Web Application**
```bash
cd /Users/macbook/Desktop/Health-Chatbot/Multimodal-Medical-Diagnosis-System
source venv/bin/activate
python3 app.py
```

### **2. Open in Browser**
- Go to: **http://localhost:8080**
- Upload a chest X-ray image
- Enter clinical data
- Click "Analyze Chest X-Ray"

### **3. Test the API**
```bash
python3 demo_api.py
```

## 📊 **What You'll See**

### **Web Interface Features:**
1. **Image Upload Area** - Drag & drop or click to upload
2. **Clinical Data Form** - Age, gender, vitals, symptoms
3. **Sample Data Button** - Load realistic test data
4. **Analysis Button** - Start AI diagnosis
5. **Results Display** - Disease probabilities with visual bars
6. **Medical Disclaimer** - Important safety notice

### **API Endpoints:**
- `GET /api/health` - System status
- `GET /api/diseases` - List of detectable diseases
- `GET /api/sample_data` - Sample clinical data
- `POST /api/diagnose` - Upload image + clinical data for diagnosis

## 🧠 **AI Model Details**

### **Architecture:**
- **Image Processing**: DenseNet-121 (pre-trained on ImageNet)
- **Clinical Data**: 9 numerical features + 1 categorical (gender)
- **Fusion Strategy**: Concatenation (better than element-wise sum)
- **Loss Function**: DeepAUC (optimized for medical diagnosis)
- **Output**: 5 disease classifications with probabilities

### **Detectable Diseases:**
1. **Enlarged cardiac silhouette** - Heart enlargement
2. **Atelectasis** - Lung collapse
3. **Pleural abnormality** - Lung lining issues
4. **Consolidation** - Lung tissue density
5. **Pulmonary edema** - Fluid in lungs

## 📁 **Project Structure**

```
Multimodal-Medical-Diagnosis-System/
├── app.py                          # Flask web application
├── templates/
│   └── index.html                  # Web interface
├── static/                         # CSS/JS assets
├── data/
│   ├── dataset.py                  # Dataset classes
│   └── reflacx_with_clinical_mock.csv
├── model/
│   └── xami.py                     # Multimodal model
├── utils/
│   └── train.py                    # Training utilities
├── mock_images/                    # 674 synthetic chest X-rays
├── saved_models/                   # Trained model checkpoints
├── demo_api.py                     # API testing script
├── test_training.py                # Training test script
├── test_inference.py               # Inference test script
└── requirements.txt                # Dependencies
```

## 🔧 **Technical Details**

### **Backend (Flask)**
- **Framework**: Flask + Flask-CORS
- **Image Processing**: PIL/Pillow
- **AI Framework**: PyTorch
- **Data Processing**: Pandas, NumPy
- **Medical AI**: libauc (DeepAUC loss)

### **Frontend (HTML/CSS/JS)**
- **Responsive Design**: Mobile-friendly
- **Modern UI**: Gradient backgrounds, smooth animations
- **File Upload**: Drag & drop support
- **Real-time Updates**: AJAX API calls
- **Visual Results**: Probability bars, color coding

### **API Response Format**
```json
{
  "success": true,
  "predictions": [
    {
      "disease": "Enlarged cardiac silhouette",
      "probability": 0.67,
      "predicted": true
    }
  ],
  "clinical_data": {...},
  "timestamp": "2025-10-01T12:19:27.041697"
}
```

## 🎯 **Usage Examples**

### **1. Web Interface**
1. Open http://localhost:8080
2. Click "Load Sample Data" for realistic test data
3. Upload any chest X-ray image (or use the mock images)
4. Click "Analyze Chest X-Ray"
5. View results with probability bars

### **2. API Integration**
```python
import requests

# Upload image and get diagnosis
files = {'image': open('chest_xray.jpg', 'rb')}
data = {'age': 65, 'gender': 0, 'temperature': 101.2, ...}
response = requests.post('http://localhost:8080/api/diagnose', 
                        files=files, data=data)
result = response.json()
```

### **3. Command Line Testing**
```bash
# Test all API endpoints
python3 demo_api.py

# Test model training
python3 test_training.py

# Test model inference
python3 test_inference.py
```

## ⚠️ **Important Notes**

### **Medical Disclaimer**
- **FOR RESEARCH/EDUCATION ONLY**
- **NOT FOR CLINICAL USE**
- **Always consult healthcare professionals**
- **AI predictions are not medical advice**

### **Data Privacy**
- Images are processed locally
- No data is stored permanently
- Clinical data is not logged
- All processing happens on your machine

## 🚀 **Next Steps**

1. **Open the web app**: http://localhost:8080
2. **Try the sample data** button
3. **Upload a chest X-ray image**
4. **See the AI diagnosis results**
5. **Explore the API** with the demo script

## 🎉 **Success!**

Your Multimodal Medical Diagnosis System is now running with:
- ✅ **Complete web interface**
- ✅ **REST API backend**
- ✅ **AI model integration**
- ✅ **Real-time diagnosis**
- ✅ **Professional UI/UX**

**The system is live and ready to use!** 🏥✨
