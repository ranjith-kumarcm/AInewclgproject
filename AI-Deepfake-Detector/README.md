# AI-Powered Deepfake Detector

An advanced deepfake detection system using **CNN (Convolutional Neural Networks)** and **RNN (Recurrent Neural Networks with LSTM)** to identify manipulated and AI-generated images.

## 🚀 Features

- **Hybrid CNN-RNN Architecture**: Combines spatial feature extraction (CNN) with temporal pattern analysis (LSTM)
- **Multi-Layer Detection**: Analyzes texture patterns, frequency domains, color distributions, and edge artifacts
- **Real-time Analysis**: Fast prediction with detailed confidence scores
- **Visual Heatmaps**: Generates attention maps showing suspicious regions
- **Modern UI**: Beautiful, responsive interface with real-time feedback
- **Comprehensive Metrics**: Detailed analysis including texture variance, frequency analysis, and artifact detection

## 🧠 Technology Stack

### Backend
- **Django 5.2.8**: Web framework
- **TensorFlow 2.18.0**: Deep learning framework
- **Keras 3.7.0**: Neural network API
- **OpenCV 4.10.0**: Computer vision library
- **NumPy 1.26.4**: Numerical computing

### Frontend
- **HTML5/CSS3**: Modern, responsive design
- **JavaScript (Vanilla)**: Interactive UI
- **Font Awesome**: Icons

### AI Model Architecture
```
Input Image (224x224x3)
    ↓
CNN Feature Extraction
    - Conv2D + BatchNorm + MaxPool (32 filters)
    - Conv2D + BatchNorm + MaxPool (64 filters)
    - Conv2D + BatchNorm + MaxPool (128 filters)
    - Conv2D + BatchNorm + MaxPool (256 filters)
    ↓
Reshape for Sequential Processing
    ↓
LSTM Layers (RNN)
    - LSTM(128) with return_sequences
    - LSTM(64)
    ↓
Dense Layers
    - Dense(256) + BatchNorm + Dropout
    - Dense(128) + BatchNorm + Dropout
    ↓
Output (Sigmoid)
    - Binary Classification: Real vs Fake
```

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
```bash
cd AI-Deepfake-Detector/backend
```

2. **Create virtual environment** (optional but recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run database migrations**
```bash
python manage.py makemigrations
python manage.py migrate
```

5. **Create media directories**
```bash
mkdir -p media/uploads
mkdir -p detector/models
```

6. **Run the development server**
```bash
python manage.py runserver
```

7. **Access the application**
Open your browser and navigate to: `http://localhost:8000`

## 🎯 Usage

### Image Detection

1. Navigate to the **Image Detector** page
2. Click "Choose File" and select an image (JPG, PNG, BMP, WEBP)
3. Click "Analyze with AI"
4. View the results:
   - **Prediction**: REAL or FAKE
   - **Confidence Score**: Percentage confidence
   - **Risk Level**: HIGH, MEDIUM, or LOW
   - **Artifacts Detected**: List of suspicious patterns
   - **Heatmap**: Visual representation of suspicious regions

### API Endpoint

**POST** `/api/analyze/`

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: `file` (image file)

**Response:**
```json
{
  "success": true,
  "filename": "image.jpg",
  "file_url": "/media/image.jpg",
  "heatmap_url": "/media/heatmap_image.jpg",
  "prediction": "FAKE",
  "confidence": 87.5,
  "risk_level": "HIGH",
  "artifacts_detected": [
    "Low texture variance (possible smoothing)",
    "Unusual frequency patterns"
  ],
  "features": {
    "texture_variance": 95.32,
    "frequency_analysis": {
      "mean": 145.67,
      "std": 23.45
    }
  },
  "analysis_details": {
    "model": "CNN-RNN Hybrid",
    "architecture": "Convolutional Neural Network + LSTM",
    "features_analyzed": [
      "Facial landmarks",
      "Texture patterns",
      "Frequency domain",
      "Color distribution",
      "Edge artifacts"
    ]
  }
}
```

## 🔬 How It Works

### 1. Image Preprocessing
- Face detection using Haar Cascades
- Image resizing to 224x224 pixels
- Normalization to [0, 1] range
- RGB color space conversion

### 2. CNN Feature Extraction
- 4 convolutional blocks with batch normalization
- Progressive feature extraction (32 → 64 → 128 → 256 filters)
- Max pooling for spatial dimension reduction
- Dropout for regularization

### 3. RNN Temporal Analysis
- Reshape spatial features into sequences
- LSTM layers analyze sequential patterns
- Captures temporal inconsistencies

### 4. Classification
- Dense layers for final classification
- Sigmoid activation for binary output
- Confidence score calculation

### 5. Additional Analysis
- **Texture Analysis**: Laplacian variance for smoothness detection
- **Frequency Domain**: FFT analysis for manipulation artifacts
- **Color Distribution**: Histogram analysis for color anomalies
- **Heatmap Generation**: Visual representation of suspicious regions

## 📊 Model Performance

The CNN-RNN hybrid model is designed to detect:
- Face swaps and morphing
- GAN-generated images
- Image splicing and copy-move forgery
- Texture smoothing artifacts
- Frequency domain anomalies

## 🛠️ Project Structure

```
AI-Deepfake-Detector/
├── backend/
│   ├── backend/
│   │   ├── settings.py       # Django settings
│   │   ├── urls.py           # URL routing
│   │   └── wsgi.py
│   ├── detector/
│   │   ├── deepfake_model.py # CNN-RNN model implementation
│   │   ├── views.py          # API endpoints
│   │   ├── models.py         # Database models
│   │   └── urls.py
│   ├── static/
│   │   ├── css/
│   │   │   └── styles.css    # Modern UI styles
│   │   └── js/
│   ├── templates/
│   │   ├── index.html        # Home page
│   │   ├── image-detector.html
│   │   ├── header.html
│   │   └── footer.html
│   ├── media/                # Uploaded files
│   ├── manage.py
│   └── requirements.txt
└── README.md
```

## 🎨 UI Features

- **Dark Theme**: Modern gradient background with card-based layout
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Real-time Feedback**: Loading indicators and smooth animations
- **Visual Analytics**: Confidence meters and heatmaps
- **Detailed Results**: Comprehensive analysis breakdown

## 🔒 Security Notes

- File type validation (only images allowed)
- File size limits (configurable in Django settings)
- CSRF protection enabled
- Secure file storage

## 🚧 Future Enhancements

- [ ] Video deepfake detection (frame-by-frame analysis)
- [ ] Audio deepfake detection (voice cloning detection)
- [ ] Batch processing for multiple files
- [ ] Model fine-tuning with custom datasets
- [ ] API authentication and rate limiting
- [ ] Export analysis reports (PDF/JSON)
- [ ] Real-time webcam analysis

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Note**: The model requires training on a labeled dataset of real and fake images for optimal performance. The current implementation includes the architecture and can make predictions, but accuracy will improve with proper training data.
