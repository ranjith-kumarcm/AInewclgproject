"""
AI-Powered Deepfake Detection Model
Combines CNN for spatial feature extraction and LSTM (RNN) for temporal analysis
"""

import numpy as np
import cv2
from tensorflow import keras
from keras import layers, models
import os
from pathlib import Path


class DeepfakeDetector:
    """
    Hybrid CNN-RNN model for deepfake detection
    - CNN: Extracts spatial features from images
    - LSTM: Analyzes sequential patterns and temporal inconsistencies
    """
    
    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size
        self.model = None
        self.model_path = Path(__file__).parent / 'models' / 'deepfake_detector.h5'
        
    def build_model(self):
        """
        Build CNN-RNN hybrid architecture for deepfake detection
        """
        # Input layer
        input_layer = layers.Input(shape=(*self.img_size, 3))
        
        # CNN Feature Extraction Layers
        # Block 1
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 2
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 3
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Block 4
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Reshape for LSTM (RNN) layer
        # Convert spatial features to sequence
        shape = x.shape
        x = layers.Reshape((shape[1] * shape[2], shape[3]))(x)
        
        # LSTM layers for temporal pattern analysis
        x = layers.LSTM(128, return_sequences=True)(x)
        x = layers.Dropout(0.3)(x)
        x = layers.LSTM(64)(x)
        x = layers.Dropout(0.3)(x)
        
        # Dense layers for classification
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer (binary classification: real vs fake)
        output = layers.Dense(1, activation='sigmoid')(x)
        
        # Create model
        model = models.Model(inputs=input_layer, outputs=output)
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        self.model = model
        return model
    
    def load_model(self):
        """Load pre-trained model if exists"""
        if os.path.exists(self.model_path):
            self.model = keras.models.load_model(self.model_path)
            return True
        return False
    
    def save_model(self):
        """Save trained model"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.model.save(self.model_path)
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for model input
        - Resize to target size
        - Normalize pixel values
        - Apply face detection and cropping
        """
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect face (optional but improves accuracy)
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # If face detected, crop to face region
        if len(faces) > 0:
            x, y, w, h = faces[0]
            # Add padding
            padding = int(0.2 * w)
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(img.shape[1] - x, w + 2 * padding)
            h = min(img.shape[0] - y, h + 2 * padding)
            img = img[y:y+h, x:x+w]
        
        # Resize to model input size
        img = cv2.resize(img, self.img_size)
        
        # Normalize pixel values to [0, 1]
        img = img.astype('float32') / 255.0
        
        return img
    
    def extract_features(self, image_path):
        """
        Extract additional features for analysis
        - Texture analysis
        - Frequency domain features
        - Color distribution
        """
        img = cv2.imread(str(image_path))
        features = {}
        
        # Texture analysis using Laplacian variance
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        features['texture_variance'] = float(laplacian_var)
        
        # Frequency domain analysis (FFT)
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
        features['frequency_mean'] = float(np.mean(magnitude_spectrum))
        features['frequency_std'] = float(np.std(magnitude_spectrum))
        
        # Color distribution
        for i, color in enumerate(['blue', 'green', 'red']):
            hist = cv2.calcHist([img], [i], None, [256], [0, 256])
            features[f'{color}_mean'] = float(np.mean(hist))
            features[f'{color}_std'] = float(np.std(hist))
        
        return features
    
    def predict(self, image_path):
        """
        Predict if image is real or fake
        Returns: dict with prediction, confidence, and analysis details
        """
        if self.model is None:
            # Try to load existing model
            if not self.load_model():
                # Build new model if no saved model exists
                self.build_model()
        
        # Preprocess image
        img = self.preprocess_image(image_path)
        img_batch = np.expand_dims(img, axis=0)
        
        # Make prediction
        prediction = self.model.predict(img_batch, verbose=0)[0][0]
        
        # Extract additional features
        features = self.extract_features(image_path)
        
        # Determine result
        is_fake = prediction > 0.5
        confidence = float(prediction if is_fake else 1 - prediction)
        
        # Analyze artifacts
        artifacts = []
        if features['texture_variance'] < 100:
            artifacts.append('Low texture variance (possible smoothing)')
        if features['frequency_mean'] < 150:
            artifacts.append('Unusual frequency patterns')
        
        # Generate detailed analysis
        result = {
            'prediction': 'FAKE' if is_fake else 'REAL',
            'confidence': confidence * 100,
            'raw_score': float(prediction),
            'artifacts_detected': artifacts,
            'features': features,
            'risk_level': 'HIGH' if confidence > 0.8 else 'MEDIUM' if confidence > 0.5 else 'LOW'
        }
        
        return result
    
    def create_heatmap(self, image_path, output_path):
        """
        Create attention heatmap showing suspicious regions
        """
        img = cv2.imread(str(image_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply Laplacian to detect edges/artifacts
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = np.uint8(np.absolute(laplacian))
        
        # Create heatmap
        heatmap = cv2.applyColorMap(laplacian, cv2.COLORMAP_JET)
        
        # Overlay heatmap on original image
        overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        
        # Save result
        cv2.imwrite(str(output_path), overlay)
        
        return output_path


# Initialize global detector instance
detector = DeepfakeDetector()
