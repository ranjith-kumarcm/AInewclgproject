from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import Upload
from django.core.files.storage import FileSystemStorage
from django.conf import settings
import os
import traceback
from .deepfake_model import detector

# ---------------- Frontend Pages ----------------
def index(request):
    return render(request, 'index.html')

def image_detector(request):
    return render(request, 'image-detector.html')

def video_detector(request):
    return render(request, 'video-detector.html')

def audio_detector(request):
    return render(request, 'audio-detector.html')


# ---------------- API for Detection ----------------
@csrf_exempt
def analyze_file(request):
    """
    Analyze uploaded image using CNN-RNN deepfake detection model
    """
    if request.method == 'POST':
        try:
            # Check if file is present
            if 'file' not in request.FILES:
                return JsonResponse({'error': 'No file uploaded'}, status=400)
            
            file = request.FILES['file']
            
            # Validate file type
            allowed_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
            file_ext = os.path.splitext(file.name)[1].lower()
            if file_ext not in allowed_extensions:
                return JsonResponse({
                    'error': f'Invalid file type. Allowed: {", ".join(allowed_extensions)}'
                }, status=400)
            
            # Save uploaded file
            fs = FileSystemStorage()
            filename = fs.save(file.name, file)
            file_path = fs.path(filename)
            
            # Run AI model prediction
            try:
                analysis_result = detector.predict(file_path)
                
                # Create heatmap
                heatmap_filename = f"heatmap_{filename}"
                heatmap_path = os.path.join(settings.MEDIA_ROOT, heatmap_filename)
                detector.create_heatmap(file_path, heatmap_path)
                
                # Save to database
                upload = Upload.objects.create(
                    file=filename,
                    result=analysis_result['prediction']
                )
                
                # Prepare response
                response_data = {
                    'success': True,
                    'filename': filename,
                    'file_url': fs.url(filename),
                    'heatmap_url': fs.url(heatmap_filename),
                    'prediction': analysis_result['prediction'],
                    'confidence': round(analysis_result['confidence'], 2),
                    'risk_level': analysis_result['risk_level'],
                    'artifacts_detected': analysis_result['artifacts_detected'],
                    'features': {
                        'texture_variance': round(analysis_result['features']['texture_variance'], 2),
                        'frequency_analysis': {
                            'mean': round(analysis_result['features']['frequency_mean'], 2),
                            'std': round(analysis_result['features']['frequency_std'], 2)
                        }
                    },
                    'analysis_details': {
                        'model': 'CNN-RNN Hybrid',
                        'architecture': 'Convolutional Neural Network + LSTM',
                        'features_analyzed': [
                            'Facial landmarks',
                            'Texture patterns',
                            'Frequency domain',
                            'Color distribution',
                            'Edge artifacts'
                        ]
                    }
                }
                
                return JsonResponse(response_data)
                
            except Exception as model_error:
                # Model prediction failed, return error with details
                error_trace = traceback.format_exc()
                print(f"Model prediction error: {error_trace}")
                
                return JsonResponse({
                    'error': 'Model prediction failed',
                    'details': str(model_error),
                    'filename': filename,
                    'file_url': fs.url(filename)
                }, status=500)
        
        except Exception as e:
            error_trace = traceback.format_exc()
            print(f"Error in analyze_file: {error_trace}")
            return JsonResponse({
                'error': 'File processing failed',
                'details': str(e)
            }, status=500)
    
    return JsonResponse({'error': 'Invalid request method'}, status=400)
