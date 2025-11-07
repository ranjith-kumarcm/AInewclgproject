from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import Upload
from django.core.files.storage import FileSystemStorage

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
    if request.method == 'POST':
        file = request.FILES['file']
        fs = FileSystemStorage()
        filename = fs.save(file.name, file)

        # Placeholder logic (replace with actual AI model later)
        result = "Fake" if "fake" in file.name.lower() else "Real"

        upload = Upload.objects.create(file=filename, result=result)
        return JsonResponse({'filename': filename, 'result': result})
    return JsonResponse({'error': 'Invalid request'}, status=400)
