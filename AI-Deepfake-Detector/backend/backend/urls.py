from django.contrib import admin
from django.urls import path, include
from detector import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),

    # Frontend Pages
    path('', views.index, name='index'),
    path('image/', views.image_detector, name='image_detector'),
    path('video/', views.video_detector, name='video_detector'),
    path('audio/', views.audio_detector, name='audio_detector'),

    # API endpoints
    path('api/', include('detector.urls')),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])
