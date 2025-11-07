from django.db import models

class Upload(models.Model):
    file = models.FileField(upload_to='uploads/')
    result = models.CharField(max_length=50, blank=True, null=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.file.name} - {self.result}"
