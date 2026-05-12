from django.urls import path
from . import views

urlpatterns = [
    path('', views.predict_view, name='predict'),
    path('api/predict/', views.predict_api, name='predict_api'),
]
