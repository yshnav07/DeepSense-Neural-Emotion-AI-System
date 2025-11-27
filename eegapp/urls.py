from django.urls import path
from . import views

urlpatterns = [
    path("", views.landing, name="landing"),
    path("predict/", views.emotion_predict, name="emotion_predict"),
    path("chatbot/", views.chatbot, name="chatbot"),
    path("chatbot/clear/", views.clear_chat, name="clear_chat"),
]
