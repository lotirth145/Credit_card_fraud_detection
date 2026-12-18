
from django.urls import path

from . import views

app_name = "predictions"

urlpatterns = [

    path("",views.predict_transaction_view,name="predict_transaction"),

    path("history/",views.prediction_history_view,name="history"),

    path("delete/<int:pk>/",views.delete_prediction_view,name="delete"),

    path("predict-csv/", views.predict_csv_view, name="predict_csv"),


]
