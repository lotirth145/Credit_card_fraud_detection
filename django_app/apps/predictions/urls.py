
from django.urls import path

from . import views

app_name = "predictions"

urlpatterns = [

    path("",views.predict_transaction_view,name="predict_transaction"),

    path("history/",views.prediction_history_view,name="history"),

    path("delete/<int:pk>/",views.delete_prediction_view,name="delete"),
    path("history/delete-all/", views.delete_all_predictions_view, name="delete_all"),

    path("predict-csv/", views.predict_csv_view, name="predict_csv"),

    path("sample-csv/", views.download_sample_csv_view, name="sample_csv"),
    path("export-csv/", views.export_predictions_csv_view, name="export_csv"),
    




]
