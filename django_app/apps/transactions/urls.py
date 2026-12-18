from django.urls import path
from . import views

app_name = "transactions"

urlpatterns = [
    path("", views.add_transaction_view, name="add_transaction"),
    path("new-accounts/", views.accounts_list_view, name="new_accounts"),
    path("train/", views.train_model_view, name="train_model"),
    path("delete/<int:pk>/", views.delete_transaction_view, name="delete_transaction"),
    path("delete-all/", views.delete_all_transactions_view, name="delete_all_transactions"),
    path("upload-csv/", views.upload_training_csv_view, name="upload_training_csv"),
    

]



