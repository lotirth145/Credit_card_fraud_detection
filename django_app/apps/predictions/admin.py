
from django.contrib import admin
from .models import TransactionPrediction


@admin.register(TransactionPrediction)
class TransactionPredictionAdmin(admin.ModelAdmin):

    list_display = (
        "account_no",
        "amount",
        "merchant_category",
        "fraud_detected",
        "final_result",
        "created_at",
    )

    list_filter = (
        "fraud_detected",
        "ratio_anomaly",
        "autoencoder_anomaly",
        "created_at",
    )

    search_fields = (
        "account_no",
        "merchant_category",
    )

    ordering = ("-created_at",)

