
from django.db import models
from django.contrib.auth.models import User


class TransactionPrediction(models.Model):

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="predictions"
    )

    account_no = models.CharField(max_length=50)
    amount = models.DecimalField(max_digits=12, decimal_places=2)
    transaction_hour = models.IntegerField()
    merchant_category = models.CharField(max_length=100)

    foreign_transaction = models.BooleanField()
    location_mismatch = models.BooleanField()

    device_trust_score = models.FloatField()
    velocity_last_24h = models.IntegerField()
    cardholder_age = models.IntegerField()

    ratio_anomaly = models.BooleanField()
    autoencoder_anomaly = models.BooleanField()
    fraud_detected = models.BooleanField()

    reconstruction_error = models.FloatField()
    anomaly_threshold = models.FloatField()

    final_result = models.CharField(max_length=30)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.account_no} - {self.final_result}"
