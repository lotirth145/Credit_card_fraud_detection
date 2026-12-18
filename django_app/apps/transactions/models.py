from django.db import models
from django.contrib.auth.models import User

class CardAccount(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="card_accounts")
    account_no = models.CharField(max_length=50, unique=True)
    cardholder_age = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.account_no

class Transaction(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="transactions")
    account = models.ForeignKey(CardAccount, on_delete=models.CASCADE, related_name="transactions")

    amount = models.DecimalField(max_digits=12, decimal_places=2)
    transaction_hour = models.IntegerField()
    merchant_category = models.CharField(max_length=100)
    foreign_transaction = models.BooleanField(default=False)
    location_mismatch = models.BooleanField(default=False)
    device_trust_score = models.FloatField()
    velocity_last_24h = models.IntegerField()

    is_used_for_training = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.account.account_no} - {self.amount}"


    

    

