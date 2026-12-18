from django.contrib import admin
from .models import CardAccount, Transaction

@admin.register(CardAccount)
class CardAccountAdmin(admin.ModelAdmin):
    list_display = ("account_no", "user", "cardholder_age", "created_at")
    search_fields = ("account_no",)

@admin.register(Transaction)
class TransactionAdmin(admin.ModelAdmin):
    list_display = ("account", "amount", "merchant_category", "is_used_for_training", "created_at")
    list_filter = ("is_used_for_training", "merchant_category")



