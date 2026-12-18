from django.shortcuts import render, redirect,get_object_or_404
from django.contrib.auth.decorators import login_required
from django.views.decorators.http import require_POST
from django.contrib import messages
import logging
import requests
from django.conf import settings
from django.db import DatabaseError, transaction

from ml_engine.train import retrain_autoencoder_with_new_data
from .models import CardAccount, Transaction
from .forms import AddTransactionForm
import os
import requests

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8001")

logger = logging.getLogger(__name__)

def _api_headers():
    return {"X-API-Key": settings.FRAUD_API_KEY}

def _extract_api_error(response) -> str:
    try:
        return response.json().get("detail", f"API returned status {response.status_code}.")
    except ValueError:
        return f"API returned unexpected status {response.status_code}."

@login_required
def add_transaction_view(request):
    if request.method == "POST":
        form = AddTransactionForm(request.POST, user=request.user)
        if form.is_valid():
            account = form.cleaned_data.get("existing_account")
            if not account:
                account, _ = CardAccount.objects.get_or_create(
                    account_no=form.cleaned_data["new_account_no"].strip(),
                    defaults={
                        "user": request.user,
                        "cardholder_age": form.cleaned_data["cardholder_age"],
                    },
                )

            tx = form.save(commit=False)
            tx.user = request.user
            tx.account = account
            tx.save()

            messages.success(request, f"Transaction saved for Account {account.account_no}.")
            return redirect("transactions:add_transaction")
    else:
        form = AddTransactionForm(user=request.user)

    return render(request, "transactions/add_transaction.html", {"form": form})


@login_required
def accounts_list_view(request):
    accounts = CardAccount.objects.filter(user=request.user).prefetch_related("transactions")
    transactions = Transaction.objects.filter(user=request.user).select_related("account")
    untrained_count = transactions.filter(is_used_for_training=False).count()

    return render(request, "transactions/accounts_list.html", {
        "accounts": accounts,
        "transactions": transactions,
        "untrained_count": untrained_count,
    })

@login_required
@require_POST
def train_model_view(request):
    all_tx = Transaction.objects.select_related("account")

    
    new_records = [
        {
            "account_no": str(tx.account.account_no),
            "amount": float(tx.amount),
            "transaction_hour": int(tx.transaction_hour),
            "merchant_category": str(tx.merchant_category),
            "foreign_transaction": int(tx.foreign_transaction),
            "location_mismatch": int(tx.location_mismatch),
            "device_trust_score": float(tx.device_trust_score),
            "velocity_last_24h": int(tx.velocity_last_24h),
            "cardholder_age": int(tx.account.cardholder_age),
        }
        for tx in all_tx
    ]

    try:
        response = requests.post(
            f"{FASTAPI_URL}/train",
            json={"new_records": new_records},
            headers=_api_headers(),
            timeout=120,
        )

        if response.status_code != 200:
            detail = response.json().get("detail", "FastAPI training failed.")
            messages.error(request, detail)
            return redirect("transactions:new_accounts")

        stats = response.json()["details"]

    except requests.RequestException:
        messages.error(
            request,
            "Could not connect to the FastAPI server. Make sure FastAPI is running on port 8001.",
        )
        return redirect("transactions:new_accounts")

    all_tx.update(is_used_for_training=True)

    messages.success(
        request,
        f"Model retrained on {stats['total_rows']} total rows ({stats['new_rows']} added rows). "
        f"New threshold: {stats['threshold']}. You can now run predictions using the updated model.",
    )
    return redirect("transactions:new_accounts")




@login_required
@require_POST
def delete_transaction_view(request, pk):
    tx = get_object_or_404(Transaction, pk=pk, user=request.user)
    account = tx.account
    tx.delete()


    if not account.transactions.exists():
        account.delete()

    messages.success(request, "Record deleted successfully.")
    return redirect("transactions:new_accounts")


@login_required
@require_POST
def delete_all_transactions_view(request):
    deleted_count, _ = Transaction.objects.filter(user=request.user).delete()

    if deleted_count:
        messages.success(request, f"Deleted {deleted_count} transaction record(s).")
    else:
        messages.info(request, "There were no transaction records to delete.")

    return redirect("transactions:new_accounts")


@login_required
@require_POST
def upload_training_csv_view(request):
    csv_file = request.FILES.get("csv_file")
    if not csv_file:
        messages.error(request, "Please choose a CSV file to upload.")
        return redirect("transactions:new_accounts")

    try:
        response = requests.post(
            f"{FASTAPI_URL}/train-csv",
            files={"file": (csv_file.name, csv_file.read(), "text/csv")},
            headers=_api_headers(),
            timeout=120,
        )
        if response.status_code != 200:
            messages.error(request, response.json().get("detail", "CSV training failed."))
            return redirect("transactions:new_accounts")

        payload = response.json()
        records = payload.get("parsed_records", [])

        with transaction.atomic():
            for rec in records:
                acc, _ = CardAccount.objects.get_or_create(
                    account_no=str(rec["account_no"]).strip(),
                    defaults={
                        "user": request.user,
                        "cardholder_age": int(rec["cardholder_age"]),
                    },
                )
                Transaction.objects.create(
                    user=request.user,
                    account=acc,
                    amount=rec["amount"],
                    transaction_hour=int(rec["transaction_hour"]),
                    merchant_category=str(rec["merchant_category"]),
                    foreign_transaction=bool(int(rec["foreign_transaction"])),
                    location_mismatch=bool(int(rec["location_mismatch"])),
                    device_trust_score=float(rec["device_trust_score"]),
                    velocity_last_24h=int(rec["velocity_last_24h"]),
                    is_used_for_training=True,
                )

        messages.info(
            request,
            payload.get("message", f"Uploaded {len(records)} rows and started background training."),
        )

    except requests.RequestException:
        messages.error(request, "Could not connect to FastAPI on port 8001.")

    return redirect("transactions:new_accounts")



