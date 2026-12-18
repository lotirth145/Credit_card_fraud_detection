from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Q, Count
from django.views.decorators.http import require_POST
from django.contrib import messages
from django.http import HttpResponse
from django.conf import settings
import logging
import csv
from django.db import DatabaseError

from .forms import TransactionPredictionForm
from .models import TransactionPrediction
from ml_engine.prediction import predict_transaction

import os
import requests

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8001")

logger = logging.getLogger(__name__)

def _api_headers():
    return {"X-API-Key": settings.FRAUD_API_KEY}

@login_required
def predict_transaction_view(request):

    if request.method == "POST":

        form = TransactionPredictionForm(request.POST, user=request.user)

        if form.is_valid():

            data = form.cleaned_data

            try:
                
                response = requests.post(
                    f"{FASTAPI_URL}/predict",
                    json={
                        "account_no": data["account_no"],
                        "amount": float(data["amount"]),
                        "transaction_hour": int(data["transaction_hour"]),
                        "merchant_category": data["merchant_category"],
                        "foreign_transaction": int(data["foreign_transaction"]),
                        "location_mismatch": int(data["location_mismatch"]),
                        "device_trust_score": float(data["device_trust_score"]),
                        "velocity_last_24h": int(data["velocity_last_24h"]),
                        "cardholder_age": int(data["cardholder_age"]),
                    },
                    timeout=15,
                )

                if response.status_code != 200:
                    detail = response.json().get("detail", "FastAPI prediction failed.")
                    raise ValueError(detail)

                result = response.json()

                prediction = TransactionPrediction.objects.create(
                    user=request.user,
                    account_no=data["account_no"],
                    amount=data["amount"],
                    transaction_hour=data["transaction_hour"],
                    merchant_category=data["merchant_category"],
                    foreign_transaction=(data["foreign_transaction"] == "1"),
                    location_mismatch=(data["location_mismatch"] == "1"),
                    device_trust_score=data["device_trust_score"],
                    velocity_last_24h=data["velocity_last_24h"],
                    cardholder_age=data["cardholder_age"],
                    ratio_anomaly=result["ratio_anomaly"],
                    autoencoder_anomaly=result["autoencoder_anomaly"],
                    fraud_detected=result["fraud_detected"],
                    reconstruction_error=result["reconstruction_error"],
                    anomaly_threshold=result["anomaly_threshold"],
                    final_result=result["final_result"],
                )

                return render(
                    request,
                    "predictions/result.html",
                    {
                        "result": result,
                        "prediction": prediction,
                    },
                )

            except requests.RequestException:
                form.add_error(
                    None,
                    "Could not connect to the FastAPI prediction server. Make sure FastAPI is running on port 8001."
                )
            except Exception as error:
                form.add_error(
                    None,
                    f"Prediction error: {error}"
                )

    else:
        form = TransactionPredictionForm(user=request.user)

    return render(
        request,
        "predictions/predict.html",
        {"form": form},
    )


@login_required
def prediction_history_view(request):

    predictions = TransactionPrediction.objects.filter(
        user=request.user
    ).order_by("-created_at")

    search_query = request.GET.get("search", "").strip()

    if search_query:
        predictions = predictions.filter(
            account_no__icontains=search_query
        )

    status = request.GET.get("status", "")

    if status == "fraud":
        predictions = predictions.filter(fraud_detected=True)

    elif status == "not_fraud":
        predictions = predictions.filter(fraud_detected=False)

    all_predictions = TransactionPrediction.objects.filter(
        user=request.user
    )

    total_count = all_predictions.count()

    fraud_count = all_predictions.filter(
        fraud_detected=True
    ).count()

    not_fraud_count = all_predictions.filter(
        fraud_detected=False
    ).count()

    paginator = Paginator(predictions, 10)

    page_number = request.GET.get("page")

    page_obj = paginator.get_page(page_number)

    context = {
        "page_obj": page_obj,
        "total_count": total_count,
        "fraud_count": fraud_count,
        "not_fraud_count": not_fraud_count,
        "search_query": search_query,
        "selected_status": status,
    }

    return render(
        request,
        "predictions/history.html",
        context
    )


@login_required
@require_POST
def delete_prediction_view(request, pk):

    deleted_count, _ = TransactionPrediction.objects.filter(
        pk=pk,
        user=request.user
    ).delete()

    if deleted_count:
        messages.success(
            request,
            "Prediction record deleted successfully."
        )
    else:
        messages.warning(
            request,
            "This prediction could not be found or has already been deleted."
        )

    return redirect("predictions:history")


@login_required
@require_POST
def delete_all_predictions_view(request):
    deleted_count, _ = TransactionPrediction.objects.filter(
        user=request.user
    ).delete()

    if deleted_count:
        messages.success(request, f"Deleted {deleted_count} prediction record(s).")
    else:
        messages.info(request, "There were no prediction records to delete.")

    return redirect("predictions:history")


@login_required
@require_POST
def predict_csv_view(request):
    csv_file = request.FILES.get("csv_file")
    if not csv_file:
        messages.error(request, "Please select a CSV file for batch prediction.")
        return redirect("predictions:predict_transaction")

    try:
        response = requests.post(
        f"{settings.FASTAPI_URL}/predict-csv",
        files={"file": (csv_file.name, csv_file.read(), "text/csv")},
        headers=_api_headers(),
        timeout=60,
    )
        if response.status_code != 200:
            messages.error(request, response.json().get("detail", "Batch CSV prediction failed."))
            return redirect("predictions:predict_transaction")

        batch_data = response.json()

        for res in batch_data["results"]:
            TransactionPrediction.objects.create(
                user=request.user,
                account_no=res["account_no"],
                amount=res["amount"],
                transaction_hour=res["transaction_hour"],
                merchant_category=res["merchant_category"],
                foreign_transaction=bool(res["foreign_transaction"]),
                location_mismatch=bool(res["location_mismatch"]),
                device_trust_score=res["device_trust_score"],
                velocity_last_24h=res["velocity_last_24h"],
                cardholder_age=res["cardholder_age"],
                ratio_anomaly=res["ratio_anomaly"],
                autoencoder_anomaly=res["autoencoder_anomaly"],
                fraud_detected=res["fraud_detected"],
                reconstruction_error=res["reconstruction_error"],
                anomaly_threshold=res["anomaly_threshold"],
                final_result=res["final_result"],
            )

        return render(request, "predictions/batch_result.html", {"batch": batch_data})

    except requests.RequestException:
        messages.error(request, "Could not connect to FastAPI on port 8001.")
        return redirect("predictions:predict_transaction")

@login_required
def download_sample_csv_view(request):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="sample_fraud_transactions.csv"'
    writer = csv.writer(response)
    writer.writerow([
        "account_no", "amount", "transaction_hour", "merchant_category",
        "foreign_transaction", "location_mismatch", "device_trust_score",
        "velocity_last_24h", "cardholder_age"
    ])
    writer.writerow(["ACC0901", 450, 14, "Grocery", 0, 0, 85, 1, 30])
    writer.writerow(["ACC0901", 8500, 2, "Electronics", 1, 1, 12, 7, 30])
    return response

@login_required
def export_predictions_csv_view(request):
    predictions = TransactionPrediction.objects.filter(user=request.user).order_by("-created_at")
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="prediction_history_report.csv"'

    writer = csv.writer(response)
    writer.writerow([
        "Account No",
        "Amount",
        "Hour",
        "Merchant Category",
        "Foreign",
        "Location Mismatch",
        "Device Trust",
        "Velocity 24h",
        "Ratio Anomaly",
        "Autoencoder Anomaly",
        "Reconstruction Error",
        "Threshold",
        "Final Result",
        "Date",
    ])

    for p in predictions:
        writer.writerow([
            p.account_no,
            p.amount,
            p.transaction_hour,
            p.merchant_category,
            p.foreign_transaction,
            p.location_mismatch,
            p.device_trust_score,
            p.velocity_last_24h,
            p.ratio_anomaly,
            p.autoencoder_anomaly,
            round(p.reconstruction_error, 6) if p.reconstruction_error is not None else "",
            round(p.anomaly_threshold, 6) if p.anomaly_threshold is not None else "",
            p.final_result,
            p.created_at.strftime("%Y-%m-%d %H:%M:%S") if p.created_at else "",
        ])

    return response


