from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.db.models import Count, Q

from apps.predictions.models import TransactionPrediction

@login_required
def home(request):
    stats = TransactionPrediction.objects.filter(
        user=request.user
    ).aggregate(
        total_transactions=Count("pk"),
        fraud_count=Count("pk", filter=Q(fraud_detected=True)),
        normal_count=Count("pk", filter=Q(fraud_detected=False)),
    )

    return render(request, "dashboard/home.html", stats)
