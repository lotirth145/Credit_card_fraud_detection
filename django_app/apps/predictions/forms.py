from django import forms
from ml_engine.model_loader import load_artifacts


class TransactionPredictionForm(forms.Form):

    account_no = forms.ChoiceField(
        label="Account Number",
        choices=[("", "Select Account Number")],
        initial=""
    )

    amount = forms.DecimalField(
        label="Transaction Amount",
        max_digits=12,
        decimal_places=2,
        min_value=0.01
    )

    transaction_hour = forms.IntegerField(
        label="Transaction Hour",
        min_value=0,
        max_value=23
    )

    merchant_category = forms.ChoiceField(
        label="Merchant Category",
        choices=[("", "Select Merchant Category")],
        initial=""
    )

    foreign_transaction = forms.ChoiceField(
        label="Foreign Transaction",
        choices=[
            ("0", "No"),
            ("1", "Yes")
        ]
    )

    location_mismatch = forms.ChoiceField(
        label="Location Mismatch",
        choices=[
            ("0", "No"),
            ("1", "Yes")
        ]
    )

    device_trust_score = forms.FloatField(
        label="Device Trust Score",
        min_value=0,
        max_value=100
    )

    velocity_last_24h = forms.IntegerField(
        label="Transactions in Last 24 Hours",
        min_value=0
    )

    cardholder_age = forms.IntegerField(
        label="Cardholder Age",
        min_value=0
    )

    def __init__(self, *args, **kwargs):
        kwargs.pop("user", None)
        super().__init__(*args, **kwargs)

        latest_artifacts = load_artifacts()
        account_profiles = latest_artifacts["account_profiles"]
        account_options = sorted(account_profiles.index.astype(str).tolist())
        self.fields["account_no"].choices = [
            ("", "Select Account Number")
        ] + [(account, account) for account in account_options]

        categorical_encoder = latest_artifacts["preprocessor"].named_transformers_[
            "categorical"
        ]
        merchant_options = sorted(
            str(value) for value in categorical_encoder.categories_[0]
        )
        self.fields["merchant_category"].choices = [
            ("", "Select Merchant Category")
        ] + [(category, category) for category in merchant_options]

# remove test.py code from all folder and makesure bbecause of that it cant disturb my running django app