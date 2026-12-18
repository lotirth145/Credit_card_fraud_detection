from django import forms
from .models import CardAccount, Transaction
from ml_engine.model_loader import load_artifacts

class AddTransactionForm(forms.ModelForm):
    existing_account = forms.ModelChoiceField(
        queryset=CardAccount.objects.none(),
        required=False,
        empty_label="-- Select Existing Account (or enter new below) --",
        widget=forms.Select(attrs={"class": "form-select"})
    )
    new_account_no = forms.CharField(
        required=False,
        max_length=50,
        widget=forms.TextInput(attrs={"class": "form-control", "placeholder": "Enter new Account No (if new)"})
    )
    cardholder_age = forms.IntegerField(
        required=False,
        min_value=18,
        max_value=100,
        widget=forms.NumberInput(attrs={"class": "form-control", "placeholder": "Age (for new account)"})
    )
    merchant_category = forms.ChoiceField(
        widget=forms.Select(attrs={"class": "form-select"})
    )

    class Meta:
        model = Transaction
        fields = [
            "amount",
            "transaction_hour",
            "merchant_category",
            "foreign_transaction",
            "location_mismatch",
            "device_trust_score",
            "velocity_last_24h",
        ]
        widgets = {
            "amount": forms.NumberInput(attrs={"class": "form-control", "step": "0.01", "min": "0.01"}),
            "transaction_hour": forms.NumberInput(attrs={"class": "form-control", "min": 0, "max": 23}),
            "foreign_transaction": forms.CheckboxInput(attrs={"class": "form-check-input"}),
            "location_mismatch": forms.CheckboxInput(attrs={"class": "form-check-input"}),
            "device_trust_score": forms.NumberInput(attrs={"class": "form-control", "step": "0.01", "min": 0, "max": 100}),
            "velocity_last_24h": forms.NumberInput(attrs={"class": "form-control", "min": 0}),
        }

    def __init__(self, *args, **kwargs):
        user = kwargs.pop("user", None)
        super().__init__(*args, **kwargs)

        latest_artifacts = load_artifacts()
        preprocessor = latest_artifacts["preprocessor"]
        categorical_encoder = preprocessor.named_transformers_["categorical"]
        merchant_categories = sorted(
            str(value)
            for value in categorical_encoder.categories_[0]
        )
        self.fields["merchant_category"].choices = [
            (category, category)
            for category in merchant_categories
        ]

        if user is not None:
            self.fields["existing_account"].queryset = CardAccount.objects.filter(user=user)

    def clean(self):
        cleaned_data = super().clean()
        existing = cleaned_data.get("existing_account")
        new_acc = cleaned_data.get("new_account_no", "").strip()
        age = cleaned_data.get("cardholder_age")

        if not existing and not new_acc:
            raise forms.ValidationError("Select an existing account or enter a new Account No.")
        if not existing and new_acc and not age:
            raise forms.ValidationError("Please enter Cardholder Age when creating a new account.")
        return cleaned_data

    def clean_amount(self):
        amount = self.cleaned_data["amount"]
        if amount <= 0:
            raise forms.ValidationError("Transaction amount must be greater than zero.")
        return amount


