# Credit Card Fraud Detection System

A full-stack machine learning web application for detecting fraudulent credit card transactions. The system combines a **Django** web interface for user accounts, transaction management, and prediction history with a high-performance **FastAPI** microservice for model training and real-time fraud inference, all containerized with **Docker**.

---

## Key Features

* **Transaction Management:** Add individual transactions or upload bulk transaction datasets via CSV.
* **Real-Time Fraud Prediction:** Evaluate transaction risk using behavioral and statistical features (such as spending ratios, z-scores, and unusual categories).
* **Model Training Pipeline:** Trigger model training directly from the web dashboard via the FastAPI service.
* **Prediction History & Reporting:** Track past predictions, filter by fraud status, and export results to CSV.
* **Secure Microservice Communication:** Protected endpoints between Django and FastAPI using `X-API-Key` header authentication.
* **Containerized Deployment:** Multi-container setup using Docker Compose for seamless local development and team sharing.

---

## Tech Stack

* **Frontend & Web Backend:** Django, HTML/CSS, Bootstrap
* **ML & API Service:** FastAPI, Uvicorn, Pandas, NumPy, Scikit-learn / Deep Learning
* **Database & Caching:** SQLite
* **DevOps & Deployment:** Docker, Docker Compose, 

---

## Project Structure

```text
Credit_card_fraud_detection/
├── django_app/             # Django web application (accounts, transactions, predictions)
├── fastapi_service/        # FastAPI ML microservice (training & inference endpoints)
├── docker-compose.yml      # Multi-container orchestration
├── .env.example            # Template for environment variables
└── README.md               # Project documentation
```

---

## Getting Started

### Prerequisites

* [Docker](https://www.docker.com/) and **Docker Compose** installed on your machine.
* Git (to clone the repository).

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Configure environment variables:**
   Create a `.env` file in the root directory (based on `.env.example`) and add your secret keys:
   ```env
   DJANGO_SECRET_KEY=your-django-secret-key
   DEBUG=False
   ALLOWED_HOSTS=localhost,127.0.0.1
   FRAUD_API_KEY=your-shared-fastapi-key
   FASTAPI_URL=http://fastapi_service:8001
   ```

3. **Build and run the containers:**
   ```bash
   docker compose up --build
   ```

4. **Run database migrations (if not automated in entrypoint):**
   ```bash
   docker compose exec django_app python manage.py migrate
   ```

---

## Usage

Once the containers are running, access the services in your browser:

* **Django Web Dashboard:** `http://127.0.0.1:8000`
* **FastAPI Interactive Docs (Swagger UI):** `http://127.0.0.1:8001/docs`

### Basic Workflow
1. Register or log in to an account on the Django dashboard.
2. Navigate to the **Transactions** section to upload a CSV dataset and train the fraud detection model.
3. Submit new transactions individually or in batches to generate fraud predictions.
4. View and export your results from the **Predictions History** page.

---

## License

This project is open-source and available under the [MIT License](LICENSE).
