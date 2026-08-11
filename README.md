# Predictive Maintenance API

Predictive Maintenance API is a Python-based service for building and exposing predictive maintenance models as an HTTP API. It provides endpoints to run inference, manage models, and retrieve predictions for equipment maintenance planning.

Features
- Expose ML models via a REST API
- Endpoints for prediction and model management
- Docker-ready for easy deployment

Requirements
- Python 3.10 or newer
- pip

Installation

1. Create a virtual environment and activate it:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
.\.venv\Scripts\activate   # Windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

Running locally

```bash
uvicorn app.main:app --reload
```

Running with Docker

```bash
docker build -t predictive-maintenance-api .
docker run -p 8000:8000 predictive-maintenance-api
```

Configuration

- Place environment variables in a .env file or set them in your environment.
- Common variables:
  - PORT - port to run the API (default: 8000)
  - MODEL_PATH - path to the trained model file

API

- GET /health - health check
- POST /predict - submit input data and receive predictions

Testing

```bash
pytest
```

Contributing

Contributions are welcome. Open an issue or a pull request with your changes.

License

This project is licensed under the MIT License - see the LICENSE file for details.
