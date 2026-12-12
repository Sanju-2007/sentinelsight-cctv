# Setup Guide

## Prerequisites (Local macOS / Linux Development)

- **Python 3.11+** (tested locally on Python 3.14.4)
- **Node.js 20+** and **npm 10+** (tested locally on Node v22.23.4 / npm 10.9.9)
- **PostgreSQL 16** running locally on port `5432` (or Docker Compose)
- **FFmpeg** (required starting Phase 2 for RTSP/video transcoding and clip extraction)

## 1. Environment Configuration

```bash
cp .env.example .env
```

Update `DATABASE_URL`, `DATABASE_SYNC_URL`, and `TEST_DATABASE_URL` in `.env` if your PostgreSQL username or password differs.

## 2. Database Setup (Local PostgreSQL 16)

Create the application and test databases:

```bash
createdb -h 127.0.0.1 -p 5432 cctv_surveillance
createdb -h 127.0.0.1 -p 5432 cctv_surveillance_test
```

## 3. Backend Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify backend health:
- `http://127.0.0.1:8000/api/v1/health`
- `http://127.0.0.1:8000/docs` (OpenAPI documentation)

## 4. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## 5. Running Tests

Backend tests:
```bash
cd backend
source .venv/bin/activate
pytest -v
```

Frontend tests:
```bash
cd frontend
npm test
```

Playwright end-to-end tests (with backend + frontend running):
```bash
cd frontend
npm run test:e2e
```

## 6. Docker Compose Setup (Optional)

If Docker Desktop / Docker Engine is installed:
```bash
docker compose up --build
```
This starts PostgreSQL 16, Redis, MinIO, the FastAPI backend, and the React frontend.
