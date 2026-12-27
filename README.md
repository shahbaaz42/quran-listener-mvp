# quran-listener-mvp

Stateless Quran recitation alignment and evaluation microservice (designed for Cloud Run in `asia-south1`, integrating with AcadInsights `modules/hifz/`).

## Prerequisites (Windows)

- Python 3.11+ (tested with Python 3.14)
- `ffmpeg` on `PATH` (required by `torchaudio` / `ctc-forced-aligner` for audio decoding)

If `ffmpeg` is not installed, install it on Windows with one of:

```powershell
winget install Gyan.FFmpeg
```

or using Chocolatey:

```powershell
choco install ffmpeg
```

Restart your terminal after installation and verify with `ffmpeg -version`.

## Setup (Windows PowerShell)

1. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Configure environment variables:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `GROQ_API_KEY`. By default `DATABASE_URL` uses local SQLite (`sqlite:///./quran_listener.db`); set a PostgreSQL 16 connection string for Cloud SQL.

4. Run database migrations:

```powershell
alembic upgrade head
```

5. Run tests:

```powershell
pytest
```
