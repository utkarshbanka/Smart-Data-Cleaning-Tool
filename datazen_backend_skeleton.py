"""
DataZen Backend - Basic Data Cleaning Flow (Fixed for NumPy serialization)
File: datazen_backend_skeleton.py

- Upload dataset (CSV/Excel)
- Preview cleaning suggestions
- Apply cleaning choices (mean/median/mode/dropna/remove_duplicates, convert date, split date)
- Save cleaned CSV and provide download
"""

from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
from pathlib import Path
import uuid
import shutil
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"
for d in (UPLOAD_DIR, REPORT_DIR):
    d.mkdir(exist_ok=True)

app = FastAPI(title="DataZen - Cleaning Flow")

# --- CORS for frontend testing ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Simple in-memory DB ---
DATABASE = {"datasets": {}}

# --- Models ---
class User(BaseModel):
    id: str = "user_demo"
    email: str = "demo@example.com"

class UploadResponse(BaseModel):
    dataset_id: str
    filename: str
    message: str

class CleanPreviewResponse(BaseModel):
    dataset_id: str
    filename: str
    columns: Dict[str, Any]
    duplicate_count: int

class ColumnAction(BaseModel):
    action: str  # one of: 'mean','median','mode','dropna','leave'
    convert_date: Optional[bool] = False
    split_date: Optional[bool] = False

class CleanApplyRequest(BaseModel):
    dataset_id: str
    actions: Dict[str, ColumnAction]
    remove_duplicates: Optional[bool] = False

# --- Utilities ---
def save_upload_file(upload_file: UploadFile, destination: Path) -> None:
    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    upload_file.file.close()

async def get_current_user():
    return User()

def convert_numpy(obj: Any):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, (np.bool_, np.bool)):
        return bool(obj)
    return obj

# --- Routes ---
@app.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...), user: User = Depends(get_current_user)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ['.csv', '.xls', '.xlsx']:
        raise HTTPException(status_code=400, detail="Only CSV or Excel files are supported for now")

    dataset_id = str(uuid.uuid4())
    saved_name = f"{dataset_id}{ext}"
    dest = UPLOAD_DIR / saved_name
    save_upload_file(file, dest)

    DATABASE['datasets'][dataset_id] = {
        'filename': file.filename,
        'saved_path': str(dest),
    }

    return UploadResponse(dataset_id=dataset_id, filename=file.filename, message="Uploaded successfully")

@app.get("/clean/preview", response_model=CleanPreviewResponse)
async def clean_preview(dataset_id: str, user: User = Depends(get_current_user)):
    meta = DATABASE['datasets'].get(dataset_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Dataset not found")

    path = Path(meta['saved_path'])
    try:
        if path.suffix in ('.xls', '.xlsx'):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read dataset: {e}")

    columns_info = {}
    for col in df.columns:
        ser = df[col]
        missing = int(ser.isnull().sum())
        dtype = str(ser.dtype)
        col_info = {"missing": missing, "dtype": dtype}

        # numeric suggestions
        if pd.api.types.is_numeric_dtype(ser):
            col_info.update({
                "suggest_mean": None if ser.dropna().empty else float(ser.mean()),
                "suggest_median": None if ser.dropna().empty else float(ser.median()),
                "suggest_mode": None if ser.dropna().empty else convert_numpy(ser.mode().iloc[0]) if not ser.mode().empty else None,
                "is_numeric": True,
            })
        else:
            # categorical/object
            col_info.update({
                "suggest_mode": None if ser.dropna().empty else convert_numpy(ser.mode().iloc[0]) if not ser.mode().empty else None,
                "is_numeric": False,
            })

        # detect date-like columns
        if ser.dropna().shape[0] > 0 and ser.dtype == 'object':
            sample = ser.dropna().astype(str).head(20)
            parsed = pd.to_datetime(sample, errors='coerce')
            success_rate = parsed.notna().sum() / len(sample)
            col_info['date_like_sample_rate'] = float(success_rate)
            col_info['can_convert_to_date'] = bool(success_rate >= 0.6)
        else:
            col_info['date_like_sample_rate'] = 0.0
            col_info['can_convert_to_date'] = pd.api.types.is_datetime64_any_dtype(ser)

        # convert all to native python types
        col_info = {k: convert_numpy(v) for k, v in col_info.items()}
        columns_info[col] = col_info

    duplicate_count = int(df.duplicated().sum())

    return CleanPreviewResponse(
        dataset_id=dataset_id,
        filename=meta['filename'],
        columns=columns_info,
        duplicate_count=duplicate_count
    )

@app.post("/clean/apply")
async def clean_apply(req: CleanApplyRequest, user: User = Depends(get_current_user)):
    meta = DATABASE['datasets'].get(req.dataset_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Dataset not found")

    path = Path(meta['saved_path'])
    try:
        if path.suffix in ('.xls', '.xlsx'):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read dataset: {e}")

    # remove duplicates
    removed = 0
    if req.remove_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)

    # apply column actions
    for col, action_obj in req.actions.items():
        if col not in df.columns:
            continue
        ser = df[col]
        action = action_obj.action

        if action == 'leave':
            continue
        if action == 'dropna':
            df = df[~ser.isnull()]
            continue

        # numeric fills
        if action in ('mean', 'median') and pd.api.types.is_numeric_dtype(ser):
            val = float(ser.mean()) if action == 'mean' else float(ser.median())
            df[col] = ser.fillna(val)
            continue

        # mode fill
        if action == 'mode':
            modes = ser.mode()
            if not modes.empty:
                val = convert_numpy(modes.iloc[0])
                df[col] = ser.fillna(val)
            continue

        # convert date
        if action_obj.convert_date:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            if action_obj.split_date:
                df[f"{col}_day"] = df[col].dt.day
                df[f"{col}_month"] = df[col].dt.month
                df[f"{col}_year"] = df[col].dt.year
                df = df.drop(columns=[col])

    # save cleaned CSV
    out_path = REPORT_DIR / f"cleaned_{req.dataset_id}.csv"
    df.to_csv(out_path, index=False)

    return {
        "status": "cleaned",
        "dataset_id": req.dataset_id,
        "rows": len(df),
        "duplicates_removed": removed,
        "cleaned_path": f"/download/cleaned/{req.dataset_id}"
    }

@app.get("/download/cleaned/{dataset_id}")
async def download_cleaned(dataset_id: str):
    out = REPORT_DIR / f"cleaned_{dataset_id}.csv"
    if not out.exists():
        raise HTTPException(status_code=404, detail="Cleaned file not found")
    return FileResponse(str(out), filename=out.name)

@app.get("/health")
async def health():
    return {"status": "ok"}

# Minimal requirements helper
REQUIREMENTS = """
fastapi
uvicorn[standard]
pandas
python-multipart
pydantic
numpy
"""
(REQUIREMENTS_PATH := BASE_DIR / "requirements.txt").write_text(REQUIREMENTS)

print("DataZen backend ready. Run: uvicorn datazen_backend_skeleton:app --reload")
