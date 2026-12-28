
import json
import csv
import zipfile
import traceback
import uuid
import time
import re
import statistics
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    BackgroundTasks
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.orchestration.workflow import AutoMLWorkflow
from backend.agents.chatbot_agent import AutoDataScientistChatbot


# -------------------------------------------------
# PROJECT CONFIGURATION
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

UPLOAD_DIR = PROJECT_ROOT / "datasets" / "raw" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR = PROJECT_ROOT / "reports"

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MANUAL_CLEAN_DIR = PROJECT_ROOT / "datasets" / "processed" / "manual_cleaning"
MANUAL_CLEAN_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

MAX_UPLOAD_SIZE = 50 * 1024 * 1024


# -------------------------------------------------
# FASTAPI APPLICATION
# -------------------------------------------------

app = FastAPI(
    title="GraphOptix API",
    description=(
        "An autonomous AI Data Scientist powered by "
        "LangGraph, Gemini, Optuna and machine learning."
    ),
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# -------------------------------------------------
# REQUEST MODELS
# -------------------------------------------------

class RunRequest(BaseModel):

    filename: str

    target_column: str

    user_objective: str | None = None


class DatasetCleanRequest(BaseModel):
    keep_columns: list[str]
    missing_columns: list[str] = []
    missing_strategy: str = "keep"
    remove_duplicates: bool = True


class ChatRequest(BaseModel):

    message: str

    session_id: str | None = None

    run_id: str | None = None


# Each session maintains its own chatbot and history.
chat_sessions = {}


# -------------------------------------------------
# WORKFLOW PROGRESS TRACKING
# -------------------------------------------------

STAGE_NAMES = [
    "dataset_intelligence",
    "data_cleaning",
    "eda",
    "feature_engineering",
    "strategy_generation",
    "optimization",
    "experiment_management",
    "review",
    "prepare_next_round",
    "model_evaluation",
    "shap_explainability"
]


def validate_run_id(run_id: str):

    if not re.fullmatch(r"[a-fA-F0-9]{8}", run_id):

        raise HTTPException(
            status_code=400,
            detail="Invalid run ID."
        )


def get_progress_path(run_id: str):

    validate_run_id(run_id)

    return (
        EXPERIMENTS_DIR
        / run_id
        / "progress.json"
    )


def save_progress(run_id: str, progress: dict):

    path = get_progress_path(run_id)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w") as file:

        json.dump(
            progress,
            file,
            indent=4,
            default=str
        )

    temp_path.replace(path)


def calculate_eta(progress: dict):

    completed_durations = []

    for stage in progress["stages"]:

        for execution in stage.get("executions", []):

            duration = execution.get("duration_seconds")

            if duration is not None and duration > 0:

                completed_durations.append(duration)

    if not completed_durations:

        return None

    average_duration = statistics.mean(
        completed_durations
    )

    pending_count = sum(
        1
        for stage in progress["stages"]
        if stage["status"] == "pending"
    )

    running_count = sum(
        1
        for stage in progress["stages"]
        if stage["status"] == "running"
    )

    # Include the running stage as one estimated stage.
    remaining_stages = pending_count + running_count

    if remaining_stages == 0:

        return 0

    return round(
        average_duration * remaining_stages
    )


def get_initial_progress(run_id: str):

    stages = []

    for stage_name in STAGE_NAMES:

        stages.append({
            "name": stage_name,
            "status": "pending",
            "round": None,
            "started_at": None,
            "completed_at": None,
            "duration_seconds": None,
            "error": None,
            "executions": []
        })

    return {

        "run_id": run_id,

        "status": "pending",

        "progress_percent": 0,

        "current_stage": None,

        "stages": stages,

        "started_at": None,

        "completed_at": None,

        "total_duration_seconds": None,

        "eta_seconds": None,

        "error": None
    }


def update_stage_progress(
    run_id: str,
    stage_name: str,
    stage_status: str,
    details: dict | None = None
):

    details = details or {}

    progress_path = get_progress_path(run_id)

    if not progress_path.exists():

        return

    with open(progress_path, "r") as file:

        progress = json.load(file)

    stage = next(
        (
            item
            for item in progress["stages"]
            if item["name"] == stage_name
        ),
        None
    )

    if stage is None:

        return

    current_time = time.time()

    if stage_status == "running":

        execution = {
            "round": details.get("round"),
            "started_at": current_time,
            "completed_at": None,
            "duration_seconds": None,
            "status": "running"
        }

        stage["executions"].append(execution)

        stage["status"] = "running"

        stage["round"] = details.get("round")

        stage["started_at"] = current_time

        stage["completed_at"] = None

        stage["duration_seconds"] = None

        stage["error"] = None

        progress["status"] = "running"

        progress["current_stage"] = stage_name

        if progress["started_at"] is None:

            progress["started_at"] = current_time

    elif stage_status in ["completed", "failed"]:

        stage["status"] = stage_status

        stage["completed_at"] = (
            details.get("completed_at", current_time)
        )

        stage["duration_seconds"] = details.get(
            "duration_seconds"
        )

        stage["error"] = details.get("error")

        if stage["executions"]:

            execution = stage["executions"][-1]

            execution["status"] = stage_status

            execution["completed_at"] = (
                stage["completed_at"]
            )

            execution["duration_seconds"] = (
                stage["duration_seconds"]
            )

        if stage_status == "failed":

            progress["status"] = "failed"

            progress["error"] = details.get(
                "error",
                "Workflow stage failed."
            )

    # Count unique stages completed at least once.
    completed_count = sum(
        1
        for item in progress["stages"]
        if item["status"] == "completed"
    )

    total_stages = len(progress["stages"])

    progress["progress_percent"] = round(
        completed_count / total_stages * 100
    )

    progress["eta_seconds"] = calculate_eta(progress)

    save_progress(
        run_id,
        progress
    )


def finish_progress(run_id: str):

    progress_path = get_progress_path(run_id)

    if not progress_path.exists():

        return

    with open(progress_path, "r") as file:

        progress = json.load(file)

    current_time = time.time()

    # Conditional nodes not visited by LangGraph are skipped.
    for stage in progress["stages"]:

        if stage["status"] == "pending":

            stage["status"] = "skipped"

    progress["status"] = "completed"

    progress["progress_percent"] = 100

    progress["current_stage"] = None

    progress["completed_at"] = current_time

    if progress["started_at"] is not None:

        progress["total_duration_seconds"] = round(
            current_time - progress["started_at"],
            2
        )

    progress["eta_seconds"] = 0

    progress["error"] = None

    save_progress(
        run_id,
        progress
    )


def fail_progress(run_id: str, error: str):

    progress_path = get_progress_path(run_id)

    if not progress_path.exists():

        return

    with open(progress_path, "r") as file:

        progress = json.load(file)

    progress["status"] = "failed"

    progress["error"] = error

    progress["completed_at"] = time.time()

    progress["current_stage"] = None

    if progress["started_at"] is not None:

        progress["total_duration_seconds"] = round(
            progress["completed_at"] - progress["started_at"],
            2
        )

    progress["eta_seconds"] = None

    save_progress(
        run_id,
        progress
    )


# -------------------------------------------------
# BACKGROUND AUTOML EXECUTION
# -------------------------------------------------

def execute_automl_workflow(
    run_id: str,
    file_path: str,
    target_column: str,
    user_objective: str | None
):

    print(
        f"\nStarting background AutoML run: {run_id}"
    )

    try:

        def progress_callback(
            stage_name,
            stage_status,
            details=None
        ):

            update_stage_progress(
                run_id=run_id,
                stage_name=stage_name,
                stage_status=stage_status,
                details=details
            )

        workflow = AutoMLWorkflow(
            progress_callback=progress_callback
        )

        final_state = workflow.run(
            file_path=file_path,
            target_column=target_column,
            user_objective=user_objective,
            run_id=run_id
        )

        # Verify the run-specific summary exists.
        summary_path = (
            EXPERIMENTS_DIR
            / run_id
            / "final"
            / "reports"
            / "workflow_summary.json"
        )

        if not summary_path.exists():

            raise FileNotFoundError(
                "Workflow completed but run summary was not generated."
            )

        # Complete progress only after summary has been saved.
        finish_progress(run_id)

        # Invalidate old chatbot sessions after successful run.
        chat_sessions.clear()

        print(
            f"Background AutoML run completed: {run_id}"
        )

    except Exception as exc:

        traceback.print_exc()

        fail_progress(
            run_id,
            str(exc)
        )

        print(
            f"Background AutoML run failed: {run_id}"
        )


# -------------------------------------------------
# HOME
# -------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to GraphOptix API",
        "status": "running",
        "version": "1.1.0"
    }


# -------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "GraphOptix",
        "backend": "FastAPI"
    }


# -------------------------------------------------
# RESULTS API - LATEST COMPLETED RUN
# -------------------------------------------------

def get_latest_workflow_summary():

    experiments_dir = PROJECT_ROOT / "experiments"

    if not experiments_dir.exists():

        return None

    summary_files = list(
        experiments_dir.glob(
            "*/final/reports/workflow_summary.json"
        )
    )

    completed_runs = []

    for summary_path in summary_files:

        try:

            with open(summary_path, "r") as file:

                summary = json.load(file)

            if summary.get("status") == "completed":

                completed_runs.append(
                    (
                        summary_path.stat().st_mtime,
                        summary
                    )
                )

        except (OSError, json.JSONDecodeError):

            continue

    if not completed_runs:

        return None

    completed_runs.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return completed_runs[0][1]


@app.get("/results")
def get_results():

    try:

        summary = get_latest_workflow_summary()

        if summary is None:

            legacy_summary_path = (
                REPORT_DIR / "workflow_summary.json"
            )

            if not legacy_summary_path.exists():

                raise HTTPException(
                    status_code=404,
                    detail="No completed workflow results found."
                )

            with open(legacy_summary_path, "r") as file:

                summary = json.load(file)

        return {

            "status": summary.get("status"),

            "run_id": summary.get("run_id"),

            "file_path": summary.get("file_path"),

            "target_column": summary.get("target_column"),

            "problem_type": summary.get("problem_type"),

            "dataset_report": summary.get("dataset_report"),

            "cleaning_report": summary.get("cleaning_report"),

            "eda_report": summary.get("eda_report"),

            "feature_engineering_report": summary.get(
                "feature_engineering_report"
            ),

            "strategy": summary.get("strategy"),

            "best_experiment": summary.get("best_experiment"),

            "experiment_history": summary.get("experiment_history"),

            "review_report": summary.get("review_report"),

            "evaluation_report": summary.get("evaluation_report"),

            "shap_report": summary.get("shap_report")
        }

    except HTTPException:

        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Could not load workflow results: {str(exc)}"
        ) from exc


# -------------------------------------------------
# LIVE PROGRESS API
# -------------------------------------------------

@app.get("/progress/{run_id}")
def get_workflow_progress(run_id: str):

    progress_path = get_progress_path(run_id)

    if not progress_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Progress information not found for this run."
        )

    try:

        with open(progress_path, "r") as file:

            progress = json.load(file)

        # Refresh ETA from persisted stage execution timings.
        progress["eta_seconds"] = calculate_eta(progress)

        return progress

    except (OSError, json.JSONDecodeError) as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Could not read workflow progress: {str(exc)}"
        ) from exc


# -------------------------------------------------
# RUN STAGE INSPECTION AND ARTIFACT DOWNLOAD APIs
# -------------------------------------------------

STAGE_REPORT_FILES = {
    "dataset_intelligence": "dataset_report.json",
    "data_cleaning": "cleaning_report.json",
    "eda": "eda_report.json",
    "feature_engineering": "feature_engineering_report.json",
    "model_evaluation": "evaluation_report.json",
    "shap_explainability": "shap_report.json",
    "workflow_summary": "workflow_summary.json"
}


def get_run_final_dir(run_id: str):
    validate_run_id(run_id)
    run_dir = EXPERIMENTS_DIR / run_id
    final_dir = run_dir / "final"
    summary_path = final_dir / "reports" / "workflow_summary.json"

    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="Completed run not found.")

    try:
        with open(summary_path, "r") as file:
            summary = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Run summary could not be read.") from exc

    if summary.get("status") != "completed":
        raise HTTPException(status_code=409, detail="This run has not completed.")

    return final_dir


def read_csv_preview(path: Path, limit: int = 20):
    rows = []
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        for index, row in enumerate(reader):
            if index >= limit:
                break
            rows.append(row)

    # Count rows without loading the complete CSV into memory.
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        total_rows = max(sum(1 for _ in file) - 1, 0)

    return {
        "columns": columns,
        "rows": rows,
        "preview_limit": limit,
        "total_rows": total_rows
    }


@app.get("/runs/{run_id}/stages")
def inspect_run_stages(run_id: str):
    final_dir = get_run_final_dir(run_id)
    reports_dir = final_dir / "reports"
    processed_dir = final_dir / "processed"

    reports = {}
    for stage_name, filename in STAGE_REPORT_FILES.items():
        report_path = reports_dir / filename
        if report_path.exists():
            try:
                with open(report_path, "r") as file:
                    reports[stage_name] = json.load(file)
            except (OSError, json.JSONDecodeError):
                reports[stage_name] = {"error": "Could not read report."}

    # Only expose files from this explicit allow-list.
    artifact_paths = {
        "cleaned_dataset": processed_dir / "cleaned_dataset.csv",
        "X_train": processed_dir / "X_train.csv",
        "X_test": processed_dir / "X_test.csv",
        "y_train": processed_dir / "y_train.csv",
        "y_test": processed_dir / "y_test.csv",
        "preprocessor_config": processed_dir / "preprocessor_config.joblib",
        "shap_background": reports_dir / "shap_background.csv",
        "best_model": final_dir / "models" / "best_model.joblib"
    }

    previews = {}
    artifacts = {}
    for name, path in artifact_paths.items():
        if path.is_file():
            artifacts[name] = {
                "filename": path.name,
                "download_url": f"/runs/{run_id}/artifacts/{name}"
            }
            if path.suffix.lower() == ".csv":
                previews[name] = read_csv_preview(path)

    # Include the report JSON files in the downloadable artifact list too.
    for stage_name, filename in STAGE_REPORT_FILES.items():
        path = reports_dir / filename
        if path.is_file():
            artifact_name = f"report_{stage_name}"
            artifacts[artifact_name] = {
                "filename": path.name,
                "download_url": f"/runs/{run_id}/artifacts/{artifact_name}"
            }

    return {
        "run_id": run_id,
        "reports": reports,
        "previews": previews,
        "artifacts": artifacts
    }


@app.get("/runs/{run_id}/csv/{artifact_name}")
def inspect_csv_page(
    run_id: str,
    artifact_name: str,
    page: int = 1,
    page_size: int = 20,
    search: str = ""
):
    """Return one searchable CSV page plus lightweight column profiling."""
    if page < 1:
        raise HTTPException(status_code=400, detail="Page must be at least 1.")
    if page_size not in {10, 20, 50, 100}:
        raise HTTPException(status_code=400, detail="Page size must be 10, 20, 50 or 100.")

    final_dir = get_run_final_dir(run_id)
    allowed_csvs = {
        "cleaned_dataset": final_dir / "processed" / "cleaned_dataset.csv",
        "X_train": final_dir / "processed" / "X_train.csv",
        "X_test": final_dir / "processed" / "X_test.csv",
        "y_train": final_dir / "processed" / "y_train.csv",
        "y_test": final_dir / "processed" / "y_test.csv",
        "shap_background": final_dir / "reports" / "shap_background.csv",
    }
    csv_path = allowed_csvs.get(artifact_name)
    if csv_path is None or not csv_path.is_file():
        raise HTTPException(status_code=404, detail="CSV artifact is not available for this run.")

    needle = search.casefold().strip()
    rows = []
    total_rows = 0
    profile = []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        stats = {
            column: {"missing_count": 0, "unique": set(), "numeric": True, "seen_nonempty": False}
            for column in columns
        }
        for row in reader:
            for column in columns:
                value = (row.get(column) or "").strip()
                item = stats[column]
                if value == "":
                    item["missing_count"] += 1
                else:
                    item["seen_nonempty"] = True
                    if len(item["unique"]) < 100000:
                        item["unique"].add(value)
                    try:
                        float(value)
                    except (TypeError, ValueError):
                        item["numeric"] = False
            if needle and not any(needle in str(value or "").casefold() for value in row.values()):
                continue
            if total_rows >= (page - 1) * page_size and len(rows) < page_size:
                rows.append(row)
            total_rows += 1

        # Profile is calculated over all source rows, not only the current page/search.
        source_rows = sum(1 for _ in open(csv_path, "r", newline="", encoding="utf-8-sig")) - 1
        for column in columns:
            item = stats[column]
            missing = item["missing_count"]
            profile.append({
                "name": column,
                "dtype": "numeric" if item["numeric"] and item["seen_nonempty"] else "categorical/text",
                "missing_count": missing,
                "missing_percent": round((missing / source_rows) * 100, 2) if source_rows > 0 else 0,
                "unique_count": len(item["unique"])
            })

    return {
        "columns": columns,
        "rows": rows,
        "page": page,
        "page_size": page_size,
        "total_rows": total_rows,
        "total_source_rows": max(source_rows, 0),
        "search": search,
        "profile": profile
    }


@app.get("/runs/{run_id}/artifacts/{artifact_name}")
def download_run_artifact(run_id: str, artifact_name: str):
    final_dir = get_run_final_dir(run_id)
    reports_dir = final_dir / "reports"
    processed_dir = final_dir / "processed"

    artifact_paths = {
        "cleaned_dataset": processed_dir / "cleaned_dataset.csv",
        "X_train": processed_dir / "X_train.csv",
        "X_test": processed_dir / "X_test.csv",
        "y_train": processed_dir / "y_train.csv",
        "y_test": processed_dir / "y_test.csv",
        "preprocessor_config": processed_dir / "preprocessor_config.joblib",
        "shap_background": reports_dir / "shap_background.csv",
        "best_model": final_dir / "models" / "best_model.joblib"
    }
    for stage_name, filename in STAGE_REPORT_FILES.items():
        artifact_paths[f"report_{stage_name}"] = reports_dir / filename

    file_path = artifact_paths.get(artifact_name)
    if file_path is None or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact is not available for this run.")

    return FileResponse(path=file_path, filename=file_path.name)


@app.get("/runs/{run_id}/bundle.zip")
def download_run_bundle(run_id: str):
    final_dir = get_run_final_dir(run_id)
    zip_path = final_dir / "run_artifacts.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder_name in ("reports", "processed", "models"):
            folder = final_dir / folder_name
            if folder.exists():
                for path in folder.rglob("*"):
                    if path.is_file() and path != zip_path:
                        archive.write(path, path.relative_to(final_dir))

    return FileResponse(path=zip_path, filename=f"{run_id}_artifacts.zip", media_type="application/zip")


# -------------------------------------------------
# REPORTS API
# -------------------------------------------------

@app.get("/reports")
def list_reports():

    report_files = {

        "workflow_summary": (
            REPORT_DIR / "workflow_summary.json"
        ),

        "model_evaluation": (
            REPORT_DIR
            / "model_evaluation"
            / "evaluation_report.json"
        ),

        "shap_explanation": (
            REPORT_DIR
            / "shap_explainability"
            / "shap_report.json"
        )
    }

    available_reports = []

    for name, path in report_files.items():

        if path.exists():

            available_reports.append({

                "name": name,

                "filename": path.name,

                "download_url": f"/reports/download/{name}"
            })

    return {

        "total_reports": len(available_reports),

        "reports": available_reports
    }


@app.get("/reports/download/{report_name}")
def download_report(report_name: str):

    report_files = {

        "workflow_summary": (
            REPORT_DIR / "workflow_summary.json"
        ),

        "model_evaluation": (
            REPORT_DIR
            / "model_evaluation"
            / "evaluation_report.json"
        ),

        "shap_explanation": (
            REPORT_DIR
            / "shap_explainability"
            / "shap_report.json"
        )
    }

    if report_name not in report_files:

        raise HTTPException(
            status_code=404,
            detail="Report not found."
        )

    file_path = report_files[report_name]

    if not file_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Report file does not exist."
        )

    return FileResponse(
        path=file_path,
        filename=file_path.name,
        media_type="application/json"
    )


# -------------------------------------------------
# DATASET UPLOAD API
# -------------------------------------------------

@app.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...)
):

    original_name = Path(
        file.filename or ""
    ).name

    extension = Path(
        original_name
    ).suffix.lower()

    if not original_name or extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Only CSV, XLSX and XLS files are supported."
        )

    unique_name = (
        f"{uuid.uuid4().hex[:8]}_{original_name}"
    )

    file_path = UPLOAD_DIR / unique_name

    try:

        contents = await file.read()

        if not contents:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(contents) > MAX_UPLOAD_SIZE:

            raise HTTPException(
                status_code=413,
                detail="File size exceeds the 50 MB limit."
            )

        file_path.write_bytes(contents)

    finally:

        await file.close()

    return {

        "message": "Dataset uploaded successfully.",

        "filename": unique_name,

        "file_path": str(file_path),

        "file_size_bytes": len(contents),

        "extension": extension
    }



class DatasetCleaningRequest(BaseModel):
    keep_columns: list[str]
    missing_columns: list[str] = []
    missing_strategy: str = "keep"
    remove_duplicates: bool = True


def get_uploaded_dataset_path(filename: str) -> Path:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name:
        raise HTTPException(status_code=400, detail="Invalid dataset filename.")
    path = UPLOAD_DIR / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Uploaded dataset not found.")
    return path


def read_uploaded_dataframe(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read dataset: {exc}") from exc
    raise HTTPException(status_code=400, detail="Unsupported dataset format.")



@app.get("/datasets/{filename}/preview")
def preview_uploaded_dataset(filename: str):
    path = get_uploaded_dataset_path(filename)
    dataframe = read_uploaded_dataframe(path)

    # Get the first 100 rows for preview.
    preview_df = dataframe.head(100).copy()

    # Replace infinity values with NaN.
    preview_df = preview_df.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    # Convert DataFrame records into JSON-safe objects.
    # Pandas automatically serializes NaN as JSON null.
    preview = json.loads(
        preview_df.to_json(
            orient="records",
            date_format="iso"
        )
    )

    return {
        "filename": path.name,
        "columns": [
            str(column) for column in dataframe.columns
        ],
        "rows": preview,
        "total_rows": int(len(dataframe)),
        "total_columns": int(len(dataframe.columns)),
        "missing_values": int(
            dataframe.isna().sum().sum()
        ),
        "missing_by_column": {
            str(column): int(count)
            for column, count in dataframe.isna().sum().items()
        },
        "duplicate_rows": int(
            dataframe.duplicated().sum()
        )
    }


@app.post("/datasets/{filename}/clean")
def clean_uploaded_dataset(filename: str, request: DatasetCleaningRequest):
    path = get_uploaded_dataset_path(filename)
    dataframe = read_uploaded_dataframe(path)

    if not request.keep_columns:
        raise HTTPException(status_code=400, detail="Keep at least one column.")
    missing_columns = [column for column in request.keep_columns if column not in dataframe.columns]
    if missing_columns:
        raise HTTPException(status_code=400, detail=f"Unknown columns: {missing_columns}")
    if request.missing_strategy not in {"keep", "drop_rows", "mean", "median", "mode", "zero", "unknown"}:
        raise HTTPException(status_code=400, detail="Unsupported missing-value strategy.")

    original_rows = len(dataframe)
    original_columns = len(dataframe.columns)
    missing_values_before = int(dataframe.isna().sum().sum())
    original_duplicate_rows = int(dataframe.duplicated().sum())
    dataframe = dataframe.loc[:, request.keep_columns].copy()
    duplicates_removed = int(dataframe.duplicated().sum()) if request.remove_duplicates else 0
    if request.remove_duplicates:
        dataframe = dataframe.drop_duplicates()

    selected_missing = [column for column in request.missing_columns if column in dataframe.columns]
    if request.missing_strategy == "drop_rows":
        if selected_missing:
            dataframe = dataframe.dropna(subset=selected_missing)
    elif request.missing_strategy != "keep":
        for column in selected_missing:
            if not dataframe[column].isna().any():
                continue
            if request.missing_strategy == "mean":
                if pd.api.types.is_numeric_dtype(dataframe[column]):
                    dataframe[column] = dataframe[column].fillna(dataframe[column].mean())
            elif request.missing_strategy == "median":
                if pd.api.types.is_numeric_dtype(dataframe[column]):
                    dataframe[column] = dataframe[column].fillna(dataframe[column].median())
            elif request.missing_strategy == "mode":
                modes = dataframe[column].mode(dropna=True)
                if not modes.empty:
                    dataframe[column] = dataframe[column].fillna(modes.iloc[0])
            elif request.missing_strategy == "zero":
                dataframe[column] = dataframe[column].fillna(0)
            elif request.missing_strategy == "unknown":
                dataframe[column] = dataframe[column].fillna("Unknown")

    missing_values_after = int(dataframe.isna().sum().sum())
    missing_by_column_after = {
        str(column): int(count)
        for column, count in dataframe.isna().sum().items()
    }
    cleaned_filename = f"cleaned_{uuid.uuid4().hex[:8]}_{path.stem}.csv"
    cleaned_path = UPLOAD_DIR / cleaned_filename
    dataframe.to_csv(cleaned_path, index=False)
    return {
        "message": "Dataset cleaned successfully.",
        "cleaned_filename": cleaned_filename,
        "download_url": f"/datasets/{cleaned_filename}/download",
        "original_rows": int(original_rows),
        "cleaned_rows": int(len(dataframe)),
        "rows_removed": int(original_rows - len(dataframe)),
        "original_columns": int(original_columns),
        "cleaned_columns": int(len(dataframe.columns)),
        "columns_removed": int(original_columns - len(dataframe.columns)),
        "original_duplicate_rows": original_duplicate_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_before": missing_values_before,
        "missing_values_after": missing_values_after,
        "missing_values_resolved": max(0, missing_values_before - missing_values_after),
        "missing_by_column_after": missing_by_column_after,
    }


@app.get("/datasets/{filename}/download")
def download_cleaned_dataset(filename: str):
    path = get_uploaded_dataset_path(filename)
    if not path.name.startswith("cleaned_") or path.suffix.lower() != ".csv":
        raise HTTPException(status_code=404, detail="Cleaned dataset not found.")
    return FileResponse(path=path, filename=path.name, media_type="text/csv")

# -------------------------------------------------
# AUTOMATED ML WORKFLOW API
# -------------------------------------------------

@app.post("/run")
def run_automl(
    request: RunRequest,
    background_tasks: BackgroundTasks
):

    filename = Path(
        request.filename
    ).name

    if filename != request.filename:

        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    file_path = UPLOAD_DIR / filename

    if not file_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Uploaded dataset not found."
        )

    if not request.target_column.strip():

        raise HTTPException(
            status_code=400,
            detail="Target column cannot be empty."
        )

    # Generate ID before starting background execution.
    run_id = uuid.uuid4().hex[:8]

    # Create the run's initial progress file.
    progress = get_initial_progress(run_id)

    save_progress(
        run_id,
        progress
    )

    # Mark it running when the job is accepted.
    progress["status"] = "running"

    progress["started_at"] = time.time()

    save_progress(
        run_id,
        progress
    )

    # Schedule execution after the HTTP response is sent.
    background_tasks.add_task(
        execute_automl_workflow,
        run_id,
        str(file_path),
        request.target_column,
        request.user_objective
    )

    return {

        "message": "AutoML workflow started successfully.",

        "run_id": run_id,

        "status": "running",

        "progress_url": f"/progress/{run_id}"
    }


# -------------------------------------------------
# AI CHAT API
# -------------------------------------------------

@app.post("/chat")
def chat(request: ChatRequest):

    if not request.message.strip():

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    if not request.run_id:

        raise HTTPException(
            status_code=400,
            detail="Please select a completed experiment first."
        )

    run_id = request.run_id

    validate_run_id(run_id)

    summary_path = (
        PROJECT_ROOT
        / "experiments"
        / run_id
        / "final"
        / "reports"
        / "workflow_summary.json"
    )

    if not summary_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Experiment not found. Please select a valid run."
        )

    session_id = (
        request.session_id
        or str(uuid.uuid4())
    )

    session_key = (
        session_id,
        run_id
    )

    try:

        if session_key not in chat_sessions:

            chat_sessions[session_key] = AutoDataScientistChatbot(
                run_id=run_id
            )

        chatbot = chat_sessions[session_key]

        answer = chatbot.chat(
            request.message
        )

        return {

            "status": "success",

            "session_id": session_id,

            "run_id": run_id,

            "message": request.message,

            "response": answer
        }

    except Exception as exc:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Chat service error: {str(exc)}"
        ) from exc
