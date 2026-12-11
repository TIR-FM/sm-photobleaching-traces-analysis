# Single-Molecule Photobleaching Step & AOIFITS Trace Explorer

An interactive Streamlit dashboard for step detection, manual changepoint editing, dwell-time calculation, and batch export of single-molecule photobleaching traces.

**Main script:** `Binary Segmentation for sm photobleaching traces.py`

---

## Features

* **Multi-format trace loading:** Supports `.csv`, `.mat`, and MATLAB-header `.bin.dat` files (extracting `aoifits.data` with configurable 0-based intensity column, defaulting to column `7` / 8th column `integrated_aoi`).
* **Binary-segmentation step detection:** Uses MAD-based frame-to-frame noise estimation, optional pre-laser frame trimming, raw-intensity or `% of Initial Spot` thresholds, `Min Step SNR` gating (default `1.5` to catch fast laser-onset bleaching and 1-frame initial states), and downward-step consolidation (`consolidate_step_states`).
* **Interactive navigation & inspection:** Switch between **Multi-Trace Grid** and **Single Trace** modes, group traces by file/page, step through traces with **◀ Prev Trace** / **Next Trace ▶** or the trace slider, and inspect finer x-axis tick/grid divisions with visible horizontal bars for 1-frame states.
* **Manual changepoint overrides & trace exclusion:** Add, remove, or reset individual changepoints in **Single Trace** mode (persisted in `custom_cps_map`), clear all manual edits from the sidebar, and flag traces to ignore on export.
* **Batch CSV & Excel export:** Export multi-file results as `.csv` or a multi-sheet `.xlsx` workbook (`File_Summary`, `All_Traces`, `All_Dwells`), including flags for manual edits and ignored traces.

---

## Installation & Setup

### 1. Prerequisites
* Python `3.10+` recommended.
* Place `Binary Segmentation for sm photobleaching traces.py` and `requirements.txt` in your project folder.

### 2. Create a Virtual Environment & Install Packages

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
