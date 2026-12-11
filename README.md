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
macOS / Linux (Terminal):

Bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
Running the App
With your virtual environment activated in the folder containing the script, run:

Bash
streamlit run "Binary Segmentation for sm photobleaching traces.py"
(Quotes are recommended because the filename contains spaces.)

Typical Workflow
Upload files: In the left sidebar under 1. Upload Trace Files, select one or more .csv, .mat, or .bin.dat files and set the AOIFITS column index if needed.

Tune detection parameters: Under 3. Step Detection Parameters, configure pre-laser trimming (Start frame), Frame time (s), Allow 1-frame initial state, Threshold Mode (Raw Intensity or % of Initial Spot), Min Step SNR (default 1.5), Min Step Length (frames), and Drift Removal Window.

Review & manually refine edge cases:

Use Multi-Trace Grid to scan batches and mark traces to ignore on export.

Switch to Single Trace to inspect individual traces, add or remove interior changepoints (in trimmed-frame coordinates), or click Reset Trace to restore automatic segmentation.

Check the Active File Step Summary table below the plot to confirm backend state counts and manual_edit status.

Export results: Download the summary .csv or multi-sheet .xlsx workbook at the bottom of the page.

Cloud Deployment (Streamlit Community Cloud)
Push Binary Segmentation for sm photobleaching traces.py and requirements.txt to a GitHub repository (keep raw trace files out of Git).

Sign in to share.streamlit.io, click Create app, select your repository and branch, and set the main file path to Binary Segmentation for sm photobleaching traces.py.

Click Deploy to share the app via a browser link.


<ElicitationsGroup message="What would you like to do next?">
  <Elicitation label="Create matching requirements.txt" query="Create a requirements.txt file for Binary Segmentation for sm photobleaching traces.py."/>
  <Elicitation label="Add launch scripts for Windows & Mac" query="Create a Windows .bat launcher and macOS .sh launcher for Binary Segmentation for sm photobleaching traces.py."/>
</ElicitationsGroup>
