Run this in VS Code on your Mac — step by step
You only do steps 1–5 once. After that, step 6 is all you need.
1. Put the files in one folder
Make a folder called uber-cancellation (e.g. in Documents) and put in it:
analysis.py, requirements.txt, README.md, VSCODE_STEPS.md,
uber_cancellation_analysis.ipynb, and the dataset ncr_ride_bookings.csv.
Dataset: download from Kaggle —
https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard
(sign in, click Download, unzip, move ncr_ride_bookings.csv into the folder).
2. Open the folder in VS Code
VS Code → File → Open Folder… → choose uber-cancellation.
If VS Code asks about trusting the folder, click Trust.
3. Open the terminal inside VS Code
Terminal → New Terminal (or Ctrl + ` ). You should see a prompt
ending in uber-cancellation.
4. Create a virtual environment and install the libraries
Paste these one at a time, pressing Enter after each:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
After source ..., your prompt starts with (.venv) — that means it worked.
Installing takes a few minutes the first time. That is normal.
If python3 is not found, install Python from https://www.python.org/downloads/
  and repeat. (On a Mac, always type python3, not python.)
5. Tell VS Code which Python to use
Press Cmd + Shift + P, type Python: Select Interpreter, and choose
the one ending in .venv/bin/python. This makes the notebook use the
same libraries you just installed.
6. Run it
Either way works — pick one:
Option A — script (simplest): in the terminal, with (.venv) showing:
python analysis.py
Option B — notebook (step by step): open
uber_cancellation_analysis.ipynb, then run each cell top to bottom
with the ▷ button or Shift + Enter. Read the short note above each
cell before running it — that is your viva explanation.
7. Check your output
The terminal/notebook prints booking counts, cancellation rates,
  a baseline accuracy, and metrics for 3 models.
Six charts appear in the charts/ folder; numbers are saved in
  results.json.
Compare your metrics with the table in README.md. Small differences
  in the 3rd–4th decimal can happen with different library versions;
  the story (models only slightly beat guessing) should be the same.
If something breaks
ModuleNotFoundError: No module named 'pandas' → the venv is not
  active. Run source .venv/bin/activate, then try again.
FileNotFoundError: ncr_ride_bookings.csv → the CSV is not in this
  folder, or it has a different name (check for ncr_ride_bookings (1).csv).
Notebook kernel error → repeat step 5 and pick the .venv interpreter.
Uploading to GitHub yourself (when you are ready)
Upload: README.md, analysis.py, uber_cancellation_analysis.ipynb,
requirements.txt, VSCODE_STEPS.md, results.json, charts/.
Do not upload .venv/ or the CSV (link the Kaggle page instead).
Rename/replace the old extensionless project file so GitHub renders
the notebook properly.