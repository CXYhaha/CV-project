# CV Project: Industrial Cap/Liner Missing Detection

GitHub repository: https://github.com/CXYhaha/CV-project

This submission is organized for the computer vision course project.

## Repository Layout

- `code/`: source code, configs, evaluation outputs, report-figure generation, and reproduction scripts.
- `demo/`: final demo videos required by the assignment.
- `data/`: original input videos, kept locally because they are large.
- `report/`: final Word report, kept locally for submission.

Only `code/` and `demo/` are intended to be uploaded to GitHub.

## Key Files

- `code/src/08_train_patchcore.py`: builds the PatchCore normal-feature memory bank.
- `code/src/09_test_patchcore.py`: computes nearest-neighbor anomaly scores on test ROIs.
- `code/src/12_patchcore_slot_threshold.py`: applies per-slot threshold calibration.
- `code/src/21_cap_focus_rule.py`: implements the cap-focused improvement method.
- `code/src/19_make_course_demo.py`: renders the required left-original/right-detection demo videos.
- `demo/A_demo_final.mp4`: final demo for video A.
- `demo/B_demo_final.mp4`: final demo for video B.
- `report/我的大作业03实验报告.docx`: final local report. The report text records the GitHub repository link.

## Reproduce

Run from the local project root:

```powershell
cd code
.\run_demo.ps1
```

Regenerate report figures and Word report locally:

```powershell
cd code
C:\Users\Lenovo\.conda\envs\image_process\python.exe src\22_make_report_figures.py
C:\Users\Lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe build_report.py
```
