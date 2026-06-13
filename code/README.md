# Industrial Cap/Liner Missing Detection

GitHub repository: https://github.com/CXYhaha/CV-project

This folder contains the implementation for the computer vision course project. The task is to detect cap/liner missing defects in two industrial videos. The main deep method is PatchCore: normal training ROIs are used to build a feature memory bank, and each test ROI is scored by nearest-neighbor distance to the normal feature bank.

## Methods

- **Preprocessing**
  - Parse the source videos.
  - Sample key frames with a fixed stride.
  - Crop fixed left/middle/right ROI regions.
  - Filter invalid or blurry ROI crops.

- **Core deep method: PatchCore**
  - `src/08_train_patchcore.py`: extracts patch features from normal ROI crops and builds the normal memory bank.
  - `src/09_test_patchcore.py`: computes nearest-neighbor anomaly scores.
  - `src/12_patchcore_slot_threshold.py`: calibrates thresholds separately for left/middle/right workstations.

- **Comparison and improvement**
  - `src/07_baseline_color.py`: color/edge rule baseline.
  - `src/10_train_deep_texture_memory.py` and `src/11_test_deep_texture_memory.py`: deep texture memory comparison.
  - `src/21_cap_focus_rule.py`: cap-focused local feature rule. It focuses on the disk/cap area instead of the full bottle ROI.
  - `src/20_temporal_smooth_predictions.py`: short-window smoothing for demo stability.

## Results Summary

| Video | Method | Accuracy | Precision(NG) | Recall(NG) | F1(NG) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Cap-focused rule | 0.927 | 0.920 | 0.968 | 0.943 |
| B | Cap-focused rule | 0.914 | 0.683 | 0.911 | 0.781 |

PatchCore and comparison outputs are stored in `outputs/scores/`.

## Demo Videos

The final videos are stored in the repository-level `demo/` folder:

- `demo/A_demo_final.mp4`
- `demo/B_demo_final.mp4`

Each video follows the assignment format: left side is the original video, right side is the processed result with ROI boxes, OK/NG/SKIP labels, and dynamic confidence values.

## Run

The original videos are expected at:

- `../data/video_A.mp4`
- `../data/video_B.mp4`

Run the final demo pipeline:

```powershell
.\run_demo.ps1
```

Generate report figures:

```powershell
C:\Users\Lenovo\.conda\envs\image_process\python.exe src\22_make_report_figures.py
```

Generate the Word report locally:

```powershell
C:\Users\Lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe build_report.py
```

## Notes

- The GitHub repository intentionally contains `code/` and `demo/`.
- The large original videos are kept in local `data/` and are not uploaded.
- The Word report is kept in local `report/` for course submission.
