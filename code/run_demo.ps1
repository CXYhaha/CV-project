$ErrorActionPreference = "Stop"
$Python = "C:\Users\Lenovo\.conda\envs\image_process\python.exe"

& $Python src\21_cap_focus_rule.py `
  --configs configs\video_A.yaml configs\video_B.yaml

& $Python src\20_temporal_smooth_predictions.py `
  --input outputs\scores\A_demo_visual_predictions.csv `
  --output outputs\scores\A_demo_temporal_predictions.csv `
  --radius 2

& $Python src\20_temporal_smooth_predictions.py `
  --input outputs\scores\B_demo_visual_predictions.csv `
  --output outputs\scores\B_demo_temporal_predictions.csv `
  --radius 2

& $Python src\19_make_course_demo.py `
  --config configs\video_A.yaml `
  --predictions outputs\scores\A_demo_temporal_predictions.csv `
  --output outputs\demo\A_demo_final.mp4 `
  --seconds 15

& $Python src\19_make_course_demo.py `
  --config configs\video_B.yaml `
  --predictions outputs\scores\B_demo_temporal_predictions.csv `
  --output outputs\demo\B_demo_final.mp4 `
  --seconds 15

New-Item -ItemType Directory -Force ..\demo | Out-Null
Copy-Item -Force outputs\demo\A_demo_final.mp4 ..\demo\A_demo_final.mp4
Copy-Item -Force outputs\demo\B_demo_final.mp4 ..\demo\B_demo_final.mp4
