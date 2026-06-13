# 工业装配件缺失检测网页演示

打开 `index.html` 即可演示。页面会读取 `demo_data.js`，在原始 `video_A.mp4` 和 `video_B.mp4` 上实时叠加 OK/NG/SKIP、异常分数和目标外接框。

如果浏览器限制本地视频播放，可以在项目根目录启动本地服务：

```powershell
D:\Users\1\Anaconda3\envs\cv1_py310\python.exe -m http.server 8000 --bind 127.0.0.1
```

然后访问：

```text
http://127.0.0.1:8000/web_demo/index.html
```

重新生成网页数据：

```powershell
D:\Users\1\Anaconda3\envs\cv1_py310\python.exe src\18_export_web_demo_data.py --configs configs\video_A.yaml configs\video_B.yaml --smooth-window 7
```
