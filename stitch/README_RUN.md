# SignLink AI — 啟動指南

## 環境需求

| 項目 | 版本 |
|------|------|
| Python | 3.11+ |
| PyQt6 | 6.11+ |
| 其他依賴 | torch, mediapipe, numpy |

所有依賴已安裝於 `.venv`。

## 快速啟動

```powershell
cd E:\TKU_ASL_test
.\.venv\Scripts\activate
python -m app.main          # 從 stitch/ 目錄
# 或
python stitch\app\main.py   # 從專案根目錄
```

## 啟動選項

| 模式 | 說明 |
|------|------|
| Deploy（預設） | 載入 `configs/s3_011_deploy_profile.json`，隱藏 debug 面板 |
| Debug | 載入 `configs/s3_011_debug_profile.json`，顯示所有開發者資訊 |

切換方式：設定頁「推論模式」下拉選單，或頂部導覽列「開發者模式」按鈕。

## 煙霧測試

```powershell
$env:QT_QPA_PLATFORM='offscreen'
python scripts\stitch_smoke_test.py
```

## 已知前置條件

- 模型檔案 `artifacts/core9_stage3/stage3_run_s3_011/best.pt` 必須存在
- MediaPipe hand/pose landmark 模型位於 `artifacts/mediapipe_models/`
- 測試影片位於 `test_video/`（如 `teacher_1.mp4`、`work_1.mp4`）
