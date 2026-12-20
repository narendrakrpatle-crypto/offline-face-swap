# Offline Face Swap AI — Android APK Project (InsightFace + ONNX Runtime)

Ye **real offline AI face swap** Android project hai jo aapke PC wale `inswapper_128.onnx` aur `w600k_r50.onnx` models ko seedha phone ke CPU par chalata hai — **zero `INTERNET` permission** ke saath.

## Step 1: APK Banayein (GitHub Actions — Bina Android Studio ke)
1. GitHub par ek free repo banayein aur is ZIP ki saari files (including `.github` folder) upload/push karein.
2. **Actions** tab me **`Build Offline Face Swap AI APK`** complete hone par `OfflineFaceSwapAI-debug-apk` se `app-debug.apk` download karke phone me install karein.

## Step 2: PC par `emap.bin` (1 MB) Nikalein
Apne PC par jahan `inswapper_128.onnx` rakha hai, wahan ek baar ye command chalayein:
```bash
pip install onnx numpy
python extract_emap.py D:\AI_Models\inswapper_128.onnx
```
Isse `emap.bin` (1 MB) ban jayegi.

## Step 3: Phone me 3 Offline Files Import Karein
In 3 files ko phone storage me copy karein:
- `w600k_r50.onnx` (aapke `buffalo_l` folder se)
- `inswapper_128.onnx`
- `emap.bin` (Step 2 se bani hui)

App kholkar top-right **`Models`** button par tap karein aur teeno files ek baar import kar lein. Uske baad **Target Photo** + **Source Face** chunein aur **Swap Face (AI)** dabayein!
