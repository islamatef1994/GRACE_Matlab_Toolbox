# Quick Start Guide - Flood Prediction

## 🚀 Three Steps to Run

### 1️⃣ Install Dependencies
```bash
cd /vercel/sandbox
python3 -m pip install --user -r requirements_flood.txt
```

### 2️⃣ Verify Setup
```bash
python3 test_flood_setup.py
```

### 3️⃣ Run Analysis
```bash
python3 flood_prediction_rf_xgboost.py --data-path /path/to/your/data
```

## 📁 Required Data Files

Your data directory must contain these raster files:
- Elevation
- Slope
- Curvature
- Aspect
- Rainfall
- LULC
- SPI
- TWI
- Road_Dis
- Water_dis
- Drainage_density
- Soil
- Flood_history (target)

## 📊 Output Files

Results will be saved in `./flood_outputs/` (or your specified directory):
- `model_metrics.csv` - Performance metrics
- `roc_curve.png` - ROC curves
- `pr_curve.png` - Precision-Recall curves
- `*_feature_importance.png` - Feature importance plots
- `*_feature_importance.csv` - Feature importance data

## 🔧 Common Commands

### Install specific package
```bash
python3 -m pip install --user package-name
```

### Run with custom output directory
```bash
python3 flood_prediction_rf_xgboost.py \
    --data-path /path/to/data \
    --output-dir /path/to/output
```

### Check Python version
```bash
python3 --version
```

### List installed packages
```bash
python3 -m pip list
```

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| Module not found | `python3 -m pip install --user module-name` |
| Permission denied | Add `--user` flag to pip install |
| File not found | Check data path and file names (case-sensitive) |
| Out of memory | Reduce raster resolution or n_estimators |

## 📚 Documentation

- **Full Documentation**: `README_FLOOD_PREDICTION.md`
- **Setup Guide**: `SETUP_INSTRUCTIONS.md`
- **Test Script**: `test_flood_setup.py`

## ✅ Success Indicators

You'll know it's working when you see:
```
============================================================
LOADING DATA
============================================================
Reference shape: (rows, cols)
Reading Elevation
Reading Slope
...
============================================================
TRAINING MODELS
============================================================
Training Random Forest...
Training SVM...
Training XGBoost...
============================================================
EVALUATING MODELS
============================================================
=== Model Metrics ===
...
============================================================
ANALYSIS COMPLETE
============================================================
```

## 🎯 Key Differences from Colab

| Colab | Spiders |
|-------|---------|
| Mount Google Drive | Use local filesystem |
| Run cells | Run single command |
| View plots inline | Plots saved as PNG |
| Manual download | All files in output dir |

## 💡 Pro Tips

1. **Test with small dataset first** to verify everything works
2. **Check disk space** before processing large rasters
3. **Use absolute paths** to avoid confusion
4. **Monitor memory usage** with `htop` or `top`
5. **Save output to different directory** to keep data organized

## 🆘 Need Help?

1. Run `python3 test_flood_setup.py` to check environment
2. Read `SETUP_INSTRUCTIONS.md` for detailed guidance
3. Check `README_FLOOD_PREDICTION.md` for full documentation
4. Verify your data files are correctly formatted

---

**Ready to go?** Just run:
```bash
python3 flood_prediction_rf_xgboost.py --data-path /your/data/path
```
