# Flood Prediction Script - Setup Instructions for Spiders Environment

## What Has Been Done

Your Google Colab notebook has been successfully converted to work in the Spiders environment. Here's what was created:

### Files Created

1. **`flood_prediction_rf_xgboost.py`** - Main Python script
   - Adapted from your Colab notebook
   - Removed Google Drive dependencies
   - Added command-line interface
   - Configured for server/non-interactive environment

2. **`requirements_flood.txt`** - Python dependencies
   - Lists all required packages
   - Includes optional packages (XGBoost, SHAP)

3. **`README_FLOOD_PREDICTION.md`** - Comprehensive documentation
   - Usage instructions
   - Input/output file descriptions
   - Troubleshooting guide
   - Customization options

4. **`test_flood_setup.py`** - Environment verification script
   - Tests if all packages are installed
   - Provides clear feedback on missing dependencies

## Key Changes from Colab Version

### Removed
- ✗ `from google.colab import drive` and `drive.mount()`
- ✗ Hardcoded Google Drive paths (`/content/drive/MyDrive/...`)
- ✗ Interactive plotting (replaced with file output)

### Added
- ✓ Command-line argument parsing (`--data-path`, `--output-dir`)
- ✓ Non-interactive matplotlib backend (`matplotlib.use('Agg')`)
- ✓ Modular function structure
- ✓ Comprehensive error handling
- ✓ Progress messages and logging

### Preserved
- ✓ All machine learning models (RF, SVM, XGBoost)
- ✓ Data preprocessing pipeline
- ✓ Raster alignment and resampling
- ✓ Model evaluation metrics
- ✓ Feature importance analysis
- ✓ ROC and PR curve generation

## Installation Steps

### Step 1: Install Python Dependencies

Since you're in the Spiders environment (Amazon Linux 2023), you'll need to install the required Python packages:

```bash
# Navigate to the project directory
cd /vercel/sandbox

# Install dependencies using pip
python3 -m pip install --user -r requirements_flood.txt
```

**Note:** The `--user` flag installs packages in your user directory, which doesn't require root access.

### Step 2: Verify Installation

Run the test script to verify all packages are installed:

```bash
python3 test_flood_setup.py
```

You should see:
```
✓ All required packages are installed!
```

### Step 3: Prepare Your Data

Ensure your raster data files are organized in a directory. The script expects these files:

**Required Files:**
- Elevation
- Slope
- Curvature
- Aspect
- Rainfall
- LULC (categorical)
- SPI
- TWI
- Road_Dis
- Water_dis
- Drainage_density
- Soil (categorical)
- Flood_history (target variable)

**File Format:** Any format supported by rasterio (GeoTIFF, etc.)

## Running the Script

### Basic Usage

```bash
python3 flood_prediction_rf_xgboost.py --data-path /path/to/your/raster/data
```

### With Custom Output Directory

```bash
python3 flood_prediction_rf_xgboost.py \
    --data-path /path/to/your/raster/data \
    --output-dir /path/to/output
```

### Example

If your data is in `/vercel/sandbox/flood_data`:

```bash
python3 flood_prediction_rf_xgboost.py \
    --data-path /vercel/sandbox/flood_data \
    --output-dir /vercel/sandbox/flood_results
```

## Expected Output

The script will create the following files in your output directory:

### Performance Metrics
- `model_metrics.csv` - Accuracy, Precision, Recall, F1, ROC AUC, PR AUC for all models
- `roc_curve.png` - ROC curves comparing models
- `pr_curve.png` - Precision-Recall curves

### Feature Importance
- `random_forest_feature_importance.png` - Visual plot
- `random_forest_feature_importance.csv` - Data table
- `xgboost_feature_importance.png` - Visual plot (if XGBoost installed)
- `xgboost_feature_importance.csv` - Data table (if XGBoost installed)

## Troubleshooting

### Issue: "No module named 'X'"

**Solution:** Install the missing package:
```bash
python3 -m pip install --user package-name
```

Or reinstall all requirements:
```bash
python3 -m pip install --user -r requirements_flood.txt
```

### Issue: "Permission denied" when installing packages

**Solution:** Use the `--user` flag:
```bash
python3 -m pip install --user -r requirements_flood.txt
```

### Issue: Raster file not found

**Solution:** 
1. Check file names are correct (case-sensitive)
2. Ensure files are in the specified data path
3. Verify files are readable by rasterio

### Issue: Out of memory

**Solution:**
1. Reduce raster resolution before processing
2. Decrease `n_estimators` in Random Forest
3. Process smaller geographic areas

### Issue: XGBoost not available

**Note:** XGBoost is optional. The script will work with just Random Forest and SVM if XGBoost is not installed.

To install XGBoost:
```bash
python3 -m pip install --user xgboost
```

## Performance Considerations

### Memory Usage
- Large rasters require significant RAM
- Recommended: 8GB+ RAM
- Consider downsampling very large datasets

### Processing Time
- Random Forest: ~5-15 minutes (depends on data size)
- SVM: ~10-30 minutes (slower than RF)
- XGBoost: ~5-10 minutes

### Optimization Tips
1. Use SSD storage for faster I/O
2. Ensure adequate RAM
3. Consider GPU-enabled XGBoost for large datasets
4. Process data in chunks for very large areas

## Differences in Workflow

### Colab Workflow
1. Mount Google Drive
2. Run cells sequentially
3. View plots inline
4. Manually download results

### Spiders Workflow
1. Prepare data directory
2. Run single command
3. Plots saved as PNG files
4. All results in output directory

## Next Steps

1. **Install dependencies** (see Step 1 above)
2. **Verify installation** with test script
3. **Prepare your data** in a directory
4. **Run the script** with your data path
5. **Review results** in the output directory

## Getting Help

If you encounter issues:

1. Check the `README_FLOOD_PREDICTION.md` for detailed documentation
2. Run `python3 test_flood_setup.py` to verify your environment
3. Ensure your data files are correctly named and formatted
4. Check that you have sufficient disk space and memory

## Additional Resources

- **Rasterio Documentation**: https://rasterio.readthedocs.io/
- **Scikit-learn Documentation**: https://scikit-learn.org/
- **XGBoost Documentation**: https://xgboost.readthedocs.io/

## Summary

Your flood prediction code is now ready to run in the Spiders environment! The main differences are:

- ✓ No Google Drive needed
- ✓ Command-line interface instead of notebook cells
- ✓ All outputs saved to files
- ✓ Can be automated and scheduled
- ✓ Works on any Linux server

Simply install the dependencies and run the script with your data path!
