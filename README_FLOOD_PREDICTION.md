# Flood Prediction using Random Forest and XGBoost

This script has been adapted from the Google Colab notebook to work in the Spiders environment.

## Overview

The script performs flood susceptibility analysis using machine learning models:
- **Random Forest Classifier**
- **Support Vector Machine (SVM)**
- **XGBoost Classifier** (optional)

It processes geospatial raster data, trains models, evaluates performance, and generates feature importance visualizations.

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements_flood.txt
```

Or install manually:

```bash
pip install numpy pandas matplotlib scikit-learn rasterio geopandas shapely xgboost shap
```

### 2. Prepare Your Data

Ensure your data directory contains the following raster files:
- `Elevation` - Digital Elevation Model
- `Slope` - Slope gradient
- `Curvature` - Surface curvature
- `Aspect` - Slope aspect/direction
- `Rainfall` - Precipitation data
- `LULC` - Land Use Land Cover (categorical)
- `SPI` - Stream Power Index
- `TWI` - Topographic Wetness Index
- `Road_Dis` - Distance to roads
- `Water_dis` - Distance to water bodies
- `Drainage_density` - Drainage network density
- `Soil` - Soil type (categorical)
- `Flood_history` - Target variable (flood occurrence)

**Note:** Raster files can be in any format supported by rasterio (GeoTIFF, etc.)

## Usage

### Basic Usage

```bash
python flood_prediction_rf_xgboost.py --data-path /path/to/your/raster/data
```

### Specify Output Directory

```bash
python flood_prediction_rf_xgboost.py \
    --data-path /path/to/your/raster/data \
    --output-dir ./my_flood_results
```

### Example with Sample Data

If your data is in `/vercel/sandbox/flood_data`:

```bash
python flood_prediction_rf_xgboost.py \
    --data-path /vercel/sandbox/flood_data \
    --output-dir /vercel/sandbox/flood_outputs
```

## Output Files

The script generates the following outputs in the specified output directory:

### Metrics and Evaluation
- `model_metrics.csv` - Performance metrics for all models (Accuracy, Precision, Recall, F1, ROC AUC, PR AUC)
- `roc_curve.png` - ROC curves comparing all models (binary classification only)
- `pr_curve.png` - Precision-Recall curves (binary classification only)

### Feature Importance
- `random_forest_feature_importance.png` - RF feature importance plot
- `random_forest_feature_importance.csv` - RF feature importance data
- `xgboost_feature_importance.png` - XGBoost feature importance plot (if available)
- `xgboost_feature_importance.csv` - XGBoost feature importance data (if available)

## Key Features

### Data Processing
- **Automatic Raster Alignment**: All rasters are automatically resampled to match the reference raster dimensions
- **Categorical Handling**: LULC and Soil layers use nearest-neighbor resampling to preserve categorical values
- **Missing Data Handling**: NaN values are automatically cleaned from the dataset

### Model Training
- **Random Forest**: 300 trees, max depth 20, balanced class weights
- **SVM**: RBF kernel with StandardScaler preprocessing
- **XGBoost**: Optimized for binary classification with scale_pos_weight adjustment

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC AUC and PR AUC
- Confusion Matrix (TN, FP, FN, TP)

## Differences from Colab Version

1. **No Google Drive**: Removed `drive.mount()` - uses local filesystem
2. **Non-interactive Backend**: Uses `matplotlib.use('Agg')` for server environments
3. **Command-line Interface**: Added argparse for flexible configuration
4. **Modular Structure**: Organized into functions for better maintainability
5. **Error Handling**: Graceful handling of missing optional dependencies (XGBoost, SHAP)

## Troubleshooting

### Missing Dependencies

If you get import errors, ensure all dependencies are installed:

```bash
pip install --upgrade -r requirements_flood.txt
```

### Raster File Not Found

Ensure your raster files are named exactly as expected (case-sensitive). The script looks for files without extensions, so both `Elevation.tif` and `Elevation` should work.

### Memory Issues

If you encounter memory errors with large rasters:
1. Consider downsampling your rasters before processing
2. Reduce the number of trees in Random Forest (`n_estimators`)
3. Process data in chunks (requires code modification)

### XGBoost Not Available

XGBoost is optional. The script will run without it, training only RF and SVM models.

## Customization

To modify model parameters, edit the `train_models()` function in the script:

```python
# Random Forest parameters
rf_params = dict(
    n_estimators=300,  # Number of trees
    max_depth=20,      # Maximum tree depth
    max_features='sqrt',
    min_samples_split=5,
    min_samples_leaf=1,
    class_weight='balanced'
)

# XGBoost parameters
xgb_params = dict(
    colsample_bytree=0.7,
    learning_rate=0.01,
    max_depth=3,
    n_estimators=100,
    subsample=0.8
)
```

## Performance Tips

1. **Use SSD storage** for faster raster I/O
2. **Ensure sufficient RAM** (at least 8GB recommended)
3. **Use GPU** for XGBoost if available (requires GPU-enabled XGBoost build)
4. **Parallel processing** is automatically enabled for Random Forest

## Citation

If you use this code in your research, please cite the original methodology and data sources appropriately.

## License

This script is provided as-is for research and educational purposes.

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Verify your data format and file names
3. Ensure all dependencies are correctly installed
4. Check that raster files are valid and readable by rasterio

## Version History

- **v1.0** (2024): Initial adaptation from Google Colab notebook to Spiders environment
