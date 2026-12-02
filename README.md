# Thermal Episode of Heatwave

A Deep Learning-Based Climate Forecasting System with Incremental Learning

## Overview

Thermal Episode is a deep learning-based climate forecasting project designed to predict maximum temperature (Tmax) and heatwave probability across India at a spatial grid level.

The system uses historical climate data, spatio-temporal deep learning, climatological information, and continual learning techniques to generate forecasts for the next seven days.

Unlike conventional temperature prediction systems that focus only on numerical temperature estimation, Thermal Episode combines temperature forecasting with heatwave probability prediction to provide a more comprehensive understanding of upcoming thermal conditions.

The project is developed as an engineering major project, with an emphasis on climate data processing, deep learning, incremental model adaptation, and grid-level forecasting.

## Key Features

- **7-Day Forecasting:** Generates temperature and heatwave probability predictions for the next seven days.
- **Grid-Level Predictions:** Produces forecasts for individual spatial grid cells across India.
- **Multi-Task Learning:** Predicts maximum temperature and heatwave probability using a shared deep learning architecture.
- **Spatio-Temporal Learning:** Learns spatial relationships and temporal patterns from historical climate sequences.
- **Continual Learning:** Updates the model incrementally using newer climate data while attempting to preserve previously learned knowledge.
- **Elastic Weight Consolidation (EWC):** Helps reduce catastrophic forgetting during incremental training.
- **Balanced Replay:** Reuses selected historical samples during incremental learning to preserve knowledge of earlier climate conditions.
- **Climatological Context:** Incorporates historical climate information to support temperature and heatwave prediction.
- **Regional Analysis:** Supports spatially resolved forecasting using grid coordinates and regional metadata.

## Project Objectives

1. Develop a deep learning model capable of forecasting maximum temperature across India.
2. Estimate the probability of heatwave occurrence for each grid cell.
3. Generate multi-step forecasts for a seven-day prediction horizon.
4. Learn spatio-temporal relationships from historical climate observations.
5. Implement incremental learning to adapt the model to newly available climate data.
6. Reduce catastrophic forgetting through EWC and balanced replay.
7. Build a foundation for future climate forecasting applications, visualization, and regional risk analysis.

## System Architecture

The system follows a modular forecasting pipeline:

```text
Historical Climate Data
          |
          v
Data Preprocessing
          |
          v
Climatological Feature Preparation
          |
          v
Spatio-Temporal Sequence Construction
          |
          v
ConvLSTM-Based Deep Learning Model
          |
          v
Multi-Task Prediction
          |
          +----------------------+
          |                      |
          v                      v
  Tmax Forecasting       Heatwave Probability
          |                      |
          +----------+-----------+
                     |
                     v
          7-Day Forecast Output
                     |
                     v
         Regional Forecast Analysis
```

The model processes historical climate sequences and generates temperature and heatwave probability predictions for each forecast lead day.

## Dataset and Input Features

The project uses historical climate data spanning multiple decades, with the previously developed dataset covering the period from 1951 to 2025.

The data is organized spatially into a grid-based representation of India.

### Spatial Representation

- Grid dimensions: 31 × 31
- Spatial features: Latitude and longitude
- Regional metadata: Region ID and region name
- Prediction unit: Individual grid cell

### Temporal Representation

The model uses a sequence length of 45 days.

This means the model processes the preceding 45 days of climate information to learn temporal patterns before generating forecasts.

### Input Features

The model incorporates climate-related information, including:

- Maximum temperature (Tmax)
- Minimum temperature (Tmin)
- Additional dynamic climate features
- Climatological information
- Historical thermal patterns
- Temporal and seasonal features
- Spatial and regional information

The exact feature composition depends on the preprocessing configuration used during training.

## Deep Learning Model

The forecasting model uses a ConvLSTM-based spatio-temporal architecture.

ConvLSTM combines convolutional operations with recurrent sequence modeling, allowing the model to learn both spatial relationships between neighboring grid cells and temporal dependencies across consecutive days.

### Model Inputs

The model receives historical climate sequences along with associated spatial, temporal, and climatological features.

### Model Outputs

The model produces two primary outputs:

1. **Maximum Temperature Forecast:** Predicted Tmax for each grid cell and forecast lead day.
2. **Heatwave Probability:** Estimated probability of heatwave occurrence for each grid cell and forecast lead day.

The multi-task architecture allows the model to learn shared climate representations while supporting two related forecasting objectives.

## Heatwave Detection

Heatwave prediction is performed using a classification output that estimates the probability of heatwave conditions.

The project uses climatological information and heatwave labels prepared using the selected heatwave definition.

The probability output can be interpreted as the model's estimated likelihood of heatwave occurrence for a particular grid cell and forecast day.

A configurable probability threshold can be applied to convert probability predictions into binary heatwave classifications.

For example:

```python
GRID_PROB_THRESH = 0.50
```

A predicted probability greater than or equal to the configured threshold is classified as a heatwave prediction.

The threshold is configurable and should be validated against appropriate observations before operational use.

## Incremental Learning and Continual Adaptation

A major component of Thermal Episode is its incremental learning framework.

Instead of relying exclusively on a single training stage, the model can be updated sequentially as newer climate data becomes available.

The objective is to adapt the forecasting model to evolving climate patterns while preserving useful knowledge learned from historical data.

### Incremental Learning Workflow

```text
Historical Climate Data
          |
          v
      Base Training
          |
          v
     Initial Model
          |
          v
   New Climate Data
          |
          v
 Incremental Training
          |
          +-------------------+
          |                   |
          v                   v
   EWC Regularization    Balanced Replay
          |                   |
          +---------+---------+
                    |
                    v
           Updated Model
                    |
                    v
        7-Day Forecasting
```

### Elastic Weight Consolidation (EWC)

EWC is a continual learning technique that helps reduce catastrophic forgetting.

It identifies model parameters that are important for previously learned knowledge and penalizes excessive changes to those parameters during incremental training.

The objective is to allow the model to learn from new climate observations while retaining useful information from earlier training stages.

### Balanced Replay

Balanced replay incorporates selected historical training samples alongside newly available data.

This helps the model retain knowledge of earlier climate conditions and reduces the risk of becoming overly specialized in recent observations.

The replay strategy can also account for the distribution of heatwave and non-heatwave samples.

### Why Incremental Learning Matters

Climate patterns evolve over time. A model trained exclusively on historical observations may not adequately adapt to changing temperature distributions.

Incremental learning provides a framework for incorporating new climate information without requiring complete retraining from scratch after every update.

However, continual learning does not automatically guarantee improved forecasting accuracy. Its effectiveness must be evaluated against appropriate baseline models.

## Forecast Generation

The system generates forecasts for the next seven days.

For each forecast issue date, the model produces predictions for the corresponding target dates and forecast lead times.

The output contains information such as:

| Field | Description |
|---|---|
| issue_date | Date on which the forecast is generated |
| date | Target forecast date |
| lead | Forecast lead day, from 1 to 7 |
| lat | Latitude of the grid cell |
| lon | Longitude of the grid cell |
| region_id | Identifier of the spatial region |
| region_name | Name associated with the region |
| tmax_pred | Predicted maximum temperature |
| heatwave_probability | Estimated heatwave probability |

Additional fields such as observed temperature, observed heatwave labels, and prediction errors can be included when verification data is available.

## Technologies Used

The project is based on the following technologies:

- Python
- TensorFlow / Keras
- ConvLSTM
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Kaggle Notebooks

Additional libraries may be used depending on the data preprocessing, evaluation, and deployment pipeline.


## Evaluation

Forecast performance should be evaluated using appropriate metrics for both prediction tasks.

### Temperature Forecasting

Recommended evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Bias Error (MBE)

### Heatwave Classification

Recommended evaluation metrics:

- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall AUC
- Confusion Matrix

Heatwave evaluation should account for class imbalance and should be reported across different forecast lead times.

For a meaningful assessment, results should be compared against suitable baselines, such as climatology, persistence, or other established forecasting approaches.

## Current Scope

The current system focuses on producing two main outputs:

1. Grid-level maximum temperature predictions.
2. Grid-level heatwave probability predictions.

Both outputs are generated for a seven-day forecasting horizon.

The primary technical focus is the development of the spatio-temporal forecasting model and its incremental learning framework.

## Future Scope

Potential extensions include:

- Interactive India heatwave maps
- Region-wise forecast visualization
- Historical versus predicted temperature comparison
- Heatwave severity classification
- Automated regional alerts
- Forecast confidence estimation
- Model performance dashboards
- API-based forecast access
- Integration with a frontend application
- Additional post-processing and forecast calibration
- Evaluation against operational weather forecasts

These are potential future extensions and are not claimed as implemented features.

## Limitations

- Forecast accuracy depends on the quality and representativeness of the training data.
- Heatwave probability estimates require calibration and validation.
- Incremental learning may introduce forgetting or bias if not carefully evaluated.
- A seven-day forecast horizon introduces uncertainty that generally increases with lead time.
- Grid-level predictions do not necessarily represent conditions at every location within a grid cell.
- Operational use requires rigorous validation against independent observations and established forecasting systems.

## Academic Significance

Thermal Episode combines climate data processing, spatio-temporal deep learning, multi-task forecasting, and continual learning within a single climate forecasting framework.

The project explores how deep learning can be applied to temperature prediction and heatwave probability estimation while adapting to newly available climate observations.

Its primary contribution is the integration of grid-level seven-day forecasting with an incremental learning strategy designed for evolving climate data.

## Author

Developed as an engineering major project.

**Project Name:** Thermal Episode of Heatwave
**Domain:** Climate Forecasting, Deep Learning, and Continual Learning  
**Primary Outputs:** Maximum Temperature Forecast and Heatwave Probability  
**Forecast Horizon:** 7 Days

## Disclaimer

Thermal Episode is an academic and research-oriented forecasting project. Its predictions should not be treated as official weather warnings or as a replacement for forecasts issued by authorized meteorological agencies.

For official heatwave warnings and public safety information, consult the relevant meteorological authorities.

## Acknowledgements

This project builds upon established research in spatio-temporal deep learning, climate forecasting, and continual learning.

The implementation and evaluation of the system are intended to contribute to the exploration of data-driven heatwave forecasting approaches.
