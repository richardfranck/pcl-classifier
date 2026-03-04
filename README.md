# PCL Classifier Coursework

This repository contains the implementation and results for the PCL classification coursework.

## Key Remarks

The best performing model and the training files used to produce it are provided in the `BestModel` folder as required by the coursework instructions. The `PredictionFles` folder contains the the **dev.txt** and **test.txt** produced by the final model.

## Repository Structure

```
.
|-- BestModel
|   |-- data_loader.py
|   |-- model_training.ipynb
|   |-- model_epoch_4.pt (best model)
|
|-- PredictionFiles
|   |-- dev.txt
|   |-- test.txt
|
|-- data
|   |-- task_data
|   |-- test_data
|   
|-- src
|   |-- data_loader.py
|   |-- eda.ipynb
|   |-- hyperparameter_search.ipynb
|   |-- model_training.ipynb
|   |-- ablation_study.ipynb
|   |-- error_analysis.ipynb
|
|-- .gitattributes
|-- .gitignore
|-- requirements.txt
```

## Folder Description

### BestModel

Contains the best performing trained model and the files used to train it.
This includes:

* `model_epoch_4.pt` - the best final trained PyTorch model
* `model_training.ipynb` - notebook used to train the final model
* `data_loader.py` - utility script used during training

### PredictionFiles

Contains the prediction outputs produced by the final model:

* `dev.txt` - predictions on the development set
* `test.txt` - predictions on the test set

### src

Contains all scripts and notebooks used during the development and experimentation phase, including:

* exploratory data analysis
* hyperparameter search
* model training
* ablation studies
* error analysis

### data

Contains the dataset splits used for the coursework:

* training data
* development data
* test data

## Requirements

Install dependencies with:

```
pip install -r requirements.txt
```

