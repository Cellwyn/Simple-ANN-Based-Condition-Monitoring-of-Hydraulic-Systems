# Dataset Information & Notice

## 1. About the Uploaded Data (`Hydraulic_RawData.mat`)
The complete raw dataset has **NOT** been fully uploaded to this repository due to GitHub's file size limitations (some raw time-series sensor files are too large). 

However, **you do not need the original raw dataset to run this project.** 
The file `Hydraulic_RawData.mat` (included in this repository) contains all the necessary pre-processed data, extracted statistical features (Mean and Standard Deviation), and retained time-series signals (TS1-TS4, FS1-FS2) required to run **Step 2 to Step 9** (Model training, evaluation, and the MATLAB GUI Demo). 

## 2. Original Dataset Source
The data used in this project is based on the **Condition Monitoring of Hydraulic Systems** dataset. 

*   **Source**: UCI Machine Learning Repository / ZeMA (Center for Mechatronics and Automation Technology)
*   **Original Dataset Link**: [UCI Dataset - Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition%20monitoring%20of%20hydraulic%20systems)
*   **Donor**: ZeMA gGmbH

### Dataset Description (Brief)
The original dataset was collected from a real hydraulic test rig. It contains multi-sensor time-series data (Pressure, Flow, Temperature, Vibration, etc.) recorded over 2205 experimental cycles under various operating conditions. The target labels indicate the cooler condition: Healthy (100), Degraded (20), and Near Failure (3).

## 3. How to reproduce `Hydraulic_RawData.mat` (Optional)
If you wish to regenerate the `.mat` file from scratch:
1. Download the full original dataset from the UCI link provided above.
2. Extract the folder and place all `.txt` files in a local directory.
3. Run the `step1_datapreparation.m` script in MATLAB.
4. Select the dataset folder when prompted. The script will automatically extract features, retain necessary raw signals, and generate the lightweight `Hydraulic_RawData.mat` file.
