clear;
clc;
close all;

%% 1. Select Dataset Folder

dataPath = uigetdir(pwd, 'Select UCI Dataset Folder');

if isequal(dataPath, 0)

    error('Dataset folder was not selected.');

end

fprintf('Dataset Folder:\n%s\n', dataPath);


%% 2. Define Physical Sensor Channels

% Temperature, flow, pressure, power and vibration

sensorNames = { ...
    'TS1','TS2','TS3','TS4', ...
    'FS1','FS2', ...
    'PS1','PS2','PS3','PS4','PS5','PS6', ...
    'EPS1', ...
    'VS1'};

quantities = { ...
    'Temperature','Temperature', ...
    'Temperature','Temperature', ...
    'Volume Flow','Volume Flow', ...
    'Pressure','Pressure','Pressure', ...
    'Pressure','Pressure','Pressure', ...
    'Motor Power', ...
    'Vibration'};

units = { ...
    'degC','degC','degC','degC', ...
    'L/min','L/min', ...
    'bar','bar','bar','bar','bar','bar', ...
    'W', ...
    'mm/s'};

samplingRateHz = [ ...
    1,1,1,1, ...
    10,10, ...
    100,100,100,100,100,100, ...
    100, ...
    1];

cycleDuration = 60;

expectedCycles = 2205;

expectedColumns = samplingRateHz * cycleDuration;


%% 3. Define Raw Data Required for Demo

% Only temperature and flow signals are retained
% as complete raw time-series data.

keepRawSensors = { ...
    'TS1','TS2','TS3','TS4', ...
    'FS1','FS2'};

keepRaw = ismember(sensorNames, keepRawSensors);


%% 4. Create Sensor Information Table

sensorInfo = table( ...
    sensorNames', ...
    quantities', ...
    units', ...
    samplingRateHz', ...
    expectedColumns', ...
    keepRaw', ...
    'VariableNames', { ...
    'Sensor', ...
    'Quantity', ...
    'Unit', ...
    'SamplingRate_Hz', ...
    'ExpectedColumns', ...
    'RawDataSaved'});

disp('Sensor Information:');

disp(sensorInfo);


%% 5. Read Profile File

profileFile = fullfile(dataPath, 'profile.txt');

if ~isfile(profileFile)

    error('profile.txt was not found.');

end

profile = readmatrix(profileFile);

fprintf('\nProfile Data Size:\n');

disp(size(profile));

% Check profile dimensions

if ~isequal(size(profile), [expectedCycles, 5])

    error('Incorrect profile dimensions.');

end

% Check missing or invalid values

if any(~isfinite(profile(:)))

    error('Profile contains invalid values.');

end

fprintf('Profile validation passed.\n');


%% 6. Initialize Data Storage

% Store complete temperature and flow signals

sensorData = struct();

% Each physical sensor provides two features:
% Mean and Standard Deviation

numberOfSensors = numel(sensorNames);

numberOfFeatures = numberOfSensors * 2;

allFeatures = zeros(expectedCycles, numberOfFeatures);

allFeatureNames = cell(1, numberOfFeatures);


%% 7. Read Sensor Data and Extract Features

for k = 1:numberOfSensors

    sensorName = sensorNames{k};

    filePath = fullfile(dataPath, ...
        [sensorName '.txt']);

    fprintf('\nLoading %s...\n', sensorName);


    % Check whether the file exists

    if ~isfile(filePath)

        error('%s.txt was not found.', sensorName);

    end


    % Read one sensor at a time

    A = readmatrix(filePath);

    fprintf('Raw Data Size: %d x %d\n', ...
        size(A,1), size(A,2));


    % Check data dimensions

    if size(A,1) ~= expectedCycles || ...
       size(A,2) ~= expectedColumns(k)

        error('%s has incorrect data dimensions.', ...
            sensorName);

    end


    % Check missing or invalid values

    if any(~isfinite(A(:)))

        error('%s contains NaN or Inf values.', ...
            sensorName);

    end


    % Extract statistical features

    sensorMean = mean(A,2);

    sensorStd = std(A,0,2);


    % Store extracted features

    allFeatures(:,2*k-1) = sensorMean;

    allFeatures(:,2*k) = sensorStd;


    % Record feature names

    allFeatureNames{2*k-1} = ...
        [sensorName '_Mean'];

    allFeatureNames{2*k} = ...
        [sensorName '_Std'];


    % Determine whether to retain complete raw data

    if keepRaw(k)

        sensorData.(sensorName) = A;

        fprintf('Raw data retained for Demo.\n');

    else

        fprintf('Only statistical features retained.\n');

    end


    % Release temporary raw matrix

    clear A sensorMean sensorStd;

end


%% 8. Check Extracted Feature Matrix

fprintf('\nFeature Matrix Dimensions:\n');

disp(size(allFeatures));

if any(~isfinite(allFeatures(:)))

    error('Feature matrix contains invalid values.');

end

FeatureTable = array2table( ...
    allFeatures, ...
    'VariableNames', allFeatureNames);

disp('First five rows of extracted features:');

disp(FeatureTable(1:5,:));


%% 9. Data Validation Summary

fprintf('\n====================================\n');

fprintf('DATA PREPARATION SUMMARY\n');

fprintf('====================================\n');

fprintf('Total Experimental Cycles: %d\n', ...
    expectedCycles);

fprintf('Physical Sensor Channels: %d\n', ...
    numberOfSensors);

fprintf('Retained Raw Sensor Channels: %d\n', ...
    sum(keepRaw));

fprintf('Extracted Statistical Features: %d\n', ...
    numberOfFeatures);

fprintf('Feature Matrix: %d x %d\n', ...
    size(allFeatures,1), ...
    size(allFeatures,2));

fprintf('All data validation checks passed.\n');


%% 10. Save Lightweight Dataset

outputFile = fullfile(pwd, ...
    'Hydraulic_RawData.mat');

save(outputFile, ...
    'sensorData', ...
    'sensorInfo', ...
    'profile', ...
    'allFeatures', ...
    'allFeatureNames', ...
    'dataPath', ...
    'cycleDuration', ...
    'expectedCycles', ...
    '-v7');


%% 11. Check Saved File Size

fileInfo = dir(outputFile);

fileSizeMB = fileInfo.bytes / 1e6;

fprintf('\nDataset Saved Successfully:\n');

disp(outputFile);

fprintf('Actual MAT File Size: %.2f MB\n', ...
    fileSizeMB);

whos('-file', outputFile);


%% 12. Final Summary

fprintf('\n====================================\n');

fprintf('STEP 01 COMPLETED SUCCESSFULLY\n');

fprintf('====================================\n');