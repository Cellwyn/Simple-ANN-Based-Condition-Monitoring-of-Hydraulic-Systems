clear;
clc;
close all;

%% 1. Load Prepared Dataset

dataFile = fullfile(pwd, 'Hydraulic_RawData.mat');

% If the file is not found in Current Folder, select it manually

if ~isfile(dataFile)

    [fileName, filePath] = uigetfile( ...
        '*.mat', 'Select Hydraulic_RawData.mat');

    if isequal(fileName, 0)
        error('Dataset file was not selected.');
    end

    dataFile = fullfile(filePath, fileName);

end

load(dataFile);

fprintf('\nDataset Loaded Successfully.\n');


%% 2. Extract Temperature Sensor Data

TS1 = sensorData.TS1;
TS2 = sensorData.TS2;
TS3 = sensorData.TS3;
TS4 = sensorData.TS4;

fprintf('\nTemperature Data Dimensions:\n');

fprintf('TS1: %d x %d\n', size(TS1));
fprintf('TS2: %d x %d\n', size(TS2));
fprintf('TS3: %d x %d\n', size(TS3));
fprintf('TS4: %d x %d\n', size(TS4));


%% 3. Extract Cooler Condition Labels

cooler = profile(:,1);

classValues = [100, 20, 3];

classNames = { ...
    'Healthy', ...
    'Degraded', ...
    'Near Failure'};

YAll = categorical( ...
    cooler, ...
    classValues, ...
    classNames);

% Count samples in each condition

healthy = sum(cooler == 100);

degraded = sum(cooler == 20);

nearFailure = sum(cooler == 3);

fprintf('\nCooler Condition Statistics:\n');

fprintf('Healthy: %d\n', healthy);

fprintf('Degraded: %d\n', degraded);

fprintf('Near Failure: %d\n', nearFailure);


%% 4. Plot Cooler Condition Distribution

figure;

bar([healthy, degraded, nearFailure]);

xticklabels(classNames);

ylabel('Number of Cycles');

title('Cooler Condition Distribution');

grid on;


%% 5. Select Stable Samples for Visualization

stable = profile(:,5) == 0;

idxHealthy = find(cooler == 100 & stable, 1);

idxDegraded = find(cooler == 20 & stable, 1);

idxFailure = find(cooler == 3 & stable, 1);

if isempty(idxHealthy) || ...
   isempty(idxDegraded) || ...
   isempty(idxFailure)

    error('Cannot find stable samples for all three conditions.');

end


%% 6. Plot Temperature Signals

t = (0:size(TS1,2)-1);

figure;

plot(t, TS1(idxHealthy,:), ...
    'g', 'LineWidth', 1.5);

hold on;

plot(t, TS1(idxDegraded,:), ...
    'Color', [0.9 0.6 0], ...
    'LineWidth', 1.5);

plot(t, TS1(idxFailure,:), ...
    'r', 'LineWidth', 1.5);

xlabel('Time (s)');

ylabel('Temperature (°C)');

title('Temperature Signals Under Different Cooler Conditions');

legend('Healthy', 'Degraded', 'Near Failure');

grid on;


%% 7. Feature Extraction - Temperature Sensors

% Preallocate feature matrix
% 2205 experimental cycles x 8 features

XAll = zeros(size(TS1,1), 8);

% TS1: Mean and Standard Deviation
XAll(:,1) = mean(TS1,2);
XAll(:,2) = std(TS1,0,2);

% TS2: Mean and Standard Deviation
XAll(:,3) = mean(TS2,2);
XAll(:,4) = std(TS2,0,2);

% TS3: Mean and Standard Deviation
XAll(:,5) = mean(TS3,2);
XAll(:,6) = std(TS3,0,2);

% TS4: Mean and Standard Deviation
XAll(:,7) = mean(TS4,2);
XAll(:,8) = std(TS4,0,2);


% Define feature names

featureNames = {
    'TS1_Mean'
    'TS1_Std'
    'TS2_Mean'
    'TS2_Std'
    'TS3_Mean'
    'TS3_Std'
    'TS4_Mean'
    'TS4_Std'
};


% Verify feature matrix

fprintf('\nFeature Matrix Dimensions:\n');

disp(size(XAll));

if size(XAll,1) ~= 2205 || size(XAll,2) ~= 8

    error('Temperature feature matrix dimensions are incorrect.');

end

fprintf('All 8 temperature features extracted successfully.\n');

%% 8. Select Stable Operating Cycles

stableRows = find(stable);

X = XAll(stable,:);

P = profile(stable,:);

Y = YAll(stable);

fprintf('\nStable Operating Cycles: %d\n', ...
    size(X,1));

fprintf('Unstable Operating Cycles: %d\n', ...
    sum(~stable));


%% 9. Split Dataset by Operating-Condition Groups

% Group samples with identical first four profile variables.
% Keep each group entirely in either training or testing data.

[conditions, ~, groupID] = unique( ...
    P(:,1:4), 'rows');

cv = cvpartition( ...
    categorical(conditions(:,1)), ...
    'HoldOut', 0.2);

testGroups = test(cv);

isTest = testGroups(groupID);

isTrain = ~isTest;

% Training dataset

XTrain = X(isTrain,:);

YTrain = Y(isTrain);

% Testing dataset

XTest = X(isTest,:);

YTest = Y(isTest);

% Convert stable-subset indices to original dataset row indices

trainRows = stableRows(isTrain);

testRows = stableRows(isTest);

fprintf('\nDataset Split Results:\n');

fprintf('Training Samples: %d\n', size(XTrain,1));

fprintf('Testing Samples: %d\n', size(XTest,1));


%% 10. Display Training and Testing Class Distribution

trainCounts = countcats(YTrain);

testCounts = countcats(YTest);

SplitStatistics = table( ...
    classNames', ...
    trainCounts, ...
    testCounts, ...
    'VariableNames', ...
    {'Condition','Training','Testing'});

disp('Training and Testing Distribution:');

disp(SplitStatistics);


%% 11. Train Baseline Neural Network

% Network architecture:
% Input: 8 Features
% Hidden Layer: 12 Neurons
% Output: 3 Classes

model = fitcnet( ...
    XTrain, ...
    YTrain, ...
    'LayerSizes', 12, ...
    'Standardize', true);

fprintf('\nNeural Network Training Completed.\n');


%% 12. Predict Testing Samples

YPred = predict(model, XTest);


%% 13. Calculate Classification Accuracy

accuracy = mean(YPred == YTest) * 100;

fprintf('\nBaseline ANN Test Accuracy: %.2f%%\n', ...
    accuracy);


%% 14. Plot Confusion Matrix

figure;

confusionchart(YTest, YPred);

title('Baseline ANN - Stable Condition Classification');


%% 15. Calculate Baseline Confusion Matrix

CStable = confusionmat(YTest, YPred);

disp('Baseline Confusion Matrix:');

disp(CStable);


%% 16. Calculate TS1 Mean Temperature

% This will be used later by the traditional
% temperature-based comparison method.

TS1Mean = mean(TS1,2);


%% 17. Save Baseline Model and Experimental Information

modelFile = fullfile(pwd, 'Baseline_ANN_Model.mat');

save(modelFile, ...
    'model', ...
    'accuracy', ...
    'featureNames', ...
    'classValues', ...
    'classNames', ...
    'XAll', ...
    'YAll', ...
    'TS1Mean', ...
    'stable', ...
    'stableRows', ...
    'trainRows', ...
    'testRows', ...
    'isTrain', ...
    'isTest', ...
    'XTrain', ...
    'YTrain', ...
    'XTest', ...
    'YTest', ...
    'YPred', ...
    'CStable', ...
    'profile', ...
    '-v7.3');


%% 18. Final Summary

fprintf('\n====================================\n');

fprintf('STEP 02 COMPLETED SUCCESSFULLY\n');

fprintf('====================================\n');

fprintf('Algorithm: MLP Neural Network\n');

fprintf('Input Features: %d\n', size(XTrain,2));

fprintf('Hidden Neurons: 12\n');

fprintf('Output Classes: 3\n');

fprintf('Stable Test Accuracy: %.2f%%\n', accuracy);

fprintf('\nModel Saved To:\n');

disp(modelFile);