clear;
clc;
close all;

%% 1. Load Required Files

dataFile = fullfile(pwd, 'Hydraulic_RawData.mat');

modelFile = fullfile(pwd, 'Baseline_ANN_Model.mat');

if ~isfile(dataFile)

    error('Hydraulic_RawData.mat not found.');

end

if ~isfile(modelFile)

    error('Baseline_ANN_Model.mat not found.');

end

% Load data into separate structures
% This prevents variable name conflicts.

D = load(dataFile, ...
    'allFeatures', ...
    'allFeatureNames', ...
    'profile');

B = load(modelFile, ...
    'model', ...
    'trainRows', ...
    'testRows', ...
    'XTrain', ...
    'XTest', ...
    'YTrain', ...
    'YTest', ...
    'classValues', ...
    'classNames');

fprintf('\nDataset and Baseline Model Loaded.\n');


%% 2. Validate Dataset and Model

if size(D.allFeatures,2) ~= 28

    error('Expected 28 statistical features.');

end

if size(D.profile,1) ~= size(D.allFeatures,1)

    error('Profile and feature dimensions do not match.');

end

if size(D.profile,1) ~= 2205

    error('Unexpected number of experimental cycles.');

end

if size(B.XTrain,2) ~= 8 || size(B.XTest,2) ~= 8

    error('Baseline model must use 8 input features.');

end

fprintf('\nData Validation Passed.\n');


%% 3. Define Input Features

% Feature arrangement:
%
% Columns 1-8: Temperature
% Columns 9-12: Flow
% Columns 13-24: Pressure
% Columns 25-26: Motor Power
% Columns 27-28: Vibration

XTemperature = D.allFeatures(:,1:8);

XTempFlow = D.allFeatures(:,1:12);

featureNames = D.allFeatureNames(1:12);

fprintf('\nTemperature Features: %d\n', ...
    size(XTemperature,2));

fprintf('Temperature + Flow Features: %d\n', ...
    size(XTempFlow,2));


%% 4. Reconstruct Condition Labels

profile = D.profile;

YAll = categorical( ...
    profile(:,1), ...
    B.classValues, ...
    B.classNames);

classNames = B.classNames;

stable = profile(:,5) == 0;

unstable = profile(:,5) == 1;


%% 5. Load Original Training and Testing Indices

% These indices are generated in Step02.
% Both models must use exactly the same samples.

trainRows = B.trainRows(:);

testRows = B.testRows(:);

if any(trainRows < 1) || ...
   any(trainRows > size(profile,1)) || ...
   any(testRows < 1) || ...
   any(testRows > size(profile,1))

    error('Invalid training or testing indices.');

end

if ~isempty(intersect(trainRows,testRows))

    error('Training and testing samples overlap.');

end

if ~all(stable(trainRows)) || ~all(stable(testRows))

    error('Training and testing sets must contain stable samples.');

end

fprintf('\nDataset Split Verification:\n');

fprintf('Training Samples: %d\n', length(trainRows));

fprintf('Testing Samples: %d\n', length(testRows));

fprintf('Unstable Samples: %d\n', sum(unstable));


%% 6. Verify Baseline Dataset Compatibility

% Check whether the new lightweight dataset
% contains exactly the same temperature features
% used by the original baseline model.

XCheckTrain = XTemperature(trainRows,:);

XCheckTest = XTemperature(testRows,:);

if ~isequal(size(XCheckTrain),size(B.XTrain)) || ...
   max(abs(XCheckTrain(:)-B.XTrain(:))) > 1e-10

    error(['Temperature training features do not match ', ...
        'the saved baseline model.']);

end

if ~isequal(size(XCheckTest),size(B.XTest)) || ...
   max(abs(XCheckTest(:)-B.XTest(:))) > 1e-10

    error(['Temperature testing features do not match ', ...
        'the saved baseline model.']);

end

fprintf('Baseline feature compatibility verified.\n');


%% 7. Train Temperature + Flow ANN

XFlowTrain = XTempFlow(trainRows,:);

YFlowTrain = YAll(trainRows);

% Same hidden layer size as baseline model.

rng(42);

modelTempFlow = fitcnet( ...
    XFlowTrain, ...
    YFlowTrain, ...
    'LayerSizes',12, ...
    'Standardize',true);

fprintf('\nTemperature + Flow ANN Training Completed.\n');


%% 8. Stable Condition Testing

% Model 1: Temperature

YPredBaseStable = predict( ...
    B.model, XTemperature(testRows,:));


% Model 2: Temperature + Flow

YPredFlowStable = predict( ...
    modelTempFlow, XTempFlow(testRows,:));


YStableTest = YAll(testRows);


%% 9. Evaluate Stable Condition Performance

[accBaseStable, f1BaseStable, ...
    CBaseStable, metricsBaseStable] = ...
    evaluateModel(YStableTest, ...
    YPredBaseStable, classNames);


[accFlowStable, f1FlowStable, ...
    CFlowStable, metricsFlowStable] = ...
    evaluateModel(YStableTest, ...
    YPredFlowStable, classNames);


fprintf('\nSTABLE CONDITION RESULTS\n');

fprintf('Temperature ANN Accuracy: %.2f%%\n', ...
    accBaseStable);

fprintf('Temperature + Flow Accuracy: %.2f%%\n', ...
    accFlowStable);


%% 10. Unstable Condition Testing

unstableRows = find(unstable);

YUnstable = YAll(unstableRows);


% Model 1

YPredBaseUnstable = predict( ...
    B.model, XTemperature(unstableRows,:));


% Model 2

YPredFlowUnstable = predict( ...
    modelTempFlow, XTempFlow(unstableRows,:));


%% 11. Evaluate Unstable Condition Performance

[accBaseUnstable, f1BaseUnstable, ...
    CBaseUnstable, metricsBaseUnstable] = ...
    evaluateModel(YUnstable, ...
    YPredBaseUnstable, classNames);


[accFlowUnstable, f1FlowUnstable, ...
    CFlowUnstable, metricsFlowUnstable] = ...
    evaluateModel(YUnstable, ...
    YPredFlowUnstable, classNames);


fprintf('\n====================================\n');

fprintf('UNSTABLE CONDITION RESULTS\n');

fprintf('====================================\n');

fprintf('Temperature ANN Accuracy: %.2f%%\n', ...
    accBaseUnstable);

fprintf('Temperature + Flow Accuracy: %.2f%%\n', ...
    accFlowUnstable);

fprintf('Temperature ANN Macro F1: %.2f%%\n', ...
    f1BaseUnstable);

fprintf('Temperature + Flow Macro F1: %.2f%%\n', ...
    f1FlowUnstable);


%% 12. Display Detailed Classification Metrics

disp('Model 1 - Temperature ANN:');

disp(metricsBaseUnstable);

disp('Model 2 - Temperature + Flow ANN:');

disp(metricsFlowUnstable);


%% 13. Create Performance Comparison Table

ModelName = { ...
    'Temperature ANN'; ...
    'Temperature + Flow ANN'};

StableAccuracy = [ ...
    accBaseStable; ...
    accFlowStable];

StableMacroF1 = [ ...
    f1BaseStable; ...
    f1FlowStable];

UnstableAccuracy = [ ...
    accBaseUnstable; ...
    accFlowUnstable];

UnstableMacroF1 = [ ...
    f1BaseUnstable; ...
    f1FlowUnstable];

PerformanceComparison = table( ...
    ModelName, ...
    StableAccuracy, ...
    StableMacroF1, ...
    UnstableAccuracy, ...
    UnstableMacroF1);

disp('====================================');

disp('MODEL PERFORMANCE COMPARISON');

disp('====================================');

disp(PerformanceComparison);


%% 14. Plot Unstable Condition Confusion Matrices

figure;

confusionchart(YUnstable, YPredBaseUnstable);

title('Model 1 - Temperature ANN');


figure;

confusionchart(YUnstable, YPredFlowUnstable);

title('Model 2 - Temperature + Flow ANN');


%% 15. Plot Accuracy Comparison

figure;

bar([accBaseUnstable, accFlowUnstable]);

xticklabels({ ...
    'Temperature ANN', ...
    'Temperature + Flow ANN'});

ylabel('Accuracy (%)');

title('Unstable Condition Accuracy Comparison');

ylim([0 105]);

grid on;


%% 16. Plot Macro F1 Comparison

figure;

bar([f1BaseUnstable, f1FlowUnstable]);

xticklabels({ ...
    'Temperature ANN', ...
    'Temperature + Flow ANN'});

ylabel('Macro F1 Score (%)');

title('Unstable Condition Macro F1 Comparison');

ylim([0 105]);

grid on;


%% 17. Save Model and Experimental Results

save('MultiSensor_ANN_Model.mat', ...
    'modelTempFlow', ...
    'featureNames', ...
    'trainRows', ...
    'testRows', ...
    'unstableRows', ...
    'accBaseStable', ...
    'accFlowStable', ...
    'f1BaseStable', ...
    'f1FlowStable', ...
    'accBaseUnstable', ...
    'accFlowUnstable', ...
    'f1BaseUnstable', ...
    'f1FlowUnstable', ...
    'CBaseStable', ...
    'CFlowStable', ...
    'CBaseUnstable', ...
    'CFlowUnstable', ...
    'metricsBaseUnstable', ...
    'metricsFlowUnstable', ...
    'PerformanceComparison', ...
    'YPredBaseUnstable', ...
    'YPredFlowUnstable', ...
    'YUnstable', ...
    '-v7');


%% 18. Final Summary

fprintf('\n====================================\n');

fprintf('STEP 05 COMPLETED SUCCESSFULLY\n');

fprintf('====================================\n');

fprintf('Model 1: 8 Temperature Features\n');

fprintf('Model 2: 12 Temperature + Flow Features\n');

fprintf('Accuracy Improvement: %.2f Percentage Points\n', ...
    accFlowUnstable - accBaseUnstable);

fprintf('Macro F1 Improvement: %.2f Percentage Points\n', ...
    f1FlowUnstable - f1BaseUnstable);

fprintf('\nSaved: MultiSensor_ANN_Model.mat\n');


%% =========================================================
% LOCAL FUNCTION: CLASSIFICATION PERFORMANCE
%% =========================================================

function [accuracy, macroF1, C, metrics] = ...
    evaluateModel(YTrue, YPred, classNames)

    numberOfClasses = numel(classNames);

    C = zeros(numberOfClasses);

    % Construct confusion matrix in a fixed class order.

    for i = 1:numberOfClasses

        for j = 1:numberOfClasses

            C(i,j) = sum( ...
                YTrue == classNames{i} & ...
                YPred == classNames{j});

        end

    end

    TP = diag(C);

    FP = sum(C,1)' - TP;

    FN = sum(C,2) - TP;

    Precision = TP ./ max(TP + FP,1);

    Recall = TP ./ max(TP + FN,1);

    F1 = zeros(numberOfClasses,1);

    valid = (Precision + Recall) > 0;

    F1(valid) = ...
        2 .* Precision(valid) .* Recall(valid) ./ ...
        (Precision(valid) + Recall(valid));

    accuracy = sum(TP) / sum(C(:)) * 100;

    macroF1 = mean(F1) * 100;

    metrics = table( ...
        classNames(:), ...
        Precision * 100, ...
        Recall * 100, ...
        F1 * 100, ...
        'VariableNames', ...
        {'Class','Precision','Recall','F1_Score'});

end