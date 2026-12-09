clear;
clc;
close all;

%% 1. Load Dataset

D = load('Hydraulic_RawData.mat', ...
    'allFeatures', ...
    'allFeatureNames', ...
    'profile');

B = load('Baseline_ANN_Model.mat', ...
    'trainRows', ...
    'testRows', ...
    'classValues', ...
    'classNames');

fprintf('Project Data Loaded.\n');


%% 2. Define Final Model Configuration

inputFeatures = 8;

hiddenNeurons = 12;

randomSeed = 42;

featureNames = D.allFeatureNames(1:8);

classNames = B.classNames;

classValues = B.classValues;


%% 3. Prepare Dataset

XAll = D.allFeatures(:,1:8);

YAll = categorical( ...
    D.profile(:,1), ...
    classValues, ...
    classNames);

stable = D.profile(:,5) == 0;

trainRows = B.trainRows(:);

testRows = B.testRows(:);

if ~all(stable(trainRows))

    error('Training data contains unstable samples.');

end

if ~all(stable(testRows))

    error('Testing data contains unstable samples.');

end

XTrain = XAll(trainRows,:);

YTrain = YAll(trainRows);

XTest = XAll(testRows,:);

YTest = YAll(testRows);

fprintf('\nFinal Training Samples: %d\n', ...
    size(XTrain,1));

fprintf('Final Testing Samples: %d\n', ...
    size(XTest,1));

fprintf('Input Features: %d\n',inputFeatures);


%% 4. Train Final Neural Network

rng(randomSeed,'twister');

finalModel = fitcnet( ...
    XTrain, ...
    YTrain, ...
    'LayerSizes',hiddenNeurons, ...
    'Standardize',true);

fprintf('\nFinal ANN Training Completed.\n');


%% 5. Evaluate Stable Testing Samples

YPredStable = predict(finalModel,XTest);

stableAccuracy = ...
    mean(YPredStable == YTest)*100;

fprintf('\nStable Test Accuracy: %.2f%%\n', ...
    stableAccuracy);


%% 6. Evaluate Unstable Samples

unstableRows = find(~stable);

XUnstable = XAll(unstableRows,:);

YUnstable = YAll(unstableRows);

YPredUnstable = predict(finalModel,XUnstable);

unstableAccuracy = ...
    mean(YPredUnstable == YUnstable)*100;


%% 7. Calculate Classification Metrics

C = confusionmat( ...
    YUnstable, ...
    YPredUnstable, ...
    'Order',categorical(classNames,classNames));

TP = diag(C);

FP = sum(C,1)' - TP;

FN = sum(C,2) - TP;

Precision = TP ./ max(TP+FP,1);

Recall = TP ./ max(TP+FN,1);

F1 = zeros(3,1);

valid = (Precision+Recall)>0;

F1(valid) = ...
    2*Precision(valid).*Recall(valid) ./ ...
    (Precision(valid)+Recall(valid));

macroF1 = mean(F1)*100;

nearFailureRecall = Recall(3)*100;

ClassificationMetrics = table( ...
    classNames(:), ...
    Precision*100, ...
    Recall*100, ...
    F1*100, ...
    'VariableNames', ...
    {'Class','Precision','Recall','F1_Score'});


%% 8. Display Final Results

fprintf('\n====================================\n');

fprintf('FINAL MODEL PERFORMANCE\n');

fprintf('====================================\n');

fprintf('Stable Accuracy: %.2f%%\n', ...
    stableAccuracy);

fprintf('Unstable Accuracy: %.2f%%\n', ...
    unstableAccuracy);

fprintf('Macro F1: %.2f%%\n',macroF1);

fprintf('Near Failure Recall: %.2f%%\n', ...
    nearFailureRecall);

disp(ClassificationMetrics);


%% 9. Display Confusion Matrix

figure;

cm = confusionchart( ...
    YUnstable, ...
    YPredUnstable);

cm.Title = 'Final Temperature ANN';

cm.RowSummary = 'row-normalized';

cm.ColumnSummary = 'column-normalized';


%% 10. Save Final Model

save('Final_ANN_Model.mat', ...
    'finalModel', ...
    'inputFeatures', ...
    'hiddenNeurons', ...
    'randomSeed', ...
    'featureNames', ...
    'classNames', ...
    'classValues', ...
    'trainRows', ...
    'testRows', ...
    'unstableRows', ...
    'stableAccuracy', ...
    'unstableAccuracy', ...
    'macroF1', ...
    'nearFailureRecall', ...
    'ClassificationMetrics', ...
    'C', ...
    '-v7');


%% 11. Final Summary

fprintf('\n====================================\n');

fprintf('STEP 07 COMPLETED SUCCESSFULLY\n');

fprintf('====================================\n');

fprintf('Selected Model: Temperature ANN\n');

fprintf('Input Features: 8\n');

fprintf('Hidden Neurons: 12\n');

fprintf('Output Classes: 3\n');

fprintf('Saved: Final_ANN_Model.mat\n');