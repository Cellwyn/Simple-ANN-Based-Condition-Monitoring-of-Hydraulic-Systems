clear;
clc;
close all;

%% 1. Load Dataset and Baseline Information

D = load('Hydraulic_RawData.mat', ...
    'allFeatures', ...
    'allFeatureNames', ...
    'profile');

B = load('Baseline_ANN_Model.mat', ...
    'trainRows', ...
    'testRows', ...
    'XTrain', ...
    'XTest', ...
    'classValues', ...
    'classNames');

fprintf('Dataset and Baseline Information Loaded.\n');


%% 2. Validate Dataset

if ~isequal(size(D.allFeatures), [2205,28])
    error('Feature matrix must be 2205 x 28.');
end

trainRows = B.trainRows(:);

testRows = B.testRows(:);

unstableRows = find(D.profile(:,5) == 1);

if ~isempty(intersect(trainRows,testRows))
    error('Training and testing samples overlap.');
end

if any(D.profile(trainRows,5) ~= 0) || ...
   any(D.profile(testRows,5) ~= 0)
    error('Training or stable testing samples are incorrect.');
end

% Verify original temperature features

XCheckTrain = D.allFeatures(trainRows,1:8);

XCheckTest = D.allFeatures(testRows,1:8);

if ~isequal(size(XCheckTrain),size(B.XTrain)) || ...
   ~isequal(size(XCheckTest),size(B.XTest))

    error('Baseline feature dimensions do not match.');

end

if max(abs(XCheckTrain(:)-B.XTrain(:))) > 1e-10 || ...
   max(abs(XCheckTest(:)-B.XTest(:))) > 1e-10

    error('Baseline features do not match.');

end

fprintf('Dataset Validation Passed.\n');

fprintf('Training Samples: %d\n', numel(trainRows));

fprintf('Stable Testing Samples: %d\n', numel(testRows));

fprintf('Unstable Testing Samples: %d\n', numel(unstableRows));


%% 3. Prepare Classification Labels

classNames = B.classNames;

YAll = categorical( ...
    D.profile(:,1), ...
    B.classValues, ...
    classNames);

YTrain = YAll(trainRows);

YStable = YAll(testRows);

YUnstable = YAll(unstableRows);


%% 4. Define Four Model Configurations

modelNames = {
    'Temperature'
    'Temperature + Flow'
    'Temperature + Flow + Pressure'
    'All Physical Sensors'
};

featureCounts = [8,12,24,28];

seeds = [42,43,44,45,46];

numberOfModels = numel(modelNames);

numberOfRuns = numel(seeds);

hiddenNeurons = 12;


%% 5. Initialize Experimental Results

stableAccuracy = zeros(numberOfRuns,numberOfModels);

unstableAccuracy = zeros(numberOfRuns,numberOfModels);

macroF1 = zeros(numberOfRuns,numberOfModels);

nearFailureRecall = zeros(numberOfRuns,numberOfModels);

% Store one model from each configuration for later use

candidateModels = cell(numberOfModels,1);

modelFeatureNames = cell(numberOfModels,1);

% Store confusion matrices for all experiments

allConfusionMatrices = zeros( ...
    3,3,numberOfRuns,numberOfModels);


%% 6. Train and Evaluate Models

for m = 1:numberOfModels

    fprintf('\n====================================\n');

    fprintf('MODEL %d: %s\n', m, modelNames{m});

    fprintf('Input Features: %d\n', featureCounts(m));

    fprintf('====================================\n');


    % Select features for current model

    X = D.allFeatures(:,1:featureCounts(m));

    modelFeatureNames{m} = ...
        D.allFeatureNames(1:featureCounts(m));


    % Use the same dataset split for every model

    XTrain = X(trainRows,:);

    XStable = X(testRows,:);

    XUnstable = X(unstableRows,:);


    for r = 1:numberOfRuns

        rng(seeds(r),'twister');


        % Train ANN

        currentModel = fitcnet( ...
            XTrain, ...
            YTrain, ...
            'LayerSizes',hiddenNeurons, ...
            'Standardize',true);


        % Predict stable operating conditions

        YPredStable = predict( ...
            currentModel,XStable);

        stableAccuracy(r,m) = ...
            mean(YPredStable == YStable)*100;


        % Predict unstable operating conditions

        YPredUnstable = predict( ...
            currentModel,XUnstable);

        unstableAccuracy(r,m) = ...
            mean(YPredUnstable == YUnstable)*100;


        % Calculate confusion matrix in fixed order

        C = zeros(3,3);

        for i = 1:3

            for j = 1:3

                C(i,j) = sum( ...
                    YUnstable == classNames{i} & ...
                    YPredUnstable == classNames{j});

            end

        end

        allConfusionMatrices(:,:,r,m) = C;


        % Calculate Macro F1

        TP = diag(C);

        FP = sum(C,1)' - TP;

        FN = sum(C,2) - TP;

        F1 = 2*TP ./ max(2*TP + FP + FN,1);

        macroF1(r,m) = mean(F1)*100;


        % Calculate Near Failure Recall

        nearFailureRecall(r,m) = ...
            C(3,3)/sum(C(3,:))*100;


        % Save the model from the first predefined seed

        if r == 1

            candidateModels{m} = currentModel;

        end


        % Display result of current experiment

        fprintf(['Run %d | Seed %d | ', ...
            'Stable: %.2f%% | ', ...
            'Unstable: %.2f%% | ', ...
            'F1: %.2f%% | ', ...
            'Near Failure Recall: %.2f%%\n'], ...
            r, ...
            seeds(r), ...
            stableAccuracy(r,m), ...
            unstableAccuracy(r,m), ...
            macroF1(r,m), ...
            nearFailureRecall(r,m));

    end

end


%% 7. Calculate Mean and Standard Deviation

meanStableAccuracy = mean(stableAccuracy,1);

meanUnstableAccuracy = mean(unstableAccuracy,1);

stdUnstableAccuracy = std(unstableAccuracy,0,1);

meanMacroF1 = mean(macroF1,1);

meanNearFailureRecall = mean(nearFailureRecall,1);


%% 8. Create Final Comparison Table

Results = table( ...
    modelNames, ...
    featureCounts', ...
    meanStableAccuracy', ...
    meanUnstableAccuracy', ...
    stdUnstableAccuracy', ...
    meanMacroF1', ...
    meanNearFailureRecall', ...
    'VariableNames', { ...
    'Model', ...
    'Features', ...
    'StableAccuracy', ...
    'UnstableAccuracy', ...
    'AccuracyStd', ...
    'MacroF1', ...
    'NearFailureRecall'});

fprintf('\n====================================\n');

fprintf('EXTENDED SENSOR FUSION RESULTS\n');

fprintf('====================================\n');

disp(Results);


%% 9. Plot Accuracy Comparison with Error Bars

figure;

bar(meanUnstableAccuracy, ...
    'FaceColor',[0.2 0.5 0.8]);

hold on;

errorbar( ...
    1:numberOfModels, ...
    meanUnstableAccuracy, ...
    stdUnstableAccuracy, ...
    'k.', ...
    'LineWidth',1.5, ...
    'CapSize',10);

xticks(1:numberOfModels);

xticklabels({'T','T+F','T+F+P','All'});

ylabel('Mean Accuracy (%)');

title('Extended Sensor Fusion - Accuracy');

ylim([0 105]);

grid on;


%% 10. Plot Macro F1 and Near Failure Recall

figure;

bar([meanMacroF1',meanNearFailureRecall']);

xticks(1:numberOfModels);

xticklabels({'T','T+F','T+F+P','All'});

ylabel('Performance (%)');

title('Macro F1 and Near Failure Recall');

legend('Macro F1','Near Failure Recall', ...
    'Location','best');

ylim([0 105]);

grid on;


%% 11. Save Experimental Results

save('ExtendedSensorFusion_Results.mat', ...
    'candidateModels', ...
    'modelNames', ...
    'modelFeatureNames', ...
    'featureCounts', ...
    'seeds', ...
    'stableAccuracy', ...
    'unstableAccuracy', ...
    'macroF1', ...
    'nearFailureRecall', ...
    'allConfusionMatrices', ...
    'trainRows', ...
    'testRows', ...
    'unstableRows', ...
    'Results', ...
    '-v7');

writetable(Results,'ExtendedSensorFusion_Results.xlsx');


%% 12. Final Summary

fprintf('\n====================================\n');

fprintf('STEP 06 COMPLETED SUCCESSFULLY\n');

fprintf('====================================\n');

fprintf('Model Configurations: %d\n',numberOfModels);

fprintf('Runs Per Model: %d\n',numberOfRuns);

fprintf('Total ANN Trainings: %d\n', ...
    numberOfModels*numberOfRuns);

fprintf('Experimental Results Saved.\n');