%% 1. Check operating conditions

nStable = sum(profile(:,5) == 0);
nUnstable = sum(profile(:,5) == 1);

fprintf('\nOperating Condition Statistics:\n');

fprintf('Stable Cycles: %d\n', nStable);

fprintf('Unstable Cycles: %d\n', nUnstable);

fprintf('Training Samples: %d\n', size(XTrain,1));

fprintf('Testing Samples: %d\n', size(XTest,1));

figure;

bar([nStable, nUnstable]);

xticklabels({'Stable','Unstable'});

ylabel('Number of Cycles');

title('Operating Condition Distribution');

grid on;

%% 2. Temperature distribution

TS1Mean = mean(TS1,2);

figure;

boxchart(categorical(cooler, ...
    [100, 20, 3], ...
    {'Healthy','Degraded','Near Failure'}), ...
    TS1Mean);

ylabel('Mean Temperature (°C)');

title('TS1 Temperature Distribution by Cooler Condition');

grid on;

%% 3. Traditional temperature-based classification

stableRows = find(stable);

trainRows = stableRows(isTrain);
testRows = stableRows(isTest);

classValues = [100; 20; 3];

centroids = zeros(3,1);

% Calculate temperature centroid from training data

for i = 1:3

    rows = trainRows(cooler(trainRows) == classValues(i));

    centroids(i) = mean(TS1Mean(rows));

end

disp('Temperature Class Centroids:');

disp(table(classValues, centroids));

% Calculate distance from each class centroid

distance = abs(TS1Mean(testRows) - centroids');

[~, nearest] = min(distance, [], 2);

baselinePred = classValues(nearest);

% Calculate accuracy

baselineAccuracy = mean( ...
    baselinePred == cooler(testRows)) * 100;

fprintf('Traditional Method Accuracy: %.2f%%\n', ...
    baselineAccuracy);

fprintf('Neural Network Accuracy: %.2f%%\n', ...
    accuracy);

%% 4. Compare classification performance

figure;

bar([baselineAccuracy, accuracy]);

xticklabels({'Traditional Method','Neural Network'});

ylabel('Classification Accuracy (%)');

ylim([0 105]);

title('Classification Performance Comparison');

grid on;

%% 5. Test ALL unstable cycles

% Select all cycles whose stable flag is 1

unstableRows = find(profile(:,5) == 1);

% Actual labels

YUnstable = YAll(unstableRows);

% Predict using the trained neural network

YPredUnstable = predict(model, XAll(unstableRows,:));

% Calculate accuracy

unstableAccuracy = mean( ...
    YPredUnstable == YUnstable) * 100;

fprintf('\nAll Unstable Condition Results:\n');

fprintf('Total Samples: %d\n', numel(unstableRows));

fprintf('Unstable Accuracy: %.2f%%\n', ...
    unstableAccuracy);

%% 6. Check class distribution

classNames = categories(YUnstable);

classCounts = countcats(YUnstable);

disp('Unstable Condition Class Distribution:');

disp(table(classNames, classCounts));

%% 7. Plot confusion matrix

figure;

confusionchart(YUnstable, YPredUnstable);

title('ANN Classification Under Non-stationary Conditions');

%% 8. Traditional method under unstable conditions

distanceUnstable = abs( ...
    TS1Mean(unstableRows) - centroids');

[~, nearestUnstable] = min(distanceUnstable, [], 2);

baselineUnstableValues = classValues(nearestUnstable);

baselineUnstablePred = categorical( ...
    baselineUnstableValues, ...
    [100, 20, 3], ...
    {'Healthy', 'Degraded', 'Near Failure'});

baselineUnstableAccuracy = mean( ...
    baselineUnstablePred == YUnstable) * 100;

fprintf('\nTraditional Method Accuracy: %.2f%%\n', ...
    baselineUnstableAccuracy);

fprintf('Neural Network Accuracy: %.2f%%\n', ...
    unstableAccuracy);

%% 9. Compare results

figure;

bar([baselineUnstableAccuracy, unstableAccuracy]);

xticklabels({'Traditional Method', 'Neural Network'});

ylabel('Accuracy (%)');

ylim([0 105]);

title('Classification Performance Under Non-stationary Conditions');

grid on;