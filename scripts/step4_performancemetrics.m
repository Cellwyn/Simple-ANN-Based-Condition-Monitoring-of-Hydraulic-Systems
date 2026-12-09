clearvars -except YUnstable YPredUnstable

%% 1. Confusion Matrix

C = confusionmat(YUnstable, YPredUnstable);

disp('Confusion Matrix:');

disp(C);

%% 2. Calculate TP, FP and FN

TP = diag(C);

FP = sum(C,1)' - TP;

FN = sum(C,2) - TP;

%% 3. Calculate Precision and Recall

Precision = TP ./ (TP + FP);

Recall = TP ./ (TP + FN);

%% 4. Calculate F1 Score

F1 = 2 .* Precision .* Recall ./ ...
    (Precision + Recall);

%% 5. Overall Accuracy

Accuracy = sum(TP) / sum(C(:));

%% 6. Display Results

classNames = categories(YUnstable);

Results = table( ...
    classNames, ...
    Precision * 100, ...
    Recall * 100, ...
    F1 * 100, ...
    'VariableNames', ...
    {'Class','Precision','Recall','F1_Score'});

disp('Classification Performance:');

disp(Results);

fprintf('Overall Accuracy: %.2f%%\n', ...
    Accuracy * 100);

fprintf('Macro F1 Score: %.2f%%\n', ...
    mean(F1) * 100);

%% 7. Export Results

writetable(Results, ...
    'Classification_Performance.xlsx');