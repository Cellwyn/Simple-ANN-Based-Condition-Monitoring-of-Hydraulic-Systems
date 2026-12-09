function step9_finaldemo

clc;

%% 1. Load Dataset and Final Model

rawFile = fullfile(pwd,'Hydraulic_RawData.mat');

modelFile = fullfile(pwd,'Final_ANN_Model.mat');

if ~isfile(rawFile)
    error('Hydraulic_RawData.mat not found.');
end

if ~isfile(modelFile)
    error('Final_ANN_Model.mat not found.');
end

D = load(rawFile, ...
    'sensorData','profile','allFeatures');

M = load(modelFile, ...
    'finalModel', ...
    'inputFeatures', ...
    'hiddenNeurons', ...
    'classNames', ...
    'classValues', ...
    'unstableRows', ...
    'stableAccuracy', ...
    'unstableAccuracy', ...
    'macroF1', ...
    'nearFailureRecall');

fprintf('Dataset Loaded Successfully.\n');
fprintf('Final ANN Model Loaded Successfully.\n');


%% 2. Validate Dataset

sensorNames = {'TS1','TS2','TS3','TS4'};

temperatureData = cell(4,1);

for k = 1:4

    if ~isfield(D.sensorData,sensorNames{k})
        error('Missing sensor: %s',sensorNames{k});
    end

    temperatureData{k} = ...
        D.sensorData.(sensorNames{k});

end

numberOfCycles = size(D.profile,1);

if size(D.allFeatures,1) ~= numberOfCycles
    error('Feature matrix and profile dimensions mismatch.');
end

if size(D.allFeatures,2) < M.inputFeatures
    error('Insufficient input features.');
end

classNames = cellstr(string(M.classNames(:)));

classValues = M.classValues(:)';

YAll = categorical( ...
    D.profile(:,1), ...
    classValues, ...
    classNames);


%% 3. Select Unstable Testing Samples

cycleRows = M.unstableRows(:);

numberOfSamples = numel(cycleRows);

if isempty(cycleRows) || ...
   any(cycleRows < 1) || ...
   any(cycleRows > numberOfCycles)

    error('Invalid testing sample indices.');

end

fprintf('Data Validation Passed.\n');

fprintf('Available Demo Samples: %d\n', ...
    numberOfSamples);


%% 4. Initialize Variables

currentPosition = 1;

currentRow = cycleRows(currentPosition);

time = 0:size(temperatureData{1},2)-1;

% Diagnosis history
% Columns:
% Sample / Dataset Row / Prediction / Reference / Result

historyData = cell(0,5);


%% 5. Create Main GUI

fig = uifigure( ...
    'Name','Hydraulic Condition Monitoring System', ...
    'Position',[60 40 1360 850], ...
    'Color',[0.95 0.96 0.97]);

root = uigridlayout(fig,[4 2]);

root.RowHeight = {48,65,'1x',30};

root.ColumnWidth = {'1.5x','1x'};

root.Padding = [12 12 12 12];

root.RowSpacing = 8;

root.ColumnSpacing = 10;


%% 6. Header

header = uilabel(root, ...
    'Text','HYDRAULIC SYSTEM CONDITION MONITORING', ...
    'FontSize',21, ...
    'FontWeight','bold', ...
    'FontColor',[0.10 0.22 0.36], ...
    'HorizontalAlignment','center');

header.Layout.Row = 1;

header.Layout.Column = [1 2];


%% 7. Control Panel

controlPanel = uipanel(root, ...
    'Title','Demo Controls', ...
    'FontWeight','bold');

controlPanel.Layout.Row = 2;

controlPanel.Layout.Column = [1 2];

controlGrid = uigridlayout(controlPanel,[1 7]);

controlGrid.ColumnWidth = ...
    {125,110,65,85,70,'1x',155};

controlGrid.Padding = [8 5 8 5];


% Previous Cycle

prevButton = uibutton(controlGrid,'push', ...
    'Text','Previous Cycle', ...
    'ButtonPushedFcn',@previousCycle);


% Next Cycle

nextButton = uibutton(controlGrid,'push', ...
    'Text','Next Cycle', ...
    'ButtonPushedFcn',@nextCycle);


% Sample Number Label

jumpLabel = uilabel(controlGrid, ...
    'Text','Sample #', ...
    'HorizontalAlignment','center');


% Sample Number Input

sampleInput = uieditfield(controlGrid,'numeric', ...
    'Limits',[1 numberOfSamples], ...
    'RoundFractionalValues','on', ...
    'Value',currentPosition);


% Jump Button

jumpButton = uibutton(controlGrid,'push', ...
    'Text','GO', ...
    'FontWeight','bold', ...
    'BackgroundColor',[0.15 0.55 0.30], ...
    'FontColor',[1 1 1], ...
    'ButtonPushedFcn',@jumpToSample);


% Cycle Information

cycleLabel = uilabel(controlGrid, ...
    'Text','Sample Information', ...
    'FontSize',11, ...
    'HorizontalAlignment','center');


% Run Diagnosis

runButton = uibutton(controlGrid,'push', ...
    'Text','RUN DIAGNOSIS', ...
    'FontWeight','bold', ...
    'BackgroundColor',[0.15 0.42 0.72], ...
    'FontColor',[1 1 1], ...
    'ButtonPushedFcn',@runDiagnosis);


%% 8. Temperature Monitoring Panel

chartPanel = uipanel(root, ...
    'Title','Temperature Sensor Monitoring', ...
    'FontWeight','bold');

chartPanel.Layout.Row = 3;

chartPanel.Layout.Column = 1;

chartGrid = uigridlayout(chartPanel,[4 1]);

chartGrid.RowHeight = {'1x','1x','1x','1x'};

chartGrid.Padding = [8 8 8 8];

chartGrid.RowSpacing = 5;

axesHandles = gobjects(4,1);

for k = 1:4

    axesHandles(k) = uiaxes(chartGrid);

    title(axesHandles(k),sensorNames{k});

    ylabel(axesHandles(k),'Temperature (°C)');

    grid(axesHandles(k),'on');

end

xlabel(axesHandles(4),'Time (s)');


%% 9. AI Diagnosis Panel - Improved Layout

diagnosisPanel = uipanel(root, ...
    'Title','AI Diagnosis Results', ...
    'FontWeight','bold');

diagnosisPanel.Layout.Row = 3;
diagnosisPanel.Layout.Column = 2;


%% Main Three-Section Layout

diagGrid = uigridlayout(diagnosisPanel,[3 1]);

% Adjustable section heights
% Change these values to adjust the layout.

diagGrid.RowHeight = {150,125,'1x'};

diagGrid.Padding = [8 8 8 8];

diagGrid.RowSpacing = 8;


%% =========================================================
% SECTION 1: CONDITION DIAGNOSIS
%% =========================================================

diagnosisSection = uipanel(diagGrid, ...
    'Title','Condition Diagnosis', ...
    'FontWeight','bold');

diagnosisSection.Layout.Row = 1;

% Three rows, two columns
topGrid = uigridlayout(diagnosisSection,[3 2]);

topGrid.RowHeight = {22,48,32};

topGrid.ColumnWidth = {'1x','1x'};

topGrid.Padding = [8 5 8 5];

topGrid.RowSpacing = 3;

topGrid.ColumnSpacing = 8;


%% LEFT: ANN PREDICTION

predictionHeading = uilabel(topGrid, ...
    'Text','ANN PREDICTION', ...
    'FontWeight','bold', ...
    'FontSize',10, ...
    'HorizontalAlignment','center');

predictionHeading.Layout.Row = 1;

predictionHeading.Layout.Column = 1;


predictionStatusGrid = uigridlayout(topGrid,[1 2]);

predictionStatusGrid.Layout.Row = 2;

predictionStatusGrid.Layout.Column = 1;

predictionStatusGrid.ColumnWidth = {22,'1x'};

predictionStatusGrid.RowHeight = {'1x'};

predictionStatusGrid.Padding = [4 2 4 2];

predictionLamp = uilamp(predictionStatusGrid);

predictionLamp.Color = [0.55 0.55 0.55];

predictionLabel = uilabel(predictionStatusGrid, ...
    'Text','Awaiting', ...
    'FontSize',12, ...
    'FontWeight','bold', ...
    'HorizontalAlignment','center', ...
    'VerticalAlignment','center');


%% RIGHT: REFERENCE LABEL

actualHeading = uilabel(topGrid, ...
    'Text','REFERENCE LABEL', ...
    'FontWeight','bold', ...
    'FontSize',10, ...
    'HorizontalAlignment','center');

actualHeading.Layout.Row = 1;

actualHeading.Layout.Column = 2;


actualStatusGrid = uigridlayout(topGrid,[1 2]);

actualStatusGrid.Layout.Row = 2;

actualStatusGrid.Layout.Column = 2;

actualStatusGrid.ColumnWidth = {22,'1x'};

actualStatusGrid.RowHeight = {'1x'};

actualStatusGrid.Padding = [4 2 4 2];

referenceLamp = uilamp(actualStatusGrid);

referenceLamp.Color = [0.55 0.55 0.55];

actualLabel = uilabel(actualStatusGrid, ...
    'Text','Not evaluated', ...
    'FontSize',12, ...
    'FontWeight','bold', ...
    'HorizontalAlignment','center', ...
    'VerticalAlignment','center');


%% BOTTOM: CLASSIFICATION RESULT

comparisonLabel = uilabel(topGrid, ...
    'Text','Awaiting Diagnosis', ...
    'FontSize',13, ...
    'FontWeight','bold', ...
    'HorizontalAlignment','center', ...
    'VerticalAlignment','center');

comparisonLabel.Layout.Row = 3;

comparisonLabel.Layout.Column = [1 2];


%% =========================================================
% SECTION 2: MODEL INFORMATION AND PERFORMANCE
%% =========================================================

modelSection = uipanel(diagGrid, ...
    'Title','Model Information & Performance', ...
    'FontWeight','bold');

modelSection.Layout.Row = 2;

modelGrid = uigridlayout(modelSection,[1 2]);

modelGrid.ColumnWidth = {'1.5x','1.5x'};

modelGrid.RowHeight = {'1x'};

modelGrid.Padding = [8 5 8 5];

modelGrid.ColumnSpacing = 8;


% Model Information

modelInfo = uilabel(modelGrid, ...
    'Text',sprintf([ ...
    'Algorithm: MLP Neural Network\n' ...
    'Input Features: %d\n' ...
    'Hidden Neurons: %d\n' ...
    'Output Classes: 3'], ...
    M.inputFeatures,M.hiddenNeurons), ...
    'FontSize',10, ...
    'WordWrap','on', ...
    'VerticalAlignment','center');

modelInfo.Layout.Row = 1;

modelInfo.Layout.Column = 1;


% Model Performance

performanceInfo = uilabel(modelGrid, ...
    'Text',sprintf([ ...
    'Stable Accuracy: %.2f%%\n' ...
    'Unstable Accuracy: %.2f%%\n' ...
    'Macro F1: %.2f%%\n' ...
    'Near Failure Recall: %.2f%%'], ...
    M.stableAccuracy, ...
    M.unstableAccuracy, ...
    M.macroF1, ...
    M.nearFailureRecall), ...
    'FontSize',10, ...
    'FontWeight','bold', ...
    'WordWrap','on', ...
    'VerticalAlignment','center');

performanceInfo.Layout.Row = 1;

performanceInfo.Layout.Column = 2;


%% =========================================================
% SECTION 3: DIAGNOSIS HISTORY
%% =========================================================

historyPanel = uipanel(diagGrid, ...
    'Title','Diagnosis History', ...
    'FontWeight','bold');

historyPanel.Layout.Row = 3;

historyGrid = uigridlayout(historyPanel,[2 1]);

historyGrid.RowHeight = {35,'1x'};

historyGrid.Padding = [5 5 5 5];

historyGrid.RowSpacing = 4;


% History Header and Clear Button

historyHeader = uigridlayout(historyGrid,[1 2]);

historyHeader.ColumnWidth = {'1x',100};

historyHeader.Padding = [2 0 2 0];

historyTitle = uilabel(historyHeader, ...
    'Text','Recent Diagnosis Records', ...
    'FontWeight','bold', ...
    'FontSize',10);


clearButton = uibutton(historyHeader,'push', ...
    'Text','Clear Log', ...
    'FontSize',10, ...
    'ButtonPushedFcn',@clearHistory);


% History Table

historyTable = uitable(historyGrid);

historyTable.ColumnName = { ...
    'Sample', ...
    'Data Row', ...
    'Predicted', ...
    'Reference', ...
    'Result'};

historyTable.ColumnWidth = { ...
    '1x', ...
    '1x', ...
    '2x', ...
    '2x', ...
    '1x'};

historyTable.RowName = [];

historyTable.ColumnEditable = false;

historyTable.Data = historyData;

historyTable.Layout.Row = 2;

historyTable.Layout.Column = 1;


%% 10. System Status Bar

statusLabel = uilabel(root, ...
    'Text','System Ready | Historical Dataset Playback Mode', ...
    'FontSize',11, ...
    'FontColor',[0.20 0.35 0.25]);

statusLabel.Layout.Row = 4;

statusLabel.Layout.Column = [1 2];


%% 11. Display Initial Sample

refreshDisplay();


%% =========================================================
% CALLBACK FUNCTIONS
%% =========================================================


%% 11.1 Refresh Sensor Display

    function refreshDisplay()

        currentRow = cycleRows(currentPosition);

        for j = 1:4

            cla(axesHandles(j));

            plot( ...
                axesHandles(j), ...
                time, ...
                temperatureData{j}(currentRow,:), ...
                'LineWidth',1.5);

            title(axesHandles(j),sensorNames{j});

            ylabel(axesHandles(j),'Temperature (°C)');

            grid(axesHandles(j),'on');

            xlim(axesHandles(j), ...
                [time(1),time(end)]);

        end

        xlabel(axesHandles(4),'Time (s)');


        % Update sample number

        sampleInput.Value = currentPosition;


        cycleLabel.Text = sprintf( ...
            'Sample: %d / %d | Row: %d', ...
            currentPosition, ...
            numberOfSamples, ...
            currentRow);


        % Reset current diagnosis display

        % Reset prediction display

        predictionLabel.Text = 'Awaiting';

        predictionLabel.FontColor = [0.35 0.35 0.35];

        predictionLamp.Color = [0.55 0.55 0.55];


        % Reset reference display

        actualLabel.Text = 'Not evaluated';

        actualLabel.FontColor = [0.35 0.35 0.35];

        referenceLamp.Color = [0.55 0.55 0.55];


        % Reset comparison

        comparisonLabel.Text = 'Awaiting Diagnosis';

        comparisonLabel.FontColor = [0.35 0.35 0.35];

        statusLabel.Text = ...
            'Sample Loaded | Press RUN DIAGNOSIS';

    end


%% 11.2 Previous Cycle

    function previousCycle(~,~)

        currentPosition = currentPosition - 1;

        if currentPosition < 1

            currentPosition = numberOfSamples;

        end

        refreshDisplay();

    end


%% 11.3 Next Cycle

    function nextCycle(~,~)

        currentPosition = currentPosition + 1;

        if currentPosition > numberOfSamples

            currentPosition = 1;

        end

        refreshDisplay();

    end


%% 11.4 Jump to Specific Sample

    function jumpToSample(~,~)

        requestedPosition = sampleInput.Value;

        if isempty(requestedPosition) || ...
           ~isfinite(requestedPosition)

            uialert(fig, ...
                'Please enter a valid sample number.', ...
                'Invalid Input');

            return;

        end

        currentPosition = round(requestedPosition);

        currentPosition = max(1, ...
            min(numberOfSamples,currentPosition));

        refreshDisplay();

        statusLabel.Text = sprintf( ...
            'Jumped to Sample %d | Dataset Row: %d', ...
            currentPosition, ...
            cycleRows(currentPosition));

    end


%% 11.5 Run ANN Diagnosis

    function runDiagnosis(~,~)

        currentRow = cycleRows(currentPosition);


        % Extract temperature features

        XCurrent = D.allFeatures( ...
            currentRow,1:M.inputFeatures);


        % ANN prediction

        try

            YPred = predict(M.finalModel,XCurrent);

            predictedCondition = char(string(YPred(1)));

            actualCondition = char(string(YAll(currentRow)));

        catch ME

            uialert(fig,ME.message,'Diagnosis Error');

            return;

        end


        % Display prediction

        predictionLabel.Text = upper(predictedCondition);


        % Display reference label

        actualLabel.Text = actualCondition;


        % Compare prediction and reference

        if strcmp(predictedCondition,actualCondition)

            resultText = 'Correct';

            comparisonLabel.Text = 'CORRECT CLASSIFICATION';

            comparisonLabel.FontColor = [0.10 0.55 0.25];

        else

            resultText = 'Incorrect';

            comparisonLabel.Text = 'MISCLASSIFICATION';

            comparisonLabel.FontColor = [0.85 0.20 0.15];

        end


        % Set Prediction Indicator Color

        if strcmp(predictedCondition,'Healthy')

            predictionLabel.FontColor = [0.10 0.55 0.25];

            predictionLamp.Color = [0.10 0.70 0.25];

        elseif strcmp(predictedCondition,'Degraded')

            predictionLabel.FontColor = [0.90 0.55 0.10];

            predictionLamp.Color = [0.95 0.65 0.10];

        else

            predictionLabel.FontColor = [0.85 0.20 0.15];

            predictionLamp.Color = [0.85 0.15 0.15];

        end


        % Set Reference Indicator Color

        if strcmp(actualCondition,'Healthy')

            actualLabel.FontColor = [0.10 0.55 0.25];

            referenceLamp.Color = [0.10 0.70 0.25];

        elseif strcmp(actualCondition,'Degraded')

            actualLabel.FontColor = [0.90 0.55 0.10];

            referenceLamp.Color = [0.95 0.65 0.10];

        else

            actualLabel.FontColor = [0.85 0.20 0.15];

            referenceLamp.Color = [0.85 0.15 0.15];

        end


        % Classification Comparison

        if strcmp(predictedCondition,actualCondition)

            resultText = 'Correct';

            comparisonLabel.Text = 'CORRECT CLASSIFICATION';

            comparisonLabel.FontColor = [0.10 0.55 0.25];

        else

            resultText = 'Incorrect';

            comparisonLabel.Text = 'MISCLASSIFICATION';

            comparisonLabel.FontColor = [0.85 0.20 0.15];

        end


        % Add diagnosis history

        newRecord = { ...
            currentPosition, ...
            currentRow, ...
            predictedCondition, ...
            actualCondition, ...
            resultText};


        historyData = [newRecord; historyData];


        % Update history table

        historyTable.Data = historyData;


        % Update system status

        statusLabel.Text = sprintf( ...
            'Diagnosis Completed | Sample: %d | Prediction: %s', ...
            currentPosition, ...
            predictedCondition);


        % Command Window Output

        fprintf('\n====================================\n');

        fprintf('ANN DIAGNOSIS RESULT\n');

        fprintf('Demo Sample: %d\n',currentPosition);

        fprintf('Dataset Row: %d\n',currentRow);

        fprintf('Predicted Condition: %s\n', ...
            predictedCondition);

        fprintf('Reference Condition: %s\n', ...
            actualCondition);

        fprintf('Result: %s\n',resultText);

        fprintf('====================================\n');

    end


%% 11.6 Clear Diagnosis History

    function clearHistory(~,~)

        historyData = cell(0,5);

        historyTable.Data = historyData;

        statusLabel.Text = ...
            'Diagnosis History Cleared';

        fprintf('Diagnosis History Cleared.\n');

    end

end