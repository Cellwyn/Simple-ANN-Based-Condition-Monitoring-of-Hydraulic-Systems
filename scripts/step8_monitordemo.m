function step8_monitordemo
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


%% 2. Validate Data

if size(D.allFeatures,2) < M.inputFeatures
    error('Insufficient input features.');
end

sensorNames = {'TS1','TS2','TS3','TS4'};

temperatureData = cell(4,1);

for k = 1:4

    if ~isfield(D.sensorData,sensorNames{k})
        error('Missing temperature sensor: %s', ...
            sensorNames{k});
    end

    temperatureData{k} = ...
        D.sensorData.(sensorNames{k});

end

numberOfCycles = size(D.profile,1);

if size(D.allFeatures,1) ~= numberOfCycles
    error('Dataset dimensions do not match.');
end

for k = 1:4

    if size(temperatureData{k},1) ~= numberOfCycles
        error('Temperature sensor data dimensions do not match.');
    end

end

% Use unstable samples for demonstration

cycleRows = M.unstableRows(:);

if isempty(cycleRows) || ...
   any(cycleRows < 1) || ...
   any(cycleRows > numberOfCycles)

    error('Invalid unstable sample indices.');

end

% Convert actual condition labels

classNames = cellstr(string(M.classNames(:)));

classValues = M.classValues(:)';

YAll = categorical( ...
    D.profile(:,1), ...
    classValues, ...
    classNames);

numberOfSamples = numel(cycleRows);

fprintf('Data Validation Passed.\n');

fprintf('Available Demo Samples: %d\n', ...
    numberOfSamples);


%% 3. Initialize Demo Variables

currentPosition = 1;

currentRow = cycleRows(currentPosition);

time = 0:59;


%% 4. Create Main GUI Window

fig = uifigure( ...
    'Name','Hydraulic Condition Monitoring System', ...
    'Position',[80 60 1320 820], ...
    'Color',[0.95 0.96 0.97]);

root = uigridlayout(fig,[4 2]);

root.RowHeight = {48,65,'1x',30};

root.ColumnWidth = {'1.5x','1x'};

root.Padding = [12 12 12 12];

root.RowSpacing = 8;

root.ColumnSpacing = 10;


%% 5. Header

header = uilabel(root, ...
    'Text','HYDRAULIC SYSTEM CONDITION MONITORING', ...
    'FontSize',21, ...
    'FontWeight','bold', ...
    'FontColor',[0.10 0.22 0.36], ...
    'HorizontalAlignment','center');

header.Layout.Row = 1;

header.Layout.Column = [1 2];


%% 6. Control Panel

controlPanel = uipanel(root, ...
    'Title','Demo Controls', ...
    'FontWeight','bold');

controlPanel.Layout.Row = 2;
controlPanel.Layout.Column = [1 2];

% Seven-column control layout

controlGrid = uigridlayout(controlPanel,[1 7]);

controlGrid.ColumnWidth = ...
    {125,110,65,85,70,'1x',155};

controlGrid.Padding = [8 5 8 5];


% Previous Cycle Button

prevButton = uibutton(controlGrid,'push', ...
    'Text','Previous Cycle', ...
    'ButtonPushedFcn',@previousCycle);


% Next Cycle Button

nextButton = uibutton(controlGrid,'push', ...
    'Text','Next Cycle', ...
    'ButtonPushedFcn',@nextCycle);


% Jump Label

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


% Current Sample Information

cycleLabel = uilabel(controlGrid, ...
    'Text','Sample Information', ...
    'FontSize',11, ...
    'HorizontalAlignment','center');


% Run Diagnosis Button

runButton = uibutton(controlGrid,'push', ...
    'Text','RUN DIAGNOSIS', ...
    'FontWeight','bold', ...
    'BackgroundColor',[0.15 0.42 0.72], ...
    'FontColor',[1 1 1], ...
    'ButtonPushedFcn',@runDiagnosis);


%% 7. Temperature Monitoring Panel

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


%% 8. AI Diagnosis Panel

diagnosisPanel = uipanel(root, ...
    'Title','AI Diagnosis Results', ...
    'FontWeight','bold');

diagnosisPanel.Layout.Row = 3;

diagnosisPanel.Layout.Column = 2;

diagGrid = uigridlayout(diagnosisPanel,[7 1]);

diagGrid.RowHeight = {30,65,30,48,48,75,'1x'};

diagGrid.Padding = [15 12 15 12];

diagGrid.RowSpacing = 8;


% Prediction Heading

predictionHeading = uilabel(diagGrid, ...
    'Text','PREDICTED CONDITION', ...
    'FontWeight','bold', ...
    'FontSize',12, ...
    'HorizontalAlignment','center');


% Prediction Result

predictionLabel = uilabel(diagGrid, ...
    'Text','Awaiting Diagnosis', ...
    'FontSize',23, ...
    'FontWeight','bold', ...
    'HorizontalAlignment','center', ...
    'FontColor',[0.15 0.42 0.72]);


% Actual Label Heading

actualHeading = uilabel(diagGrid, ...
    'Text','DATASET REFERENCE LABEL', ...
    'FontWeight','bold', ...
    'HorizontalAlignment','center');


% Actual Label

actualLabel = uilabel(diagGrid, ...
    'Text','Not evaluated', ...
    'FontSize',16, ...
    'HorizontalAlignment','center');


% Prediction Comparison

comparisonLabel = uilabel(diagGrid, ...
    'Text','Diagnosis: Not evaluated', ...
    'FontSize',15, ...
    'FontWeight','bold', ...
    'HorizontalAlignment','center');


% Model Information

modelInfo = uilabel(diagGrid, ...
    'Text',sprintf([ ...
    'Algorithm: MLP Neural Network\n' ...
    'Input Features: %d\n' ...
    'Hidden Neurons: %d\n' ...
    'Output Classes: 3'], ...
    M.inputFeatures,M.hiddenNeurons), ...
    'FontSize',12, ...
    'WordWrap','on');


% Performance Information

performanceInfo = uilabel(diagGrid, ...
    'Text',sprintf([ ...
    'MODEL PERFORMANCE\n' ...
    'Stable Accuracy: %.2f%%\n' ...
    'Unstable Accuracy: %.2f%%\n' ...
    'Macro F1: %.2f%%\n' ...
    'Near Failure Recall: %.2f%%'], ...
    M.stableAccuracy, ...
    M.unstableAccuracy, ...
    M.macroF1, ...
    M.nearFailureRecall), ...
    'FontSize',12, ...
    'FontWeight','bold', ...
    'WordWrap','on');


%% 9. Status Bar

statusLabel = uilabel(root, ...
    'Text','System Ready | Historical Dataset Playback Mode', ...
    'FontSize',11, ...
    'FontColor',[0.20 0.35 0.25]);

statusLabel.Layout.Row = 4;

statusLabel.Layout.Column = [1 2];


%% 10. Display Initial Sample

refreshDisplay();


%% =========================================================
% CALLBACK FUNCTIONS
%% =========================================================


    %% Update Sensor Curves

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

            xlim(axesHandles(j),[0 59]);

        end

        xlabel(axesHandles(4),'Time (s)');

        % Synchronize jump input
        sampleInput.Value = currentPosition;

        % Update sample information
        cycleLabel.Text = sprintf( ...
            'Sample: %d / %d | Row: %d', ...
            currentPosition, ...
            numberOfSamples, ...
            currentRow);

        predictionLabel.Text = 'Awaiting Diagnosis';

        predictionLabel.FontColor = [0.15 0.42 0.72];

        actualLabel.Text = 'Not evaluated';

        comparisonLabel.Text = 'Diagnosis: Not evaluated';

        comparisonLabel.FontColor = [0.25 0.25 0.25];

        statusLabel.Text = ...
            'Sample Loaded | Press RUN DIAGNOSIS to start AI prediction';

    end



    %% Jump to Specific Sample

    function jumpToSample(~,~)

        % Read requested sample number

        requestedPosition = sampleInput.Value;

        % Validate sample number

        if isempty(requestedPosition) || ...
           ~isfinite(requestedPosition)

            uialert(fig, ...
                'Please enter a valid sample number.', ...
                'Invalid Input');

            return;

        end


        % Convert to integer and restrict range

        currentPosition = round(requestedPosition);

        currentPosition = max(1, ...
            min(numberOfSamples,currentPosition));


        % Update input field

        sampleInput.Value = currentPosition;


        % Refresh sensor signals

        refreshDisplay();


        % Update status bar

        statusLabel.Text = sprintf( ...
            'Jumped to Sample %d | Dataset Row: %d', ...
            currentPosition, ...
            cycleRows(currentPosition));


        fprintf('\nJumped to Demo Sample: %d\n', ...
            currentPosition);

    end


    %% Previous Cycle

    function previousCycle(~,~)

        currentPosition = currentPosition - 1;

        if currentPosition < 1

            currentPosition = numberOfSamples;

        end

        refreshDisplay();

    end


    %% Next Cycle

    function nextCycle(~,~)

        currentPosition = currentPosition + 1;

        if currentPosition > numberOfSamples

            currentPosition = 1;

        end

        refreshDisplay();

    end


    %% Run ANN Diagnosis

    function runDiagnosis(~,~)

        currentRow = cycleRows(currentPosition);

        % Extract 8 temperature features

        XCurrent = D.allFeatures( ...
            currentRow,1:M.inputFeatures);

        % Predict using final ANN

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

            comparisonLabel.Text = 'CORRECT CLASSIFICATION';

            comparisonLabel.FontColor = [0.10 0.55 0.25];

        else

            comparisonLabel.Text = 'MISCLASSIFICATION';

            comparisonLabel.FontColor = [0.85 0.20 0.15];

        end


        % Color according to predicted condition

        if strcmp(predictedCondition,'Healthy')

            predictionLabel.FontColor = [0.10 0.55 0.25];

        elseif strcmp(predictedCondition,'Degraded')

            predictionLabel.FontColor = [0.90 0.55 0.10];

        else

            predictionLabel.FontColor = [0.85 0.20 0.15];

        end


        % Update status

        statusLabel.Text = sprintf( ...
            'Diagnosis Completed | Dataset Row: %d | ANN Prediction: %s', ...
            currentRow, ...
            predictedCondition);

        fprintf('\n====================================\n');

        fprintf('ANN DIAGNOSIS RESULT\n');

        fprintf('Dataset Row: %d\n',currentRow);

        fprintf('Predicted Condition: %s\n', ...
            predictedCondition);

        fprintf('Reference Condition: %s\n', ...
            actualCondition);

        fprintf('====================================\n');

    end

end