clc;
clear;
close all;

%% 1) Load Data
data = readtable("D:\Semester 6\Multivariate\project\dirty_v3_path.csv");

disp('Dataset size:');
disp(size(data));

%% 2) Remove useless columns
colsToRemove = intersect(data.Properties.VariableNames, {'random_notes','noise_col'});
data(:, colsToRemove) = [];

%% 3) Missing values handling
for i = 1:width(data)
    if isnumeric(data{:,i})
        col = data{:,i};
        m = mean(col(~isnan(col)));

        if isnan(m)
            m = 0;
        end

        col(isnan(col)) = m;
        data{:,i} = col;
    end
end

%% 4) Define X and Y
X_names = {'Age','Smoking','Alcohol','PhysicalActivity','DietScore','StressLevel','SleepHours'};
Y_names = {'Glucose','BloodPressure','BMI','Cholesterol','HbA1c'};

X = data{:, X_names};
Y = data{:, Y_names};

%% 5) Standardization
X = zscore(X);
Y = zscore(Y);

%% 6) Canonical Correlation Analysis
[A, B, r, U, V] = canoncorr(X, Y);

disp('Canonical Correlations:');
disp(r);

%% Interpretation
if r(1) > 0.7
    disp('Strong relationship between lifestyle and medical variables.');
elseif r(1) > 0.4
    disp('Moderate relationship between lifestyle and medical variables.');
else
    disp('Weak relationship between lifestyle and medical variables.');
end

%% 7) Scatter Plot
figure;
scatter(U(:,1), V(:,1), 'filled');
xlabel('U1 (Lifestyle)');
ylabel('V1 (Medical)');
title('CCA - First Canonical Component');
grid on;

%% 8) Loadings
loadings_X = corr(X, U);
loadings_Y = corr(Y, V);

figure;
bar(loadings_X(:,1));
title('X Loadings (Lifestyle Variables)');
xlabel('Lifestyle Variables');
ylabel('Loading Value');
set(gca, 'XTick', 1:length(X_names));
set(gca, 'XTickLabel', {'Age','Smoking','Alcohol','PhysAct','Diet','Stress','Sleep'});
set(gca, 'FontSize', 8);
grid on;

figure;
bar(loadings_Y(:,1));
title('Y Loadings (Medical Variables)');
xlabel('Medical Variables');
ylabel('Loading Value');
set(gca, 'XTick', 1:length(Y_names));
set(gca, 'XTickLabel', {'Glucose','BP','BMI','Chol','HbA1c'});
set(gca, 'FontSize', 8);
grid on;

%% 9) Correlation Heatmap
figure;
corr_matrix = corr([X Y]);

imagesc(corr_matrix);
colorbar;
title('Correlation Matrix');

all_labels = {'Age','Smoking','Alcohol','PhysAct','Diet','Stress','Sleep', ...
              'Glucose','BP','BMI','Chol','HbA1c'};

set(gca, 'XTick', 1:length(all_labels));
set(gca, 'XTickLabel', all_labels);
set(gca, 'YTick', 1:length(all_labels));
set(gca, 'YTickLabel', all_labels);
set(gca, 'FontSize', 7);
xtickangle(45);

%% 10) Save results
results = table((1:length(r))', r', ...
    'VariableNames', {'Component', 'Canonical_Correlation'});

writetable(results, 'cca_results.csv');

disp('Results saved successfully.')