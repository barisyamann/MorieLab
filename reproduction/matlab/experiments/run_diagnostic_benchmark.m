function folder = run_diagnostic_benchmark()
% Controlled, labeled spectral localization and region orientation experiments.
setup();
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
folder = create_experiment_directory(fullfile(root,'outputs','results'),'spectral_diagnostics');
n = 128;
[x,y] = meshgrid(0:n-1);
p = advanced_moire_params();
config = restoration_default_config('v3');
config.parameters = p;
offsets = [0 0.1 0.25 0.45];
rows = [];
for offset = offsets
    I = 0.5+0.2*cos(2*pi*((17+offset)*x+(9-offset)*y)/n);
    for window = [false true]
        for subpixel = [false true]
            config.parameters.useHannWindow = window;
            config.parameters.useSubpixel = subpixel;
            [~,d] = restore_moire_image(I,config);
            peaks = d.DetectedPeaks{1};
            m = evaluate_peak_detection([[peaks.FrequencyX]',[peaks.FrequencyY]'], ...
                [(17+offset)/n,(9-offset)/n],n,n,2);
            rows(end+1,:) = [offset,window,subpixel,m.TruePositive,m.FalsePositive, ...
                m.FalseNegative,mean(m.MatchedDistances)];
        end
    end
end
T = array2table(rows,'VariableNames',{'Offset','Hann','Subpixel','TP','FP','FN','ErrorBins'});
writetable(T,fullfile(folder,'subpixel_benchmark.csv'));
[~,hannWidth] = custom_window_response(custom_hann_window(n));
[~,rectangularWidth] = custom_window_response(ones(n,1));
W = table(["rectangular";"hann"],[rectangularWidth;hannWidth], ...
    'VariableNames',{'Window','HalfAmplitudeWidthBins'});
writetable(W,fullfile(folder,'window_peak_width.csv'));
orientations = [0 pi/12 pi/6 pi/4 pi/3];
values = zeros(numel(orientations),5);
for k = 1:numel(orientations)
    angle = orientations(k);
    dx = x-41;
    dy = y-50;
    longitudinal = cos(angle)*dx+sin(angle)*dy;
    lateral = -sin(angle)*dx+cos(angle)*dy;
    A.Residual = 8*exp(-0.5*((longitudinal/3.5).^2+(lateral/1.1).^2));
    A.Score = 2*A.Residual;
    A.Valid = true(n);
    peak = struct('Row',51,'Column',42,'SymmetricRow',79,'SymmetricColumn',88, ...
        'FrequencyX',-23/n,'FrequencyY',-14/n,'Residual',8,'WidthBins',2);
    region = detect_spectral_regions(A,peak,p);
    errorValue = mod(region.Orientation-angle+pi/2,pi)-pi/2;
    values(k,:) = [angle,mod(region.Orientation,pi),abs(errorValue),region.Energy,region.Compactness];
end
O = array2table(values,'VariableNames',{'TrueAngle','EstimatedAngle','ErrorRadians','Energy','Compactness'});
writetable(O,fullfile(folder,'region_detection_benchmark.csv'));
save(fullfile(folder,'diagnostics.mat'),'T','W','O','config');
fig = figure('Visible','off');
tiledlayout(fig,1,2);
nexttile; hold on
for sub = [false true]
    for win = [false true]
        selected = T.Hann==win & T.Subpixel==sub;
        plot(T.Offset(selected),T.ErrorBins(selected),'-o','DisplayName',sprintf('Hann %d, subpixel %d',win,sub));
    end
end
legend('Location','best'); xlabel('Offset (bin)'); ylabel('Localization error (bins)');
nexttile; plot(rad2deg(O.TrueAngle),rad2deg(O.ErrorRadians),'-o');
xlabel('True orientation (degrees)'); ylabel('Absolute error (degrees)');
exportgraphics(fig,fullfile(folder,'spectral_diagnostics.png')); close(fig);
end
