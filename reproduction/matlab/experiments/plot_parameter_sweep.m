
function fig = plot_parameter_sweep(summary,paramName,outputDir)

    % PLOT_PARAMETER_SWEEP
    % Visual analysis of optimization results.

    [x,order] = sort(summary.ParameterValue);

    T = summary(order,:);

    fig = figure( ...
        'Name',['Optimization: ' char(paramName)], ...
        'Color','white','Visible','off', ...
        'Position',[100 100 1200 850]);

    t = tiledlayout(fig,3,2, ...
        'TileSpacing','compact', ...
        'Padding','compact');

    title(t,['Parameter Optimization: ' ...
        char(paramName)]);

    % 1. Detection metrics

    ax = nexttile(t);

    plot(ax,x,T.Precision*100,'-o', ...
        'LineWidth',1.5);

    hold(ax,'on');

    plot(ax,x,T.Recall*100,'-s', ...
        'LineWidth',1.5);

    plot(ax,x,T.F1*100,'-d', ...
        'LineWidth',1.5);

    legend(ax,'Precision','Recall','F1', ...
        'Location','best');

    xlabel(ax,paramName);
    ylabel(ax,'Percentage (%)');

    title(ax,'Detection Performance');

    ylim(ax,[0 105]);

    grid(ax,'on');

    % 2. Restoration quality

    ax = nexttile(t);

    yyaxis(ax,'left');

    plot(ax,x,T.MeanDeltaPSNR,'-o', ...
        'LineWidth',1.5);

    ylabel(ax,'Delta PSNR (dB)');

    yyaxis(ax,'right');

    plot(ax,x,T.MeanDeltaSSIM,'-s', ...
        'LineWidth',1.5);

    ylabel(ax,'Delta SSIM');

    xlabel(ax,paramName);

    title(ax,'Restoration Quality');

    grid(ax,'on');

    % 3. Restoration status

    ax = nexttile(t);

    status = [T.ImprovementRate,T.UnchangedRate,T.DegradationRate];
    if isscalar(x)
        % A second empty group lets MATLAB distinguish one group from a vector.
        bar(ax,[1 2],[status; NaN(1,3)],'stacked');
        xlim(ax,[0.5 1.5]); xticks(ax,1); xticklabels(ax,string(x));
    elseif numel(unique(x))<numel(x)
        % Different coordinate passes may evaluate the same x with different settings.
        bar(ax,(1:numel(x))',status,'stacked');
        xticks(ax,1:numel(x)); xticklabels(ax,string(x));
    else
        bar(ax,x,status,'stacked');
    end

    legend(ax,'Improved','Unchanged','Degraded', ...
        'Location','best');

    ylim(ax,[0 100]);

    xlabel(ax,paramName);

    ylabel(ax,'Percentage (%)');

    title(ax,'Restoration Status');

    grid(ax,'on');

    % 4. Clean image SSIM

    ax = nexttile(t);

    plot(ax,x,T.MeanCleanSSIM,'-o', ...
        'LineWidth',1.5);

    xlabel(ax,paramName);

    ylabel(ax,'SSIM');

    title(ax,'Clean Image Protection');

    grid(ax,'on');

    % 5. Clean false detection

    ax = nexttile(t);

    plot(ax,x,T.CleanFalseDetectionRate,'-o', ...
        'LineWidth',1.5);

    ylim(ax,[0 105]);

    xlabel(ax,paramName);

    ylabel(ax,'False Detection (%)');

    title(ax,'Clean False Detection Rate');

    grid(ax,'on');

    % 6. Computational cost

    ax = nexttile(t);

    yyaxis(ax,'left');

    plot(ax,x,T.MeanTime_ms,'-o', ...
        'LineWidth',1.5);

    ylabel(ax,'Runtime (ms)');

    yyaxis(ax,'right');

    plot(ax,x,T.MeanPeakPairs,'-s', ...
        'LineWidth',1.5);

    ylabel(ax,'Detected Peak Pairs');

    xlabel(ax,paramName);

    title(ax,'Computational Cost');

    grid(ax,'on');

    % Save figure

    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    if nargin < 3
        outputDir = create_experiment_directory(fullfile( ...
            projectRoot,'outputs','figures'),[char(paramName) '_optimization']);
        fig.Visible = 'on';
    end
    filename = [char(paramName) '_optimization.png'];
    exportgraphics(fig,fullfile( ...
        outputDir,filename), ...
        'Resolution',200);

end
