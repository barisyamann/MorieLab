
function [results,summary] = ...
    benchmark_classical_filters(datasetDir)

    % BENCHMARK_CLASSICAL_FILTERS
    % Evaluates 9 restoration filters on
    % paired synthetic data.

    if nargin < 1
        datasetDir = 'data/synthetic';
    end

    metadataPath = fullfile( ...
        datasetDir,'metadata.csv');

    if ~isfile(metadataPath)
        error('Dataset metadata not found.');
    end

    opts = detectImportOptions(metadataPath);
    opts = setvartype(opts,'ID','string');

    metadata = readtable(metadataPath,opts);

    families = {
        'ideal'
        'gaussian'
        'butterworth'
    };

    types = {
        'lowpass'
        'bandstop'
        'notchreject'
    };

    rows = height(metadata)*9;

    ID = strings(rows,1);
    Model = strings(rows,1);
    Family = strings(rows,1);
    Filter = strings(rows,1);

    BeforeMSE = zeros(rows,1);
    AfterMSE = zeros(rows,1);

    BeforePSNR = zeros(rows,1);
    AfterPSNR = zeros(rows,1);

    BeforeSSIM = zeros(rows,1);
    AfterSSIM = zeros(rows,1);

    DeltaPSNR = zeros(rows,1);
    DeltaSSIM = zeros(rows,1);

    Time_ms = zeros(rows,1);

    index = 0;

    for i = 1:height(metadata)

        id = sprintf('%06d', ...
            str2double(metadata.ID(i)));

        I = load_image(fullfile( ...
            datasetDir,'clean',[id '.png']));

        G = load_image(fullfile( ...
            datasetDir,'corrupted',[id '.png']));

        data = load(fullfile( ...
            datasetDir,'patterns',[id '.mat']), ...
            'p','meta');

        p = data.p;
        mode = char(data.meta.Mode);

        M = size(I,1);
        N = size(I,2);
        C = size(I,3);

        Mp = 2^nextpow2(M);
        Np = 2^nextpow2(N);

        % Known synthetic frequencies
        fx = p.u(:)/N;
        fy = p.v(:)/M;

        centers = [fx fy];

        % Basic spatial chirp approximation:
        % include initial, middle and final
        % local frequencies.
        if strcmpi(mode,'spatial')

            centers = [
                centers;
                (p.u(1)+p.chirpX)/N, ...
                (p.v(1)+p.chirpY)/M;
                (p.u(1)+2*p.chirpX)/N, ...
                (p.v(1)+2*p.chirpY)/M
            ];

        end

        % Wrap to normalized frequency interval
        centers = mod(centers+0.5,1)-0.5;

        radial = hypot( ...
            centers(:,1),centers(:,2));

        params.cutoff = max( ...
            0.005,0.8*min(radial));

        params.lowCutoff = params.cutoff;

        params.highCutoff = max( ...
            params.lowCutoff+0.005, ...
            1.2*max(radial));

        params.centers = centers;
        params.radius = 2/min(Mp,Np);

        params.order = 2;
        params.preserveDC = true;

        mseBefore = custom_mse(I,G);
        psnrBefore = custom_psnr(I,G);
        ssimBefore = custom_ssim(I,G);

        for t = 1:numel(types)

            for f = 1:numel(families)

                index = index+1;

                type = types{t};
                family = families{f};

                timer = tic;

                % Channel-specific notch masks
                % for Color Moire
                if strcmpi(mode,'color') && ...
                   strcmpi(type,'notchreject')

                    H = ones(Mp,Np,C);

                    for c = 1:C

                        channelParams = params;

                        channelParams.centers = ...
                            centers(c,:);

                        H(:,:,c) = ...
                            create_frequency_filter( ...
                            Mp,Np,type,family, ...
                            channelParams);

                    end

                else

                    H = create_frequency_filter( ...
                        Mp,Np,type,family,params);

                end

                [R,~] = ...
                    apply_frequency_filter(G,H);

                elapsed = toc(timer);

                ID(index) = string(id);
                Model(index) = string(mode);
                Family(index) = string(family);
                Filter(index) = string(type);

                BeforeMSE(index) = mseBefore;
                AfterMSE(index) = custom_mse(I,R);

                BeforePSNR(index) = psnrBefore;
                AfterPSNR(index) = custom_psnr(I,R);

                BeforeSSIM(index) = ssimBefore;
                AfterSSIM(index) = custom_ssim(I,R);

                DeltaPSNR(index) = ...
                    psnr_change(psnrBefore,AfterPSNR(index));

                DeltaSSIM(index) = ...
                    AfterSSIM(index)-ssimBefore;

                Time_ms(index) = elapsed*1000;

            end
        end

        fprintf('[%d/%d] %s | %s\n', ...
            i,height(metadata),id,mode);

    end

    results = table( ...
        ID,Model,Family,Filter, ...
        BeforeMSE,AfterMSE, ...
        BeforePSNR,AfterPSNR, ...
        BeforeSSIM,AfterSSIM, ...
        DeltaPSNR,DeltaSSIM,Time_ms);

    % Grouped evaluation
    summary = groupsummary( ...
        results, ...
        {'Model','Family','Filter'}, ...
        'mean', ...
        {'BeforeMSE','AfterMSE', ...
         'BeforePSNR','AfterPSNR', ...
         'BeforeSSIM','AfterSSIM', ...
         'DeltaPSNR','DeltaSSIM','Time_ms'});

    summary = sortrows(summary, ...
        'mean_DeltaPSNR','descend');

    % Export results
    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    resultDir = fullfile( ...
        projectRoot,'outputs','results');
    resultDir = create_experiment_directory(resultDir,mfilename);

    if ~isfolder(resultDir)
        mkdir(resultDir);
    end

    writetable(results,fullfile( ...
        resultDir,'classical_benchmark.csv'));

    writetable(summary,fullfile( ...
        resultDir,'classical_summary.csv'));

    fprintf('\nBenchmark completed.\n');
    fprintf('Total experiments: %d\n', ...
        height(results));

    disp(summary);

end
