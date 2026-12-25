
function results = benchmark_clean_images(inputDir,params)

    % BENCHMARK_CLEAN_IMAGES
    % Measures unwanted changes to clean images.

    if nargin < 1
        inputDir = 'data/raw';
    end

    if nargin < 2
        params = adaptive_default_params();
    end

    if ~isfolder(inputDir)
        error('Input directory not found.');
    end

    extensions = { ...
        '*.png','*.jpg','*.jpeg', ...
        '*.tif','*.tiff','*.bmp'};

    files = [];

    for k = 1:numel(extensions)

        current = dir(fullfile( ...
            inputDir,extensions{k}));

        files = [files; current(:)];

    end

    if isempty(files)
        error('No images found.');
    end

    [~,order] = sort({files.name});
    files = files(order);

    count = numel(files);

    Image = strings(count,1);

    PeakPairs = zeros(count,1);
    MSE = zeros(count,1);
    PSNR = zeros(count,1);
    SSIM = zeros(count,1);

    MaxError = zeros(count,1);
    Time_ms = zeros(count,1);

    FalseDetection = false(count,1);
    Preserved = false(count,1);

    for i = 1:count

        path = fullfile( ...
            inputDir,files(i).name);

        I = load_image(path);

        % Consistent evaluation resolution
        M = size(I,1);
        N = size(I,2);

        cropM = min(M,256);
        cropN = min(N,256);

        row = floor((M-cropM)/2)+1;
        col = floor((N-cropN)/2)+1;

        I = I(row:row+cropM-1, ...
              col:col+cropN-1,:);

        [R,details] = ...
            adaptive_moire_filter(I,params);

        Image(i) = string(files(i).name);

        PeakPairs(i) = sum(details.PeakCount);

        MSE(i) = custom_mse(I,R);

        PSNR(i) = custom_psnr(I,R);

        SSIM(i) = custom_ssim(I,R);

        MaxError(i) = max(abs(I(:)-R(:)));

        Time_ms(i) = ...
            details.ExecutionTime*1000;

        FalseDetection(i) = ...
            PeakPairs(i)>0;

        Preserved(i) = ...
            MaxError(i)<=1e-10;

        fprintf('[%d/%d] %s | Peaks: %d\n', ...
            i,count,files(i).name,PeakPairs(i));

    end

    results = table( ...
        Image,PeakPairs,MSE,PSNR,SSIM, ...
        MaxError,Time_ms, ...
        FalseDetection,Preserved);

    fprintf('\nFalse detection rate: %.2f%%\n', ...
        100*mean(FalseDetection));

    fprintf('Strict preservation rate: %.2f%%\n', ...
        100*mean(Preserved));

    fprintf('Mean SSIM: %.8f\n',mean(SSIM));

    fprintf('Mean MSE: %.12e\n',mean(MSE));

    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    resultDir = fullfile( ...
        projectRoot,'outputs','results');
    resultDir = create_experiment_directory(resultDir,mfilename);

    if ~isfolder(resultDir)
        mkdir(resultDir);
    end

    writetable(results,fullfile( ...
        resultDir, ...
        ['clean_benchmark_' params.family '.csv']));

    disp(results);

end
