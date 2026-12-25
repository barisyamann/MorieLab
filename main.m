function varargout = main(task, varargin)
% MAIN  Entry point of the MoireLab classical method (MSF_CRMD, MATLAB).
%
%   main('demo')                 our own FFT + MSF_CRMD on a sample TIP2018 image
%   main('demo', name)           another sample (data/tip2018_sample/png/input/<name>.png)
%   main('tests')                unit tests: DFT, FFT, 2-D FFT, MSF_CRMD
%   main('tip2018', inDir, outRoot)       MSF_CRMD on the 256x256 PNG inputs of a folder
%   R = main('restore', I)       one image (RGB, uint8 or [0,1]); default mode: Fourier + colour
%
% The CNN and the hybrid model are in Python: python main.py
setup();
if nargin < 1
    task = 'demo';
end
switch lower(task)
    case 'demo'
        [varargout{1:nargout}] = demo_classical(varargin{:});
    case 'tests'
        root = fileparts(mfilename('fullpath'));
        files = fullfile(root, 'tests', 'matlab', {'test_custom_dft.m', 'test_custom_fft.m', 'test_custom_fft2.m'});
        r = runtests(files);                                 % DFT / FFT / 2-D FFT (matlab.unittest)
        disp(table(r));
        m = test_msf_crmd();                                 % MSF_CRMD (its own test list)
        assert(all([r.Passed]) && all([m.Passed]), 'MoireLab:tests', 'A test failed.');
        fprintf('\nAll MATLAB tests passed: %d FFT tests + %d MSF_CRMD tests.\n', numel(r), numel(m));
        if nargout, varargout{1} = r; end
    case 'tip2018'
        run_msf_crmd_tip2018(varargin{:});
    case 'restore'
        opts = msf_crmd_options('enable_photometric', true, 'photometric_model', 'dc');
        varargout{1} = msf_crmd_restore(varargin{1}, msf_crmd_load_model(), opts);
    otherwise
        error('MoireLab:main', 'Unknown task: %s (demo | tests | tip2018 | restore)', task);
end
end
