function varargout = main(task, varargin)
% MAIN  MoireLab klasik yöntem (MSF_CRMD, MATLAB) giriş noktası.
%
%   main('demo')                 örnek bir TIP2018 görüntüsünde kendi FFT'miz + MSF_CRMD
%   main('demo', ad)             başka bir örnek (data/tip2018_sample/png/input/<ad>.png)
%   main('tests')                birim testleri: DFT, FFT, 2-B FFT, MSF_CRMD
%   main('tip2018', inDir, outRoot)       bir klasördeki 256x256 PNG girdilerinde MSF_CRMD
%   R = main('restore', I)       tek görüntü (RGB, uint8 ya da [0,1]); varsayılan mod: Fourier + renk
%
% CNN ve hibrit model Python'dadır: python main.py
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
        r = runtests(files);                                 % DFT / FFT / 2-B FFT (matlab.unittest)
        disp(table(r));
        m = test_msf_crmd();                                 % MSF_CRMD (kendi test listesi)
        assert(all([r.Passed]) && all([m.Passed]), 'MoireLab:tests', 'Testlerden biri geçmedi.');
        fprintf('\nBütün MATLAB testleri geçti: %d FFT testi + %d MSF_CRMD testi.\n', numel(r), numel(m));
        if nargout, varargout{1} = r; end
    case 'tip2018'
        run_msf_crmd_tip2018(varargin{:});
    case 'restore'
        opts = msf_crmd_options('enable_photometric', true, 'photometric_model', 'dc');
        varargout{1} = msf_crmd_restore(varargin{1}, msf_crmd_load_model(), opts);
    otherwise
        error('MoireLab:main', 'Bilinmeyen görev: %s (demo | tests | tip2018 | restore)', task);
end
end
