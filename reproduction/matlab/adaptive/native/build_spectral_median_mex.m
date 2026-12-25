function build_spectral_median_mex()
% Optional native implementation of the exact MATLAB periodic median.
folder = fileparts(mfilename('fullpath'));
mex('-R2018a','-outdir',folder,fullfile(folder,'spectral_median_mex.c'));
end
