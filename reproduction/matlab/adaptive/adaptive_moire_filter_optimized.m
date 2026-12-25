function [R,details] = adaptive_moire_filter_optimized(G,params,Fs,sweepIndex)
if nargin < 2, params = adaptive_default_params(); end
if nargin < 3, Fs = []; end
if nargin < 4, sweepIndex = []; end
[R,details] = adaptive_moire_filter(G,params,'vectorized',Fs,sweepIndex);
end
