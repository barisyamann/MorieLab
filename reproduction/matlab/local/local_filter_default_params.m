function params = local_filter_default_params()
% A local Hann block uses one spectral background scale by default.
params = advanced_moire_params();
params.useMultiScale = false;
params.useRadialBackground = false;
params.maskType = 'elliptical';
end
