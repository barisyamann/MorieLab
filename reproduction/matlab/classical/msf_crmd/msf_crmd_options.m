function opts = msf_crmd_options(varargin)
% MSF_CRMD_OPTIONS Default configuration for Multi-Scale Spectral-Guided
% Classical Real Moire Denoiser (MSF_CRMD).
%
% Options:
%   enable_photometric (logical, default false)
%       false -> MSF_CRMD_MoireOnly (pure zero-DC moire suppression)
%       true  -> MSF_CRMD_Full (Stage 1 moire + Stage 2 photometric/vignette)
%   fft_method (char/string, default 'vectorized')
%       Custom FFT backend passed to custom_fft2 / custom_ifft2.
%   adaptive_wiener (logical, default false)
%       Scale the frozen Wiener correction using local spectral evidence.
%   model_path (char/string, default '')
%       Path to frozen msf_crmd_model.json. Empty uses default project path.
%   photometric_model (char/string, default 'dc')
%       Stage 2 used when enable_photometric is true.
%       'dc'   -> original v2 global DC + local/vignette offset ridge
%       'tone' -> blind per-image tone curve + vignette field
%                 (outputs/msf_crmd/tone_curve/tone_curve_model.json)
%   tone_model_path (char/string, default '')
%       Path to tone_curve_model.json. Empty uses default project path.

opts = struct( ...
    'enable_photometric', false, ...
    'adaptive_wiener', false, ...
    'fft_method', 'vectorized', ...
    'model_path', '', ...
    'photometric_model', 'dc', ...
    'tone_model_path', '' ...
);

if mod(numel(varargin), 2) ~= 0
    error('MoireLab:MSF_CRMD:InvalidOptions', ...
        'Options must be specified as Name-Value pairs.');
end

for k = 1:2:numel(varargin)
    key = char(varargin{k});
    if ~isfield(opts, key)
        error('MoireLab:MSF_CRMD:UnknownOption', ...
            'Unknown MSF_CRMD option: %s', key);
    end
    opts.(key) = varargin{k + 1};
end
end
