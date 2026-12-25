
function H = create_adaptive_notch_mask( ...
    M,N,peaks,params)

% CREATE_ADAPTIVE_NOTCH_MASK
% Creates a symmetric adaptive notch mask.

if nargin < 4
    params = adaptive_default_params();
end

[~,~,FX,FY,~] = ...
    custom_frequency_grid(M,N);

H = ones(M,N);

for k = 1:numel(peaks)

    fx0 = peaks(k).FrequencyX;
    fy0 = peaks(k).FrequencyY;

    width = peaks(k).Width;

    strength = peaks(k).Strength;

    validateattributes(width, ...
        {'numeric'}, ...
        {'scalar','real','finite','positive'});

    validateattributes(strength, ...
        {'numeric'}, ...
        {'scalar','real','finite', ...
        '>=',0,'<=',1});

    % Circular distance to positive peak
    dxPlus = mod( ...
        FX-fx0+0.5,1)-0.5;

    dyPlus = mod( ...
        FY-fy0+0.5,1)-0.5;

    Dplus = hypot(dxPlus,dyPlus);

    % Circular distance to conjugate peak
    dxMinus = mod( ...
        FX+fx0+0.5,1)-0.5;

    dyMinus = mod( ...
        FY+fy0+0.5,1)-0.5;

    Dminus = hypot(dxMinus,dyMinus);

    % Adaptive notch responses
    Hplus = 1-strength* ...
        lowpass_response( ...
        Dplus,width, ...
        params.family,params.order);

    Hminus = 1-strength* ...
        lowpass_response( ...
        Dminus,width, ...
        params.family,params.order);

    % Check for self-conjugate frequencies
    dx = mod(2*fx0+0.5,1)-0.5;
    dy = mod(2*fy0+0.5,1)-0.5;

    if abs(dx) < 1e-12 && ...
            abs(dy) < 1e-12

        H = H.*Hplus;

    else

        H = H.*Hplus.*Hminus;

    end

end

if params.preserveDC

    H(floor(M/2)+1, ...
        floor(N/2)+1) = 1;

end

H = min(max(H,0),1);

end
