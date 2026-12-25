function A = analyze_moire_spectrum(Fs,params)
[M,N] = size(Fs);
L = log1p(abs(Fs));
[~,~,~,~,radius] = custom_frequency_grid(M,N);
valid = radius >= params.minFrequency;
valid(floor(M/2)+1,floor(N/2)+1) = false;
windows = params.backgroundWindow;
if params.useMultiScale, windows = params.scales; end
[B,R,Z] = estimate_multiscale_background(L,valid,windows,params.scaleFusion);
radial = B;
radialStats = [];
if params.useRadialBackground
    [radial,radialStats] = estimate_radial_background(L);
    B = max(B,radial);
    R = L-B;
    Z = min(Z,normalize_spectral_residual(R,valid));
end
rm = conjugate_indices(M);
cm = conjugate_indices(N);
Z = (Z+Z(rm,cm))/2;
R = (R+R(rm,cm))/2;
A = struct('LogMagnitude',L,'Background',B,'RadialBackground',radial, ...
    'RadialStats',radialStats,'Residual',R,'Score',Z,'Valid',valid);
end
