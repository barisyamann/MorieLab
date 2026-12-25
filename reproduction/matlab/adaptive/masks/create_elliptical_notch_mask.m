function H = create_elliptical_notch_mask(M,N,regions,params)
% Frequencies use cycles/pixel, ellipse widths use FFT bins, angle uses radians.
[~,~,FX,FY] = custom_frequency_grid(M,N);
rm = conjugate_indices(M);
cm = conjugate_indices(N);
depth = zeros(M,N);
for k = 1:numel(regions)
    region = regions(k);
    if strcmp(params.maskType,'region') && isfield(region,'Indices')
        lobe = zeros(M,N);
        lobe(region.Indices) = region.Weights;
        smoother = [1 2 1]/4;
        lobe = smoother(1)*circshift(lobe,[1 0])+smoother(2)*lobe+smoother(3)*circshift(lobe,[-1 0]);
        lobe = smoother(1)*circshift(lobe,[0 1])+smoother(2)*lobe+smoother(3)*circshift(lobe,[0 -1]);
        lobe = lobe/max(max(lobe(:)),eps);
    else
        dx = (mod(FX-region.FrequencyX+0.5,1)-0.5)*N;
        dy = (mod(FY-region.FrequencyY+0.5,1)-0.5)*M;
        co = cos(region.Orientation); si = sin(region.Orientation);
        major = region.SigmaX;
        if strcmp(params.maskType,'directional')
            major = min(params.maxWidthBins,max(major,2*region.SigmaY));
        end
        d = hypot((co*dx+si*dy)/major,(-si*dx+co*dy)/region.SigmaY);
        lobe = lowpass_response(d,1,params.family,params.order);
    end
    % Strongest response wins, including overlaps with a conjugate lobe.
    depth = max(depth,region.Strength*max(lobe,lobe(rm,cm)));
end
H = min(1,max(0,1-depth));
H(floor(M/2)+1,floor(N/2)+1) = 1;
end
