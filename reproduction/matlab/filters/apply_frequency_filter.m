
function [R, details] = apply_frequency_filter(G, H)
    % APPLY_FREQUENCY_FILTER
    % Applies centered frequency masks.
    % Supports shared and per-channel masks.

    G = double(G);

    if isempty(G) || ~isreal(G) || ...
       ndims(G) > 3 || ...
       any(~isfinite(G(:))) || ...
       any(G(:) < 0) || any(G(:) > 1)

        error('Invalid normalized image.');
    end

    timer = tic;
    [F,originalSize] = custom_image_fft(G);
    [R,details] = apply_filter_to_spectrum(custom_fftshift2(F),H,originalSize,'iterative');
    details.ExecutionTime = toc(timer);
end
