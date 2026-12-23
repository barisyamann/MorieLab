function X = custom_fft_cached(x)
% Scalar butterflies with a reused plan, for comparison with the vectorized path.
validateattributes(x,{'numeric'},{'vector','nonempty'});
p = custom_fft_plan(numel(x));
X = complex(double(x(p.Reverse)));
for k = 1:numel(p.Stages)
    stage = p.Stages{k};
    for j = 1:numel(stage.Even)
        even = stage.Even(j);
        odd = stage.Odd(j);
        rotated = stage.Twiddle(j)*X(odd);
        X(odd) = X(even)-rotated;
        X(even) = X(even)+rotated;
    end
end
end
