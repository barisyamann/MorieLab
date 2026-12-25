function X = custom_fft_vectorized(x,useCache)
% Transform columns in parallel using vectorized radix-2 butterflies.
if nargin < 2, useCache = true; end
validateattributes(x,{'numeric'},{'2d','nonempty'});
plan = custom_fft_plan(size(x,1),useCache);
X = complex(double(x(plan.Reverse,:)));
for k = 1:numel(plan.Stages)
    stage = plan.Stages{k};
    even = X(stage.Even,:);
    rotated = stage.Twiddle.*X(stage.Odd,:);
    X(stage.Even,:) = even+rotated;
    X(stage.Odd,:) = even-rotated;
end
end
