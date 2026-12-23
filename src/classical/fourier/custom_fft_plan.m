function [plan,hit] = custom_fft_plan(n,useCache)
% Radix-2 plan with bounded LRU storage.
persistent sizes plans
if nargin < 2, useCache = true; end
validateattributes(n,{'numeric'},{'integer','positive','scalar','finite'});
assert(2^nextpow2(n)==n,'FFT length must be a power of two.');
idx = find(sizes==n,1);
hit = useCache && ~isempty(idx);
if hit
    plan = plans{idx};
    sizes(idx) = [];
    plans(idx) = [];
else
    reversed = 0;
    for bits = 1:log2(n)
        reversed = [2*reversed, 2*reversed+1];
    end
    plan.Reverse = reversed+1;
    plan.Stages = cell(log2(n),1);
    for stage = 1:log2(n)
        half = 2^(stage-1);
        theta = 2*pi*(0:half-1)'/(2*half);
        even = (1:half)' + (0:2*half:n-1);
        plan.Stages{stage} = struct('Even',even(:),'Odd',even(:)+half, ...
            'Twiddle',repmat(complex(cos(theta),-sin(theta)),n/(2*half),1));
    end
end
if useCache && n <= 8192
    if isempty(sizes), plans = {}; end
    sizes = [n sizes];
    plans = [{plan} plans];
    sizes = sizes(1:min(6,end));
    plans = plans(1:min(6,end));
end
end
