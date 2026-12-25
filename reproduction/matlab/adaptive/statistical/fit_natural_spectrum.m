function [background,model] = fit_natural_spectrum(power,radius)
% Robust radial power-law fit. Rings have equal weight before robust fitting.
validateattributes(power,{'numeric'},{'2d','real','finite','nonnegative','nonempty'});
if nargin < 2
    [~,~,~,~,radius] = custom_frequency_grid(size(power,1),size(power,2));
end
assert(isequal(size(radius),size(power)),'Radius and power dimensions differ.');
scale = min(size(power));
offset = 1/scale;
valid = radius>0;
nonDC = power(valid);
scalePower = max([0;nonDC]);
floorPower = max(realmin,scalePower*1e-12);
rings = round(radius(valid)*scale)+1;
if isempty(rings)
    ringPower = [];
    ringRadius = [];
else
    ringPower = accumarray(rings,nonDC,[],@median,NaN);
    ringRadius = accumarray(rings,radius(valid),[],@median,NaN);
end
usable = ringPower>floorPower & ringRadius>=1/scale & ringRadius<=0.5;
x = log(ringRadius(usable)+offset);
y = log(ringPower(usable)+floorPower);
model = struct('C',0,'Beta',0,'RadiusOffset',offset,'PowerFloor',floorPower, ...
    'FitAvailable',numel(x)>=3,'RingsUsed',numel(x));
background = zeros(size(power));
if ~model.FitAvailable, return; end

% Initialize from pairwise slopes so a single outlying ring cannot drive the fit.
dx = x-x.';
dy = y-y.';
different = triu(true(numel(x)),1) & abs(dx)>1e-12;
slope = median(dy(different)./dx(different));
coef = [median(y-slope*x); slope];
design = [ones(size(x)) x];
for iteration = 1:6
    residual = y-design*coef;
    center = median(residual);
    sigma = max(1.4826*median(abs(residual-center)),0.05);
    weights = sqrt(min(1,(1.345*sigma)./max(abs(residual-center),eps)));
    coef = (design.*weights)\(weights.*y);
end
model.Beta = min(6,max(0,-coef(2)));
logC = median(y+model.Beta*x);
model.C = exp(min(log(realmax),logC));
background(valid) = exp(min(log(realmax),logC-model.Beta*log(radius(valid)+offset)));
end
