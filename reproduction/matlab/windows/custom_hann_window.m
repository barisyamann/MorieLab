function w = custom_hann_window(n)
validateattributes(n,{'numeric'},{'scalar','integer','positive'});
if n <= 2
    w = ones(n,1);
else
    w = 0.5-0.5*cos(2*pi*(0:n-1)'/(n-1));
end
end
