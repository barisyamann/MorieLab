function I = custom_ycbcr2rgb(Y)
validateattributes(Y,{'numeric'},{'real','finite','nonempty'});
assert(size(Y,3)==3 && ndims(Y)==3,'Expected a YCbCr image.');
y = Y(:,:,1);
r = y+1.402*(Y(:,:,3)-0.5);
b = y+1.772*(Y(:,:,2)-0.5);
g = (y-0.299*r-0.114*b)/0.587;
I = cat(3,r,g,b);
end
