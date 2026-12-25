function Y = custom_rgb2ycbcr(I)
% Full-range BT.601 luma with centered chroma encoded in [0,1].
validateattributes(I,{'numeric'},{'real','finite','nonempty','>=',0,'<=',1});
assert(size(I,3)==3 && ndims(I)==3,'Expected an RGB image.');
I = double(I);
r = I(:,:,1); g = I(:,:,2); b = I(:,:,3);
y = 0.299*r+0.587*g+0.114*b;
Y = cat(3,y,0.5+(b-y)/1.772,0.5+(r-y)/1.402);
end
