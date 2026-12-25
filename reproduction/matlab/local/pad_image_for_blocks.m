function [padded,layout] = pad_image_for_blocks(I,b,overlap)
validateattributes(b,{'numeric'},{'scalar','integer','>=',4});
validateattributes(overlap,{'numeric'},{'scalar','finite','>=',0,'<',1});
margin = floor(b/2);
% A zero Hann endpoint needs at least one interior sample from a neighbor.
step = min(b-2,max(1,round(b*(1-overlap))));
H = size(I,1); W = size(I,2);
rows = 1:step:1+step*ceil((H+2*margin-b)/step);
cols = 1:step:1+step*ceil((W+2*margin-b)/step);
padded = I(reflect((1:rows(end)+b-1)-margin,H), ...
    reflect((1:cols(end)+b-1)-margin,W),:);
[x,y] = meshgrid(cols,rows);
layout = struct('Coordinates',[y(:),x(:)],'Rows',margin+(1:H), ...
    'Columns',margin+(1:W),'Padding', ...
    [margin,size(padded,1)-margin-H,margin,size(padded,2)-margin-W], ...
    'BlockSize',b,'Step',step);
end

function index = reflect(index,n)
index = mod(index-1,2*n)+1;
index = min(index,2*n+1-index);
end
