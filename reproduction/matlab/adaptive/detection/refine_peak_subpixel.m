function [dy,dx] = refine_peak_subpixel(L,row,col)
[M,N] = size(L);
vertical = mod(row-1+[-1 0 1],M)+1;
horizontal = mod(col-1+[-1 0 1],N)+1;
dy = vertex(L(vertical,col));
dx = vertex(L(row,horizontal));
end

function delta = vertex(v)
curvature = v(1)-2*v(2)+v(3);
delta = 0;
if curvature < -1e-10
    test = 0.5*(v(1)-v(3))/curvature;
    if abs(test)<=0.5 && isfinite(test), delta = test; end
end
end
