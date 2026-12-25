function R = weighted_overlap_add(X,n,overlap,processor)
% Reflect beyond the image. Positive synthesis windows cover each pixel.
[h,w,k]=size(X);
step=max(1,round(n*(1-overlap)));
pad=n-step;
paddedH=n+step*max(0,ceil((h+2*pad-n)/step));
paddedW=n+step*max(0,ceil((w+2*pad-n)/step));
rows=reflect((1:paddedH)-pad,h);
columns=reflect((1:paddedW)-pad,w);
P=X(rows,columns,:);
R=zeros(paddedH,paddedW,k);
mass=zeros(paddedH,paddedW);
z=sin(pi*((1:n)-.5)/n).^2;
weight=z.'*z;
for y=1:step:paddedH-n+1
    iy=y:y+n-1;
    for x=1:step:paddedW-n+1
        ix=x:x+n-1;
        R(iy,ix,:)=R(iy,ix,:)+weight.*processor(P(iy,ix,:));
        mass(iy,ix)=mass(iy,ix)+weight;
    end
end
R=R(pad+(1:h),pad+(1:w),:)./mass(pad+(1:h),pad+(1:w));
end

function i=reflect(i,n)
if n==1
    i(:)=1;
    return
end
i=1+min(mod(i-1,2*n-2),2*n-2-mod(i-1,2*n-2));
end
