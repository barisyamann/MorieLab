function R=v8_shift(X,dx,dy)
% Positive dx moves content right. Edge replication lies outside the common ROI.
[h,w,k]=size(X);
if dx==0 && dy==0, R=X; return, end
[xx,yy]=meshgrid(1:w,1:h);
xx=min(w,max(1,xx-dx)); yy=min(h,max(1,yy-dy));
R=zeros(size(X));
for j=1:k
    R(:,:,j)=interp2(X(:,:,j),xx,yy,'cubic');
end
end
