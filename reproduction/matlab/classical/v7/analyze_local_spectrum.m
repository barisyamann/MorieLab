function [coherence,periodicity,edge]=analyze_local_spectrum(X)
gx=[diff(X,1,2),zeros(size(X,1),1)];
gy=[diff(X,1,1);zeros(1,size(X,2))];
xx=v7_smooth(gx.^2,2); yy=v7_smooth(gy.^2,2); xy=v7_smooth(gx.*gy,2);
coherence=hypot(xx-yy,2*xy)./(xx+yy+1e-6);
edge=sqrt(xx+yy);
residual=X-v7_smooth(X,2);
power=v7_smooth(residual.^2,3);
periodicity=zeros(size(X));
for lag=[2 4 8]
    dy=residual([min((1:size(X,1))+lag,size(X,1))],:);
    dx=residual(:,[min((1:size(X,2))+lag,size(X,2))]);
    ny=sqrt(power.*v7_smooth(dy.^2,3))+1e-6;
    nx=sqrt(power.*v7_smooth(dx.^2,3))+1e-6;
    p=max(abs(v7_smooth(residual.*dy,3))./ny,abs(v7_smooth(residual.*dx,3))./nx);
    periodicity=max(periodicity,p);
end
periodicity=min(1,periodicity);
end
