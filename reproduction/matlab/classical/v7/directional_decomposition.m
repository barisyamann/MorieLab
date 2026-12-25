function [R,score]=directional_decomposition(X,c)
% Broad, antipodally symmetric raised-cosine sectors with radial limits.
n=size(X,1);
persistent grids
if isempty(grids), grids=cell(1,9); end
key=round(log2(n))+1;
if isempty(grids{key})
    [y,x]=ndgrid(ifftshift((-n/2:n/2-1)/n));
    theta=atan2(y,x);
    radius=hypot(x,y);
    sectors=max(0,cos(2*(theta-reshape((0:7)*pi/8,1,1,8)))).^4;
    annulus=min(1,max(0,(radius-.018)/.08)).*min(1,max(0,(.46-radius)/.12));
    grids{key}=struct('sectors',sectors,'annulus',annulus,'hann',sin(pi*((1:n)-.5)/n).^2);
end
g=grids{key};
F=custom_image_fft((X-mean(X,'all')).*(g.hann.'*g.hann),'vectorized');
P=abs(F).^2.*g.annulus;
rates=reshape(sum(P.*g.sectors,[1 2])./sum(g.sectors,[1 2]),1,[]);
score=max(0,min(1,(rates./max(median(rates),eps)-1)/3));
attenuation=max(g.sectors.*reshape(score,1,1,[]),[],3).*g.annulus;
[coherence,periodicity,edge]=analyze_local_spectrum(X);
edgeProtection=1-.7*coherence.*min(1,edge/.1);
consistency=.4+.6*periodicity;
Z=custom_image_fft(X,'vectorized');
attenuation=(attenuation+attenuation([1,end:-1:2],[1,end:-1:2]))/2;
R=X-edgeProtection.*consistency.*real(custom_image_ifft(Z.*attenuation,size(X),'vectorized'));
end
