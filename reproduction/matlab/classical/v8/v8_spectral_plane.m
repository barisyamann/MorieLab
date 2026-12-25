function [R,H,info]=v8_spectral_plane(X,c)
% Blind gain from robust radial background, directional evidence and SNR.
F=custom_image_fft(X,'vectorized');
[n,m]=size(F);
[bins,r,sectors]=geometry(n,m);
Z=abs(F).^2/(n*m);
Z(1,1)=0;
ringCount=max(bins,[],'all');
radialMedian=accumarray(bins(:),Z(:),[ringCount 1],@median);
background=radialMedian(bins);
directionEvidence=.35*ones(n,m);
if c.direction
    locations=[bins(:),sectors(:)];
    count=accumarray(locations,1,[ringCount 8]);
    power=accumarray(locations,Z(:),[ringCount 8])./max(count,1);
    relative=power./max(median(power,2),eps);
    sectorWeight=min(1,max(0,(relative-1)/6));
    directionEvidence=sectorWeight(sub2ind(size(sectorWeight),bins,sectors));
end
near=(circshift(Z,[1,0])+circshift(Z,[-1,0])+circshift(Z,[0,1])+circshift(Z,[0,-1]))/4;
noise=max(median(Z(r>.35),'all'),1e-10);
% A soft gate ties all corrections to periodic bands with above-noise support.
snr=max(0,min(1,(background/noise-2)/10));
band=min(1,max(0,(r-.025)/.055)).*min(1,max(0,(.34-r)/.12));
spike=min(1,max(0,(Z./max(background,noise)-7)/25));
continuity=min(1,near./max(background,noise)/3);
gap=min(1,max(0,(background-Z)./max(background,noise)));
atten=c.spectralStrength*band.*spike.*directionEvidence;
boost=(c.cap-1)*band.*snr.*gap.*continuity.*directionEvidence;
H=1-atten+boost;
iy=[1,n:-1:2]; ix=[1,m:-1:2];
H=(H+H(iy,ix))/2;
H(1,1)=1;
scale=min(1,c.energyLimit*norm(F(r>0))/max(norm((H(r>0)-1).*F(r>0)),eps));
H=1+scale*(H-1);
W=custom_image_ifft(F.*H,size(X),'vectorized');
peakScale=min(1,.055/max(max(abs(real(W)-X),[],'all'),eps));
H=1+peakScale*(H-1);
W=X+peakScale*(W-X);
info=struct('Imaginary',max(abs(imag(W)),[],'all'),'RelativeACCorrection', ...
    norm((H(r>0)-1).*F(r>0))/max(norm(F(r>0)),eps),'PeakGain',max(H,[],'all'));
R=real(W);
end

function [b,r,s]=geometry(h,w)
persistent store
if isempty(store), store=containers.Map; end
key=sprintf('%dx%d',h,w);
if ~isKey(store,key)
    [y,x]=ndgrid(ifftshift((-h/2:h/2-1)/h),ifftshift((-w/2:w/2-1)/w));
    r=hypot(x,y);
    b=1+floor(r/.035);
    theta=mod(atan2(y,x),pi);
    s=min(8,1+floor(8*theta/pi));
    store(key)={b,r,s};
else
    value=store(key);
    [b,r,s]=value{:};
end
end
