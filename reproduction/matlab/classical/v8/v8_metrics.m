function m=v8_metrics(R,Y,spectral)
% Full-reference measurements for evaluation only.
D=R-Y;
C=D-mean(D,[1 2]);
linear=v7_color(D,false);
L=v7_color(R,false); L=L(:,:,1);
G=v7_color(Y,false); G=G(:,:,1);
rd=L-v7_smooth(L,1); yd=G-v7_smooth(G,1);
m=struct('PSNR',custom_psnr(Y,R),'SSIM',custom_ssim(Y,R), ...
    'MSE',mean(D.^2,'all'),'MAE',mean(abs(D),'all'), ...
    'CenteredMSE',mean(C.^2,'all'),'CenteredPSNR',-10*log10(mean(C.^2,'all')), ...
    'GradientRMSE',sqrt((mean(diff(L-G,1,1).^2,'all')+mean(diff(L-G,1,2).^2,'all'))/2), ...
    'ChromaRMSE',sqrt(mean(linear(:,:,2:3).^2,'all')), ...
    'HighFrequencyRatio',(norm(rd(:))+eps)/(norm(yd(:))+eps), ...
    'HighFrequencyRMSE',sqrt(mean((rd-yd).^2,'all')));
if spectral
    P=sum(abs(custom_image_fft(D,'vectorized')).^2,3);
    [h,w]=size(P);
    [fy,fx]=ndgrid(ifftshift((-floor(h/2):ceil(h/2)-1)/h), ...
        ifftshift((-floor(w/2):ceil(w/2)-1)/w));
    r=hypot(fy,fx);
    total=sum(P,'all');
    names=["DC","Below0015","Low","Mid","High"];
    ranges={r==0,r>0&r<.015,r>=.015&r<.08,r>=.08&r<.22,r>=.22};
    for i=1:numel(names)
        m.("Spectrum"+names(i))=sum(P(ranges{i}))/max(total,eps);
    end
    ac=P(r>0)/max(sum(P(r>0)),eps);
    sorted=sort(ac,'descend');
    m.SpectrumTop16AC=sum(sorted(1:min(16,numel(sorted))));
    m.SpectrumEntropyAC=-sum(ac.*log(max(ac,eps)))/log(numel(ac));
end
end
