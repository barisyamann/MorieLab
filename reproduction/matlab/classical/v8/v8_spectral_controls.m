function v8_spectral_controls()
[D,~,~,root]=v7_protocol();
out=fullfile(root,'outputs','classical_v8');
C=v8_configs(); C=C(5:8);
s=rng; cleanup=onCleanup(@()rng(s)); %#ok<NASGU>
rng(801);
n=128;
[x,y]=meshgrid(0:n-1);
noise=.45+.01*randn(n);
step=.3+.4*(x>=n/2);
truth=.45+.12*sin(2*pi*y/32);
periodic=truth+.07*cos(2*pi*(x+2*y)/16);
patterns={"WhiteNoise",noise;"Step",step;"Periodic",periodic};
rows=cell(numel(C)*size(patterns,1),1);
for j=1:numel(C)
    c=C(j);
    for k=1:size(patterns,1)
        X=patterns{k,2};
        [R,H,p]=v8_spectral_plane(X,c);
        p.MinGain=min(H,[],'all');
        p.GreaterThanOnePct=100*mean(H(:)>1+1e-10);
        p.MeanDrift=mean(R-X,'all');
        p.StdRatio=std(R(:))/std(X(:));
        p.MaxDeviation=max(abs(R-X),[],'all');
        p.PeriodicMSE=NaN;
        if k==3, p.PeriodicMSE=mean((R-truth).^2,'all'); end
        rows{(j-1)*size(patterns,1)+k}=[table(c.label,string(patterns{k,1}),c.cap, ...
            VariableNames={'Algorithm','Control','GainCap'}),struct2table(p,AsArray=true)];
    end
end
writetable(vertcat(rows{:}),fullfile(out,'spectral_controls.csv'));
rows=cell(height(D)*numel(C),1);
for j=1:height(D)
    rgb=im2double(imread(D.CorruptedPath(j)));
    P=v7_color(rgb,false); X=P(65:192,65:192,2);
    for k=1:numel(C)
        c=C(k);
        [~,H,p]=v8_spectral_plane(X,c);
        p.GreaterThanOnePct=100*mean(H(:)>1+1e-10);
        p.MeanPositiveGain=mean(max(0,H(:)-1));
        p.RelativeBoostEnergy=boost_energy(H,X);
        rows{(j-1)*numel(C)+k}=[D(j,["ID","SourceID","SceneID"]), ...
            table(c.label,c.cap,VariableNames={'Algorithm','GainCap'}),struct2table(p,AsArray=true)];
    end
end
writetable(vertcat(rows{:}),fullfile(out,'real_gain_diagnostics.csv'));
end

function q=boost_energy(H,X)
F=custom_image_fft(X,'vectorized'); F(1,1)=0;
q=norm(F(:).*max(0,H(:)-1))/max(norm(F(:)),eps);
end
