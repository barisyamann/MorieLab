function Q=estimate_pattern_confidence(X,R,context,c)
C=v7_color(R,false);
energy=mean((X-R).^2,3);
[~,pOut]=analyze_local_spectrum(C(:,:,2)-C(:,:,3));
p=max(0,context.chromaPeriod-pOut);
d=X-R;
chromaResidual=(C(:,:,2)-C(:,:,3));
high=chromaResidual-v7_smooth(chromaResidual,2);
chromaGain=max(0,1-v7_smooth(high.^2,3)./(context.chromaPower+1e-6));
consistency=abs(v7_smooth(mean(d,3),2))./(sqrt(v7_smooth(energy,2))+1e-5);
spectral=(context.chromaPeriod+context.coarsePeriod)/2;
Q=(.25*spectral+.25*p+.35*chromaGain+.15*min(1,consistency)).*(.4+.6*context.edgeWeight);
Q=Q.*min(1,.06./(sqrt(v7_smooth(energy,2))+1e-5));
Q=min(1,max(0,(Q-c.confidenceThreshold)/(1-c.confidenceThreshold)));
Q=v7_smooth(Q,3);
end
