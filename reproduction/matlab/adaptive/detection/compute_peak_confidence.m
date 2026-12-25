function confidence = compute_peak_confidence(analysis,score,alpha)
% Bounded heuristic combining robust residual, radial novelty and prominence.
residual = max(analysis.Residual,0);
radial = max(analysis.LogMagnitude-analysis.RadialBackground,0);
neighbor = (circshift(residual,[0 1])+circshift(residual,[0 -1]) ...
    +circshift(residual,[1 0])+circshift(residual,[-1 0]))/4;
prominence = min(1,max(residual-neighbor,0)./max(residual,eps));
evidence = max(score,0)./(max(score,0)+max(alpha,eps));
confidence = evidence.*(0.45+0.25*tanh(residual)+0.15*tanh(radial)+0.15*prominence);
confidence(~analysis.Valid) = 0;
end
