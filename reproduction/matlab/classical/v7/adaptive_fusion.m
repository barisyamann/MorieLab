function [R,W]=adaptive_fusion(X,candidates,Q)
% Normalize the proposed gains against mass 1. Residual mass is input.
Q=max(0,min(1,Q));
weights=Q./max(1,sum(Q,3));
W=cat(3,1-sum(weights,3),weights);
R=X;
for i=1:numel(candidates)
    R=R+weights(:,:,i).*(candidates{i}-X);
end
end
