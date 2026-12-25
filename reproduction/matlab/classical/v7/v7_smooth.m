function Y=v7_smooth(X,r)
% Replicated boundary, fixed-mass separable box implemented with prefix sums.
X=X([ones(1,r),1:end,repmat(size(X,1),1,r)], ...
    [ones(1,r),1:end,repmat(size(X,2),1,r)],:);
S=cumsum(cat(1,zeros(1,size(X,2),size(X,3)),X),1);
Y=(S(2*r+2:end,:,:)-S(1:end-(2*r+1),:,:))/(2*r+1);
S=cumsum(cat(2,zeros(size(Y,1),1,size(Y,3)),Y),2);
Y=(S(:,2*r+2:end,:)-S(:,1:end-(2*r+1),:))/(2*r+1);
end
