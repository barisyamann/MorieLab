function R=v7_svt(X,threshold)
[U,S,V]=svd(X,'econ','vector');
keep=S>threshold;
R=(U(:,keep).*(S(keep).'-threshold))*V(:,keep).';
end
