function [A,H,V,D]=v7_haar(X,H,V,D,shape)
if nargin==1
    X=X([1:end,repmat(size(X,1),1,mod(size(X,1),2))], ...
        [1:end,repmat(size(X,2),1,mod(size(X,2),2))]);
    a=X(1:2:end,1:2:end); b=X(2:2:end,1:2:end);
    c=X(1:2:end,2:2:end); d=X(2:2:end,2:2:end);
    A=(a+b+c+d)/2; H=(a-b+c-d)/2;
    V=(a+b-c-d)/2; D=(a-b-c+d)/2;
else
    A=zeros(2*size(X,1),2*size(X,2));
    A(1:2:end,1:2:end)=(X+H+V+D)/2;
    A(2:2:end,1:2:end)=(X-H+V-D)/2;
    A(1:2:end,2:2:end)=(X+H-V-D)/2;
    A(2:2:end,2:2:end)=(X-H-V+D)/2;
    A=A(1:shape(1),1:shape(2));
end
end
