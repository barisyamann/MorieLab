function R=wavelet_decomposition(X,c)
% Critically sampled three-scale Haar or residual binomial pyramid.
A=X;
levels=min(3,floor(log2(min(size(X)))));
bands=cell(levels,1); shapes=cell(levels,1);
for level=1:levels
    shapes{level}=size(A);
    if c.transform=="haar"
        [A,H,V,D]=v7_haar(A);
        bands{level}={H,V,D};
    else
        P=binomial(A);
        P=P(1:2:end,1:2:end);
        bands{level}={A-expand(P,size(A))};
        A=P;
    end
end
R=A;
for level=levels:-1:1
    B=bands{level};
    for i=1:numel(B)
        Y=B{i}; sm=v7_smooth(Y,1);
        noise=v7_smooth(abs(Y-sm),3)*1.4826;
        [~,p]=analyze_local_spectrum(Y);
        t=c.lambda*(noise+.001).*(.6+.8*p)*(1+.35*(level-1));
        a=abs(Y);
        if c.threshold=="firm"
            a=min(a,max(0,2*(a-t)));
        else
            a=max(0,a-t);
        end
        B{i}=sign(Y).*a;
    end
    if c.transform=="haar"
        R=v7_haar(R,B{:},shapes{level});
    else
        R=expand(R,shapes{level})+B{1};
    end
end
end

function R=expand(X,shape)
R=binomial(repelem(X,2,2));
R=R(1:shape(1),1:shape(2));
end

function R=binomial(X)
v=[1 4 6 4 1]/16;
X=X([1 1 1:end end end],[1 1 1:end end end]);
R=conv2(v',v,X,'valid');
end
