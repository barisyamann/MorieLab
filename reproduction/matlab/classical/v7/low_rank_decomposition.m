function [F,history]=low_rank_decomposition(X,c)
% Two local priors. The TV model splits the structured layer by ADMM.
n=size(X,1);
center=mean(X,'all');
X=X-center;
if c.oriented
    gx=mean(diff(X,1,2).^2,'all'); gy=mean(diff(X,1,1).^2,'all');
    % Shear relative to the direction of lower gradient energy.
    if gy>gx, X=X.'; end
    for j=1:n, X(j,:)=circshift(X(j,:),-floor((j-1)/2)); end
end
M=zeros(size(X)); Z=M; U=M; F=X;
history=zeros(c.iterations,2);
for i=1:c.iterations
    oldM=M; oldZ=Z;
    if c.prior=="clean"
        F=v7_svt(X-M,c.rank*sqrt(n));
        M=fourier_shrink(X-F,c.sparse);
        history(i,:)=[norm(M-oldM,'fro'),0];
    else
        F=tv_prox(X-M,c.tv);
        M=v7_svt((X-F+c.rho*(Z-U))/(1+c.rho),c.rank*sqrt(n)/(1+c.rho));
        Z=fourier_shrink(M+U,c.sparse/c.rho);
        U=U+M-Z;
        history(i,:)=[norm(M-Z,'fro'),c.rho*norm(Z-oldZ,'fro')];
    end
    if max(history(i,:))<1e-5*sqrt(numel(X)), break, end
end
history=history(1:i,:);
% Recover the clean layer using the estimated structured correction.
F=X-M;
if c.oriented
    for j=1:n, F(j,:)=circshift(F(j,:),floor((j-1)/2)); end
    if gy>gx, F=F.'; end
end
F=F+center;
end

function R=fourier_shrink(X,t)
n=sqrt(numel(X));
F=custom_image_fft(X,'vectorized')/n;
F=F.*max(0,1-t./max(abs(F),eps));
F(1,1)=0;
R=real(custom_image_ifft(F*n,size(X),'vectorized'));
end

function R=tv_prox(X,lambda)
p=zeros(size(X)); q=p;
for i=1:8
    R=X+lambda*divergence(p,q);
    gx=[diff(R,1,2),zeros(size(R,1),1)];
    gy=[diff(R,1,1);zeros(1,size(R,2))];
    p=p+(.12/lambda)*gx; q=q+(.12/lambda)*gy;
    normPQ=max(1,hypot(p,q));
    p=p./normPQ; q=q./normPQ;
end
R=X+lambda*divergence(p,q);
end

function D=divergence(p,q)
D=p-[zeros(size(p,1),1),p(:,1:end-1)]+q-[zeros(1,size(q,2));q(1:end-1,:)];
end
