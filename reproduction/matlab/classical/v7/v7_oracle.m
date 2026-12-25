function [R,H] = v7_oracle(X,Y,upper)
% Evaluation-only constrained real least-squares multiplier.
G=custom_image_fft(X,'vectorized');
F=custom_image_fft(Y,'vectorized');
P=abs(G).^2;
H=min(upper,max(0,real(F.*conj(G))./(P+1e-14*max(max(P,[],[1 2]),1))));
H=(H+H([1,end:-1:2],[1,end:-1:2],:))/2;
H(1,1,:)=1;
Z=custom_image_ifft(H.*G,size(X),'vectorized');
assert(max(abs(imag(Z)),[],'all')<1e-8);
R=min(1,max(0,real(Z)));
end
