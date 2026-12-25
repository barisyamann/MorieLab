function [R,H]=v8_bounded_phase_oracle(X,Y,upper,angleLimit)
% Evaluation only. Optimize a real amplitude after projecting the phase.
G=custom_image_fft(X,'vectorized');
F=custom_image_fft(Y,'vectorized');
P=abs(G).^2;
correlation=F.*conj(G);
phase=min(angleLimit,max(-angleLimit,angle(correlation)));
rows=[1,size(G,1):-1:2]; cols=[1,size(G,2):-1:2];
% Self-conjugate bins and phase-wrap ties must allow a real inverse.
phase=(phase-phase(rows,cols,:))/2;
amp=max(0,min(upper,real(correlation.*exp(-1i*phase))./ ...
    (P+1e-14*max(max(P,[],[1 2]),1))));
H=amp.*exp(1i*phase);
H=(H+conj(H(rows,cols,:)))/2;
H(1,1,:)=1;
Z=custom_image_ifft(G.*H,size(X),'vectorized');
assert(max(abs(imag(Z)),[],'all')<1e-8);
R=min(1,max(0,real(Z)));
end
