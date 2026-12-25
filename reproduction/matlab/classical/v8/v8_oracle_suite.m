function [names,R,p]=v8_oracle_suite(X,Y)
% Evaluation-only per-patch fits. No call from blind restoration.
assert(isequal(size(X),size(Y)));
I=@(A)A(6:end-5,6:end-5,:);
Z=I(X); T=I(Y);
mz=mean(Z,[1 2]); mt=mean(T,[1 2]);
centered=Z-mz;
gain=sum(centered.*(T-mt),[1 2])./max(sum(centered.^2,[1 2]),1e-12);
gain=min(3,max(.25,gain));
offset=mt-gain.*mz;
[mat,bias]=fit_color(Z,T);
gamma=fminbnd(@(a)mean((Z.^a-T).^2,'all'),.4,2.5,optimset('TolX',1e-5));
[dx,dy,c0,c1]=v8_estimate_shift(X,Y);
shifted=clip(v8_shift(X,dx,dy));
[newMat,newBias]=fit_color(I(shifted),T);
P=apply_color(X,mat,bias);
names=["O0_Identity","O1_Offset","O2_Affine","O3_Color","O4_Gamma","O5_Translation", ...
    "O6_Color_Translation","O7_Color_Attenuation","O8_Color_Amplification", ...
    "O9_Color_Phase30","Phase15","Phase60","Color_Cap125","Color_Cap150","ShiftRoundtrip"];
R={X,clip(X+mt-mz),clip(X.*gain+offset),P,clip(X.^gamma),shifted, ...
   apply_color(shifted,newMat,newBias),v7_oracle(P,Y,1),v7_oracle(P,Y,2), ...
   v8_bounded_phase_oracle(P,Y,2,pi/6),v8_bounded_phase_oracle(P,Y,2,pi/12), ...
   v8_bounded_phase_oracle(P,Y,2,pi/3),v7_oracle(P,Y,1.25),v7_oracle(P,Y,1.5), ...
   clip(v8_shift(shifted,-dx,-dy))};
p=struct('dx',dx,'dy',dy,'GradientObjectiveBefore',c0,'GradientObjectiveAfter',c1,'Gamma',gamma, ...
    'GainR',gain(1),'GainG',gain(2),'GainB',gain(3),'OffsetR',mt(1)-mz(1), ...
    'OffsetG',mt(2)-mz(2),'OffsetB',mt(3)-mz(3),'AffineBiasR',offset(1),'AffineBiasG',offset(2), ...
    'AffineBiasB',offset(3),'ColorMatrix',string(mat2str(mat,8)),'ColorBias',string(mat2str(bias,8)), ...
    'ColorOffdiagNorm',norm(mat-diag(diag(mat)),'fro'));
end

function [M,b]=fit_color(X,Y)
X=reshape(X,[],3); Y=reshape(Y,[],3);
mx=mean(X); my=mean(Y);
A=X-mx; B=Y-my;
lambda=.002*size(A,1);
M=(A.'*A+lambda*eye(3))\(A.'*B+lambda*eye(3));
b=my-mx*M;
end

function R=apply_color(X,M,b)
R=clip(reshape(reshape(X,[],3)*M+b,size(X)));
end

function R=clip(X)
R=min(1,max(0,X));
end
