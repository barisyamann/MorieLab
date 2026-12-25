function R=restore_moire_v8(I,c)
% Blind research candidate. Its only image argument is a corrupted RGB frame.
X=im2double(I);
assert(ndims(X)==3 && size(X,3)==3 && isreal(X) && all(isfinite(X(:))) ...
    && all(X(:)>=0 & X(:)<=1),'MoireLab:V8:InvalidInput','Expected one RGB image in [0,1].');
P=v7_color(X,false);
[structure,period,edge]=analyze_local_spectrum(P(:,:,1));
switch string(c.family)
    case "A"
        Q=background_candidate(P,c,period);
    case "B"
        Q=local_spectrum(P,c);
    case "C"
        Q=P;
        if c.haar
            old=v7_default_config("B");
            old.threshold="firm";
            for k=1+double(c.chroma):3
                Q(:,:,k)=wavelet_decomposition(P(:,:,k),old);
            end
        end
        Q=local_spectrum(Q,c);
    otherwise
        error('MoireLab:V8:UnknownFamily','Unknown V8 family.');
end
D=Q-P;
if c.chroma
    D(:,:,1)=.18*D(:,:,1);
else
    D(:,:,2:3)=0;
end
% Preserve global channel means prior to RGB clipping.
D=D-mean(D,[1 2]);
if c.edge
    D=D.*(1-.83*structure.*min(1,edge/.065));
end
D=v7_color(D,true);
D=min(c.maxCorrection,max(-c.maxCorrection,D));
R=min(1,max(0,X+D));
end

function Q=background_candidate(P,c,lumaPeriod)
Q=P;
L=P(:,:,1);
base=v7_smooth(L,c.radius);
scales=[max(2,round(c.radius/3)),c.radius,2*c.radius];
for k=1:3
    X=P(:,:,k);
    if c.background=="log" && k==1
        Z=log(max(.04,X));
        residual=exp(v7_smooth(Z,scales(1)))-exp(v7_smooth(Z,scales(3)));
    else
        local=v7_smooth(X,scales(1));
        distant=v7_smooth(local,scales(3));
        residual=local-distant;
        if c.background=="guided" && k~=1
            shared=guided_reconstruction(local,base,c.radius);
            residual=residual-(shared-v7_smooth(shared,scales(3)));
        end
    end
    scale=max(.008,1.4826*median(abs(residual-median(residual,'all')),'all'));
    [coherence,period]=analyze_local_spectrum(residual);
    gate=max(0,min(1,(abs(residual)/scale-1.25)/2.5)).*(.35+.65*period);
    if k~=1, gate=gate.*(1-.55*lumaPeriod); end
    gate=v7_smooth(gate.*(1-.35*coherence),3);
    Q(:,:,k)=X-c.lowStrength*gate.*residual;
end
end

function R=local_spectrum(P,c)
if c.window==0
    R=process(P,c);
else
    R=weighted_overlap_add(P,c.window,.5,@(X)process(X,c));
end
end

function R=process(X,c)
R=X;
planes=1:3;
if ~c.chroma, planes=1; end
for k=planes
    R(:,:,k)=v8_spectral_plane(X(:,:,k),c);
end
end
