function [R,details]=restore_moire_v7(I,c)
% Public RGB-only inference entry point. Configuration must be held fixed.
validateattributes(I,{'numeric','logical'},{'real','finite','nonempty'});
X=im2double(I);
assert(ndims(X)==3 && size(X,3)==3 && all(X(:)>=0 & X(:)<=1), ...
    'MoireLab:V7:InvalidInput','V7 requires a single normalized or integer RGB image.');
if nargin<2
    root=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    path=fullfile(root,'outputs','classical_v7','final_report','final_v7_config.json');
    c=jsondecode(fileread(path)); c=c.Final;
end
context=make_context(X);
if string(c.family)=="D"
    candidates=cell(1,numel(c.branches));
    Q=zeros(size(X,1),size(X,2),numel(c.branches));
    for i=1:numel(c.branches)
        candidates{i}=branch(X,c.branches(i),context);
        Q(:,:,i)=1/numel(c.branches);
        if c.gate
            Q(:,:,i)=estimate_pattern_confidence(X,candidates{i},context,c);
        end
    end
    [R,W]=adaptive_fusion(X,candidates,Q);
    details=struct('Weights',W);
else
    R=branch(X,c,context);
    details=struct('Weights',[]);
end
end

function a=make_context(X)
C=v7_color(X,false);
[coherence,p,e]=analyze_local_spectrum(C(:,:,1));
z=C(:,:,2)-C(:,:,3);
[~,chroma]=analyze_local_spectrum(z);
[~,coarse]=analyze_local_spectrum(v7_smooth(z,2));
high=z-v7_smooth(z,2);
rho=v7_smooth((C(:,:,2)-v7_smooth(C(:,:,2),2)).*(C(:,:,3)-v7_smooth(C(:,:,3),2)),3);
cross=min(1,abs(rho)./(v7_smooth(high.^2,3)+2*abs(rho)+1e-6)*2);
a=struct('edgeWeight',1-.85*coherence.*min(1,e/.10),'lumaPeriod',p,'chromaPeriod',chroma, ...
    'coarsePeriod',coarse,'chromaPower',v7_smooth(high.^2,3),'luma',C(:,:,1),'cross',cross);
end

function R=branch(X,c,a)
if c.strength==0, R=X; return, end
P=X;
if string(c.color)=="ycbcr", P=v7_color(X,false); end
switch string(c.family)
    case "A"
        R=weighted_overlap_add(P,c.window,c.overlap,@(Z)process_planes(Z,c,@low_rank_decomposition));
    case "B"
        R=process_planes(P,c,@wavelet_decomposition);
    case "C"
        R=weighted_overlap_add(P,c.window,c.overlap,@(Z)process_planes(Z,c,@directional_decomposition));
    otherwise
        error('Unknown V7 family.');
end
if c.guide
    q=min(1,max(0,2*(a.chromaPeriod-a.lumaPeriod)));
    for k=2:3
        G=guided_reconstruction(R(:,:,k),a.luma,c.radius);
        R(:,:,k)=R(:,:,k)+q.*(G-R(:,:,k));
    end
end
if string(c.color)=="ycbcr"
    delta=R-P;
    delta(:,:,1)=c.luma*delta(:,:,1);
    delta(:,:,2:3)=c.chroma*delta(:,:,2:3);
    R=v7_color(P+delta,true);
end
d=R-X;
if string(c.family)=="C"
    d=d.*(.45+.3*a.coarsePeriod+.25*a.cross);
end
d=min(c.maxCorrection,max(-c.maxCorrection,d));
if c.edge, d=d.*a.edgeWeight; end
R=max(0,min(1,X+c.strength*d));
end

function R=process_planes(X,c,process)
R=X;
for k=1:3
    if string(c.color)=="ycbcr" && ((k==1 && c.luma==0) || (k>1 && c.chroma==0)), continue, end
    R(:,:,k)=process(X(:,:,k),c);
end
end
