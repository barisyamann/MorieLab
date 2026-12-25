function v7_pilot_checks()
[D,~,~,~,out]=v7_protocol();
C=v7_candidates();
X=im2double(imread(D.CorruptedPath(1)));
Y=im2double(imread(D.CleanPath(1)));
A=v7_color(X,false);
rows=cell(4,1);
for j=1:4
    cfg=C(j);
    n=cfg.window;
    [~,H]=low_rank_decomposition(A(1:n,1:n,2),cfg);
    rows{j}=table(repmat(cfg.label,size(H,1),1),(1:size(H,1)).',H(:,1),H(:,2), ...
        VariableNames={'Algorithm','Iteration','PrimalOrIterateChange','Dual'});
end
writetable(vertcat(rows{:}),fullfile(out,'development','iteration_trace.csv'));
rows=cell(numel(C),1);
for j=1:numel(C)
    c=C(j);
    R=restore_moire_v7(X,c);
    Z=R-X;
    step=c.window*(1-c.overlap);
    differences=abs(diff(Z,1,2));
    ix=step:step:size(differences,2);
    away=true(1,size(differences,2)); away(ix)=false;
    seam=mean(differences(:,ix,:),'all');
    interior=mean(differences(:,away,:),'all');
    rgbBias=reshape(mean(R-X,[1 2]),1,3);
    rows{j}=table(c.label,seam,interior,rgbBias(1),rgbBias(2),rgbBias(3), ...
        custom_ssim(Y,R),VariableNames={'Algorithm','CorrectionAdjacentAtGrid','CorrectionAdjacentOffGrid', ...
        'RedMeanShift','GreenMeanShift','BlueMeanShift','OutputSSIM'});
end
writetable(vertcat(rows{:}),fullfile(out,'development','boundary_color_checks.csv'));
end
