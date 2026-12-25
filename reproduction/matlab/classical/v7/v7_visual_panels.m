function v7_visual_panels()
[~,V,~,root,out]=v7_protocol();
T=readtable(fullfile(out,'validation','per_patch_metrics.csv'),TextType='string');
T=T(T.Algorithm=="V7_Final",:);
[~,hi]=max(T.DeltaPSNR);
[~,lo]=min(T.DeltaPSNR);
[~,mid]=min(abs(T.DeltaPSNR-median(T.DeltaPSNR)));
config=jsondecode(fileread(fullfile(out,'final_report','final_v7_config.json')));
base=v7_baselines(root);
for index=unique([hi lo mid],'stable')
    k=find(V.ID==T.ID(index));
    X=im2double(imread(V.CorruptedPath(k))); Y=im2double(imread(V.CleanPath(k)));
    R=restore_moire_v7(X,config.Final);
    B=restore_moire_image(X,base{2});
    details=min(1,4*abs(Y-R));
    correction=min(1,20*abs(R-X));
    image=[X Y R;B details correction];
    imwrite(image,fullfile(out,'visualizations',T.ID(index)+"_panel.png"));
end
end
