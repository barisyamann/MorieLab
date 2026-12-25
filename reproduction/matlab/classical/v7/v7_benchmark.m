function v7_benchmark(stage)
[D,V,S,root,out]=v7_protocol();
stage=string(stage);
checkpoint=fullfile(out,'final_report','final_v7_config.json');
baselines=v7_baselines(root);
base=[method("Identity","identity",[]),method("Fast_V1","baseline",baselines{1}),method("Global_V6","baseline",baselines{2})];
if stage=="dev"
    C=v7_candidates();
    presets=arrayfun(@(c)method(c.label,"v7",c),C);
    P=v7_run_stage(D,[base,presets],fullfile(out,'development','pilot_metrics.csv'),"development");
    clean=D(1:4:end,:);
    K=v7_run_stage(clean,presets,fullfile(out,'development','pilot_clean.csv'),"clean");
    H=ranking(P,K,C,"initial");
    first=best_family(C,H);
    [~,ix]=max(H.Score);
    top=first(find([first.family]==C(ix).family,1));
    fine=repmat(top,1,3);
    fine(1).label=top.family+"_fine_light"; fine(1).strength=.5*top.strength;
    fine(2).label=top.family+"_fine_strong"; fine(2).strength=min(1,1.4*top.strength);
    fine(3).label=top.family+"_fine_unprotected"; fine(3).edge=false;
    extra=arrayfun(@(c)method(c.label,"v7",c),fine);
    P2=v7_run_stage(D,extra,fullfile(out,'optimization','fine_metrics.csv'),"development");
    K2=v7_run_stage(clean,extra,fullfile(out,'optimization','fine_clean.csv'),"clean");
    H=[H;ranking(P2,K2,fine,"fine")];
    first=best_family([C,fine],H);
    [~,ids]=ismember([first.label],H.Algorithm);
    eligibility=H.MeanDeltaPSNR(ids)>.02 & H.MeanDeltaSSIM(ids)>-.001 & ...
        H.CleanSSIM(ids)>=.98 & H.DegradedPct(ids)<=35;
    D0=v7_default_config("D");
    D0.branches=first(eligibility);
    D1=D0; D1.label="D_gated_light"; D1.confidenceThreshold=.06;
    D2=D0; D2.label="D_gated_strict"; D2.confidenceThreshold=.25;
    D0.label="D_equal_fusion"; D0.gate=false;
    hybrid=[D0 D1 D2];
    trials=arrayfun(@(c)method(c.label,"v7",c),hybrid);
    P3=v7_run_stage(D,trials,fullfile(out,'optimization','hybrid_metrics.csv'),"development");
    K3=v7_run_stage(clean,trials,fullfile(out,'optimization','hybrid_clean.csv'),"clean");
    HD=ranking(P3,K3,hybrid,"hybrid");
    bestD=D0;
    if any(eligibility), bestD=best_family(hybrid,HD); end
    [~,ix]=max(H.Score(ids));
    final=first(ix);
    if max(HD.Score)>H.Score(ids(ix)) && any(eligibility), final=bestD; end
    H=[H;HD];
    H.Selected=ismember(H.Algorithm,[first.label,bestD.label,final.label]);
    writetable(H,fullfile(out,'optimization','optimization_history.csv'));
    cfg=struct('Protocol',"real_v1_train_dev_only",'EligibleHybridBranches',strings(1,0), ...
        'A',first(1),'B',first(2),'C',first(3),'D',bestD,'Final',final, ...
        'SelectionRule',"maximize preregistered pilot score, preserve family winners; keep D only if development score exceeds best single family");
    % Use scalar fields so nested homogeneous structs remain serializable.
    cfg.EligibleHybridBranches=string({D0.branches.label});
    f=fopen(checkpoint+".tmp",'w'); fprintf(f,'%s\n',jsonencode(cfg,PrettyPrint=true)); fclose(f);
    movefile(checkpoint+".tmp",checkpoint,'f');
    return
end
cfg=jsondecode(fileread(checkpoint));
candidates=[method("V7_A","v7",cfg.A),method("V7_B","v7",cfg.B),method("V7_C","v7",cfg.C), ...
    method("V7_D","v7",cfg.D),method("V7_Final","v7",cfg.Final)];
switch stage
    case "real"
        v7_run_stage(V,[base,candidates],fullfile(out,'validation','per_patch_metrics.csv'),"real_validation");
    case "synthetic"
        v7_run_stage(S,[base,candidates],fullfile(out,'validation','synthetic_validation.csv'),"synthetic_validation");
    case "clean"
        v7_run_stage(V(1:4:end,:),[base,candidates],fullfile(out,'clean_preservation','clean_preservation.csv'),"clean");
    case "ablation"
        c=cfg.Final;
        A=method("A0_Full","v7",c);
        % Removing the active restoration layer from a single branch gives identity.
        if string(c.family)=="D"
            for family=["A","B","C"]
                if ~any(arrayfun(@(b)string(b.family)==family,c.branches)), continue, end
                d=c;
                d.branches=d.branches(arrayfun(@(b)string(b.family)~=family,d.branches));
                A(end+1)=method(layer_name(family),"v7",d);
            end
            if c.gate
                d=c; d.gate=false;
                A(end+1)=method("A6_No_confidence","v7",d);
            end
            if numel(c.branches)>1
                d=c; d.branches=d.branches(1);
                A(end+1)=method("A7_One_branch","v7",d);
            end
        else
            A(end+1)=method(layer_name(c.family),"identity",[]);
        end
        [d,has]=modify(c,"chroma",0);
        if has, A(end+1)=method("A4_No_chroma","v7",d); end
        [d,has]=modify(c,"guide",false);
        if has, A(end+1)=method("A5_No_guidance","v7",d); end
        [d,has]=modify(c,"edge",false);
        if has, A(end+1)=method("A8_No_edge_protection","v7",d); end
        v7_run_stage(V,A,fullfile(out,'ablations','ablation_patch_metrics.csv'),"ablation");
        if ~isempty(cfg.D.branches)
            d=cfg.D;
            g=d; g.gate=true;
            d.gate=false;
            v7_run_stage(V,[method("D_gate","v7",g),method("D_no_gate","v7",d)], ...
                fullfile(out,'ablations','confidence_patch_metrics.csv'),"confidence");
        end
    otherwise
        error('Unknown V7 benchmark stage.');
end
end

function m=method(name,kind,c)
m=struct('name',name,'kind',kind,'config',c);
end

function H=ranking(P,K,C,phase)
rows=cell(numel(C),1);
for j=1:numel(C)
    label=C(j).label;
    a=P(P.Algorithm==label,:); b=K(K.Algorithm==label,:);
    d=mean(a.DeltaPSNR); s=mean(a.DeltaSSIM); med=median(a.DeltaPSNR);
    low=100*mean(a.DeltaPSNR<-.1); high=100*mean(a.DeltaPSNR>.1); severe=100*mean(a.DeltaPSNR<-.5);
    clean=mean(b.OutputSSIM); cp=mean(min(80,b.OutputPSNR)); t=median(a.Runtime_s);
    score=d+.25*med+5*s-.004*low-.008*severe-4*max(0,.98-clean)-.002*max(0,40-cp)-.003*log1p(t);
    rows{j}=table(phase,label,C(j).family,d,med,s,low,high,severe,cp,clean,t,score, ...
        string(jsonencode(C(j))),VariableNames={'Phase','Algorithm','Family','MeanDeltaPSNR','MedianDeltaPSNR', ...
        'MeanDeltaSSIM','DegradedPct','ImprovedPct','SeverePct','CleanPSNR_capped','CleanSSIM','MedianRuntime_s','Score','Configuration'});
end
H=vertcat(rows{:});
end

function best=best_family(C,H)
families=unique([C.family],'stable');
best=repmat(C(1),1,numel(families));
for j=1:numel(families)
    rows=find(H.Family==families(j));
    [~,ix]=max(H.Score(rows));
    best(j)=C([C.label]==H.Algorithm(rows(ix)));
end
end

function name=layer_name(family)
switch string(family)
    case "A", name="A1_No_low_rank";
    case "B", name="A2_No_multiscale";
    case "C", name="A3_No_directional";
end
end

function [c,has]=modify(c,field,value)
if string(c.family)=="D"
    has=false;
    for j=1:numel(c.branches)
        [c.branches(j),changed]=modify(c.branches(j),field,value);
        has=has||changed;
    end
else
    has=c.(field)~=value && (field~="chroma" || string(c.color)=="ycbcr");
    if has, c.(field)=value; end
end
end
