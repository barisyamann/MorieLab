function reproduce_v7_benchmark(stage)
% Run from the project root with setup, then reproduce_v7_benchmark.
% The completed development configuration is authoritative on a resume.
if nargin<1, stage="all"; end
[~,~,~,root,out]=v7_protocol();
if stage=="all" || stage=="diagnose", v7_diagnose(); end
if stage=="all" || stage=="dev", v7_benchmark("dev"); end
if stage=="all" || stage=="pilot_checks", v7_pilot_checks(); end
for item=["real","synthetic","clean","ablation"]
    if stage=="all" || stage==item, v7_benchmark(item); end
end
if stage=="all" || stage=="confidence_probe", v7_confidence_probe(); end
if stage=="all" || stage=="visuals", v7_visual_panels(); end
if stage=="full_resolution", v7_full_resolution(); end
if stage=="all" || stage=="tests"
    old=runtests(fullfile(root,'matlab','tests'),IncludeSubfolders=true);
    new=runtests(fullfile(root,'matlab','classical','v7','test_v7.m'));
    f=fopen(fullfile(out,'final_report','unit_test_summary.txt'),'w');
    fprintf(f,'Existing: %d/%d passed.\nV7: %d/%d passed.\n',sum([old.Passed]),numel(old),sum([new.Passed]),numel(new));
    for r=[old,new], fprintf(f,'%d %s\n',r.Passed,r.Name); end
    fclose(f);
    assert(all([old.Passed]) && all([new.Passed]));
end
end
