function reproduce_v8(stage)
if nargin==0, stage="all"; end
[~,~,~,root]=v7_protocol();
out=fullfile(root,'outputs','classical_v8');
if ~isfolder(out), mkdir(out); end
if stage=="all" || stage=="diagnosis", v8_diagnose(); end
if stage=="all" || stage=="pilot", v8_benchmark(); end
if stage=="all" || stage=="controls", v8_spectral_controls(); end
if stage=="all" || stage=="transfer", v8_photometric_transfer(); end
if stage=="all" || stage=="tests"
    old=runtests(fullfile(root,'matlab','tests'),IncludeSubfolders=true);
    v7=runtests(fullfile(root,'matlab','classical','v7','test_v7.m'));
    v8=runtests(fullfile(root,'matlab','classical','v8','test_v8.m'));
    groups={old,v7,v8}; labels=["Existing","V7","V8"];
    f=fopen(fullfile(out,'unit_test_summary.txt'),'w');
    for j=1:3
        a=groups{j};
        fprintf(f,'%s: %d/%d passed.\n',labels(j),sum([a.Passed]),numel(a));
        for test=a, fprintf(f,'%d %s\n',test.Passed,test.Name); end
    end
    fclose(f);
    assert(all([old.Passed]) && all([v7.Passed]) && all([v8.Passed]));
end
end
