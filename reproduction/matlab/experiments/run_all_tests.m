function [results,folder] = run_all_tests()
setup();
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
folder = create_experiment_directory(fullfile(root,'outputs','results'),'unit_tests');
results = runtests(fullfile(root,'matlab','tests'));
T = table(string({results.Name})',[results.Passed]',[results.Failed]', ...
    [results.Incomplete]',[results.Duration]', ...
    'VariableNames',{'Name','Passed','Failed','Incomplete','Duration_s'});
writetable(T,fullfile(folder,'unit_test_report.csv'));
fid = fopen(fullfile(folder,'unit_test_summary.txt'),'w');
fprintf(fid,'%d Passed\n%d Failed\n%d Incomplete\nMATLAB %s\n', ...
    nnz(T.Passed),nnz(T.Failed),nnz(T.Incomplete),version);
fclose(fid);
disp(results);
fprintf('Test report: %s\n',folder);
assert(all(T.Passed),'One or more unit tests did not pass. See %s',folder);
end
