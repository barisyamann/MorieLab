function tests = test_benchmark_engine
tests = functiontests(localfunctions);
end

function testPairedCheckpointAndMetricScope(t)
dir = tempname;
mkdir(dir);
cleanup = onCleanup(@()rmdir(dir,'s'));
dataset = fullfile(dir,'synthetic_reference','validation');
mkdir(fullfile(dataset,'clean'));
mkdir(fullfile(dataset,'corrupted'));
mkdir(fullfile(dataset,'patterns'));
ID = [1;2]; SourceID = ["A";"B"]; Model = ["single";"spatial"];
Severity = ["mild";"mild"]; Split = ["validation";"validation"];
writetable(table(ID,SourceID,Model,Severity,Split),fullfile(dataset,'metadata.csv'));
[x,y] = meshgrid(0:15);
clean = ones(16)*0.5;
corrupted = clean+0.2*cos(2*pi*(3*x+2*y)/16);
p = struct('u',3,'v',2);
for index = ID'
    name = sprintf('%06d',index);
    imwrite(clean,fullfile(dataset,'clean',[name '.png']));
    imwrite(corrupted,fullfile(dataset,'corrupted',[name '.png']));
    save(fullfile(dataset,'patterns',[name '.mat']),'p');
end
config = restoration_default_config('corrupted');
methods = struct('Name',{'corrupted','oracle_gaussian'}, ...
    'Config',{config,config},'Category',{"blind","oracle"});
methods(1).Name = "corrupted";
methods(2).Name = "oracle_gaussian";
methods(2).Config.parameters.family = 'gaussian';
folder = fullfile(dir,'results');
[T,S] = benchmark_all_algorithms(dataset,"validation",methods,folder,'quick');
verifyEqual(t,height(T),3);
verifyEqual(t,T.DeltaPSNR(T.Algorithm=="corrupted"),[0;0]);
verifyTrue(t,all(T.Model(T.Category=="oracle")=="single"));
verifyEqual(t,S.N,[2;1]);
resumed = benchmark_all_algorithms(dataset,"validation",methods,folder,'quick');
verifyEqual(t,resumed,T);
end
