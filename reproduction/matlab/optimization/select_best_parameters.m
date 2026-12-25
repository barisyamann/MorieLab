function [best,pareto,eligible] = select_best_parameters(T,constraints)
objectives = [T.MeanDeltaPSNR,T.F1,T.Recall,T.Precision, ...
    T.MeanCleanSSIM,-T.DegradationRate,-T.MeanTime_ms];
eligible = T.Precision>=constraints.precision & T.MeanCleanSSIM>=constraints.cleanSSIM ...
    & T.DegradationRate<=constraints.degradationRate;
pareto = compute_pareto_front(objectives);
best = struct('PSNR',[],'F1',[],'Recall',[],'Balanced',[], ...
    'CleanPreservation',[],'Runtime',[]);
selection = [1 2 3 0 5 7];
names = fieldnames(best);
for k = 1:numel(names)
    indices = find(~isnan(sum(objectives,2)));
    if selection(k)==0
        indices = find(eligible & all(~isnan(objectives),2));
    end
    if isempty(indices), continue; end
    if selection(k)==0
        [~,order] = sortrows(objectives(indices,[1 2 7]),[-1 -2 -3]);
    else
        [~,order] = sortrows(objectives(indices,[selection(k) 1 2]),[-1 -2 -3]);
    end
    best.(names{k}) = indices(order(1));
end
end
