function keep = compute_pareto_front(objectives)
% Each column is maximized. Invalid rows cannot dominate or be selected.
valid = all(~isnan(objectives),2);
keep = valid;
for k = find(valid)'
    weak = all(objectives>=objectives(k,:),2);
    strict = any(objectives>objectives(k,:),2);
    keep(k) = ~any(valid & weak & strict);
end
end
