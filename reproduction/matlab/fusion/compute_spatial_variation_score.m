function score = compute_spatial_variation_score(frequencies)
% Robust spread after conjugate signs are aligned to the first observed pair.
frequencies = frequencies(all(isfinite(frequencies),2),:);
score = 0;
if size(frequencies,1)<2, return; end
reference = frequencies(1,:);
distance = @(x) mod(x+0.5,1)-0.5;
flip = vecnorm(distance(frequencies+reference),2,2) < ...
    vecnorm(distance(frequencies-reference),2,2);
frequencies(flip,:) = -frequencies(flip,:);
relative = distance(frequencies-reference);
score = median(vecnorm(relative-median(relative,1),2,2));
end
