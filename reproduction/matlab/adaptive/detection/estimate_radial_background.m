function [B,stats] = estimate_radial_background(L)
[M,N] = size(L);
[~,~,~,~,radius] = custom_frequency_grid(M,N);
ring = round(radius*min(M,N))+1;
[sorted,order] = sort(ring(:));
bounds = [1; find(diff(sorted))+1; numel(L)+1];
count = numel(bounds)-1;
stats = zeros(count,5);
B = zeros(size(L));
for k = 1:count
    indices = order(bounds(k):bounds(k+1)-1);
    values = L(indices);
    med = median(values);
    deviation = median(abs(values-med));
    stats(k,:) = [sorted(bounds(k))-1,med,deviation,1.4826*deviation,mean(values)];
    B(indices) = med;
end
stats = array2table(stats,'VariableNames',{'RadiusBins','Median','MAD','Sigma','Mean'});
end
