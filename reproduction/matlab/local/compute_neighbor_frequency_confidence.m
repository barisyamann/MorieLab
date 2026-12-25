function confidence = compute_neighbor_frequency_confidence(frequency,coordinates,step,tolerance)
% Fraction of immediate axial neighbors with a matching conjugate frequency.
validateattributes(frequency,{'numeric'},{'2d','ncols',2});
validateattributes(tolerance,{'numeric'},{'scalar','positive','finite'});
assert(isequal(size(frequency),size(coordinates)),'Expected one coordinate per block.');
confidence = zeros(size(frequency,1),1);
for k = 1:size(frequency,1)
    if any(~isfinite(frequency(k,:))), continue; end
    adjacent = sum(abs(coordinates-coordinates(k,:)),2)==step;
    other = frequency(adjacent,:);
    plus = mod(other+frequency(k,:)+0.5,1)-0.5;
    minus = mod(other-frequency(k,:)+0.5,1)-0.5;
    match = min(hypot(plus(:,1),plus(:,2)),hypot(minus(:,1),minus(:,2)))<=tolerance;
    confidence(k) = nnz(match)/max(1,nnz(adjacent));
end
end
