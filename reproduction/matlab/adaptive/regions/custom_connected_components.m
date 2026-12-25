function components = custom_connected_components(mask,seeds)
% Eight-connected components on the periodic frequency lattice.
if nargin < 2, seeds = find(mask); end
[M,N] = size(mask);
remaining = logical(mask);
queue = zeros(nnz(remaining),1);
components = cell(0,1);
[dy,dx] = ndgrid(-1:1);
for seed = seeds(:)'
    if ~remaining(seed), continue; end
    head = 1; tail = 1;
    queue(1) = seed;
    remaining(seed) = false;
    while head<=tail
        [row,col] = ind2sub([M N],queue(head));
        head = head+1;
        neighbors = unique(mod(row-1+dy(:),M)+1 + M*mod(col-1+dx(:),N));
        neighbors = neighbors(remaining(neighbors));
        queue(tail+(1:numel(neighbors))) = neighbors;
        remaining(neighbors) = false;
        tail = tail+numel(neighbors);
    end
    components{end+1,1} = queue(1:tail);
end
end
