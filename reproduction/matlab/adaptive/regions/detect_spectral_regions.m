function regions = detect_spectral_regions(A,peaks,p)
% Hysteresis growth seeded at detected peaks, bounded by the maximum notch width.
[M,N] = size(A.Score);
radius = floor(p.maxWidthBins);
regions = peaks;
for k = 1:numel(peaks)
    point = peaks(k);
    rows = unique(mod(point.Row-1+(-radius:radius),M)+1,'stable');
    cols = unique(mod(point.Column-1+(-radius:radius),N)+1,'stable');
    [x,y] = meshgrid(cols,rows);
    x = mod(x-point.Column+N/2,N)-N/2;
    y = mod(y-point.Row+M/2,M)-M/2;
    available = false(M,N);
    eligible = A.Valid(rows,cols) & hypot(x,y)<=radius & ...
        A.Residual(rows,cols)>max(p.minResidual/2,point.Residual*0.16) & ...
        A.Score(rows,cols)>p.alpha/2;
    available(rows,cols) = eligible;
    seed = sub2ind([M,N],point.Row,point.Column);
    available(seed) = true;
    components = custom_connected_components(available,seed);
    indices = components{1};
    [row,col] = ind2sub([M,N],indices);
    coordinates = [mod(col-point.Column+N/2,N)-N/2, ...
        mod(row-point.Row+M/2,M)-M/2];
    weight = max(A.Residual(indices),eps);
    total = sum(weight);
    centroid = weight.'*coordinates/total;
    centered = coordinates-centroid;
    covariance = centered.'*(weight.*centered)/total;
    [axes,variance] = eig(covariance,'vector');
    [variance,order] = sort(variance,'descend');
    widths = min(p.maxWidthBins,max(p.minWidthBins,2*sqrt(max(0,variance))));
    angle = 0;
    if numel(indices)>1 && variance(1)>variance(2)
        direction = axes(:,order(1));
        angle = atan2(direction(2),direction(1));
    else
        widths(:) = point.WidthBins;
    end
    % Retain a subpixel center in the single-point fallback and exact Nyquist centers.
    if numel(indices)>1 && (point.Row~=point.SymmetricRow || point.Column~=point.SymmetricColumn)
        regions(k).FrequencyX = mod((point.Column-floor(N/2)-1+centroid(1))/N+0.5,1)-0.5;
        regions(k).FrequencyY = mod((point.Row-floor(M/2)-1+centroid(2))/M+0.5,1)-0.5;
    end
    regions(k).SigmaX = widths(1);
    regions(k).SigmaY = widths(2);
    regions(k).Orientation = angle;
    regions(k).Energy = total;
    regions(k).Compactness = min(1,numel(indices)/(pi*prod(widths)));
    regions(k).Indices = indices;
    regions(k).Weights = weight/max(weight);
end
end
