
function [U, V, FX, FY, D] = custom_frequency_grid(M, N)
% CUSTOM_FREQUENCY_GRID
% Generates centered frequency coordinates.
%
% U, V   : frequency bin indices
% FX, FY : cycles per pixel
% D      : radial frequency in cycles per pixel

if ~isscalar(M) || ~isscalar(N) || ...
        ~isfinite(M) || ~isfinite(N) || ...
        M < 1 || N < 1 || ...
        M ~= floor(M) || N ~= floor(N)

    error('Invalid frequency grid dimensions.');

end

persistent keys grids
key = [M N];
if ~isempty(keys)
    hit = find(all(keys==key,2),1);
    if ~isempty(hit)
        [U,V,FX,FY,D] = grids{hit,:};
        return
    end
end

u = -floor(N/2):ceil(N/2)-1;

v = -floor(M/2):ceil(M/2)-1;

% Construct 2D coordinate matrices
[U, V] = meshgrid(u, v);

% Convert bins to spatial frequencies
FX = U/N;
FY = V/M;

% Radial frequency distance
D = sqrt(FX.^2 + FY.^2);

if M*N <= 256^2
    keys = [key; reshape(keys,[],2)];
    if isempty(grids), grids = cell(0,5); end
    grids = [{U,V,FX,FY,D}; grids];
    keys = keys(1:min(6,end),:);
    grids = grids(1:min(6,end),:);
end

end
