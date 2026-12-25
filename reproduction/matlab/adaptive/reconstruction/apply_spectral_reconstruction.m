function [restored,background,gain] = apply_spectral_reconstruction(F,W,suspect,windowRadius)
% Move spectral magnitudes toward neighbor medians, preserving observed phase.
if nargin < 4, windowRadius = 3; end
validateattributes(F,{'numeric'},{'2d','finite','nonempty'});
validateattributes(W,{'numeric'},{'real','finite','>=',0,'<=',1});
assert(isequal(size(F),size(W),size(suspect)),'Spectrum and mask dimensions differ.');
[M,N] = size(F);
rm = conjugate_indices(M);
cm = conjugate_indices(N);
mirror = F(rm,cm);
assert(max(abs(F-conj(mirror)),[],'all')<=1e-10*max(1,max(abs(F),[],'all')), ...
    'Expected a centered Hermitian spectrum.');
suspect = logical(suspect) | logical(suspect(rm,cm));
dc = [floor(M/2)+1,floor(N/2)+1];
suspect(dc(1),dc(2)) = false;
A = abs(F);
background = estimate_clean_spectral_magnitude(A,suspect,windowRadius);
gain = ones(M,N);
active = suspect & A>0;
gain(active) = 1-W(active).*(1-min(1,background(active)./A(active)));
gain = (gain+gain(rm,cm))/2;
restored = F.*gain;
selfRows = find(rm==1:M);
selfCols = find(cm==1:N);
restored(selfRows,selfCols) = real(restored(selfRows,selfCols));
restored(dc(1),dc(2)) = F(dc(1),dc(2));
end
