function delta = psnr_change(before,after)
% A pair of perfect reconstructions has zero PSNR change.
delta = after-before;
delta(before==Inf & after==Inf) = 0;
end
