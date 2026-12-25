function B = memoized_sweep_background(L,w,slot)
% One periodic median background per spectrum within a validation sweep.
% load_sweep_images clears this cache whenever the validation inputs change.
persistent window maps bytes
if isempty(window) || window~=w
    window = w;
    maps = {};
    bytes = 0;
end
if numel(maps)>=slot && ~isempty(maps{slot})
    B = maps{slot};
    return
end
B = estimate_spectral_background_optimized(L,w);
storage = 8*numel(B);
if bytes+storage <= 128*1024^2
    maps{slot} = B;
    bytes = bytes+storage;
end
end
