function [clean,corrupted,truth,cleanF,corruptedF] = load_sweep_images(folder,ids,models,first,method)
% Keep one validation working set. Recompute when an input file changes.
persistent previousKey previousData
count = numel(ids);
paths = strings(count,3);
paths(:,1) = fullfile(folder,"clean",ids+".png");
paths(:,2) = fullfile(folder,"corrupted",ids+".png");
eligible = ismember(models,["single","multi","color","offbin"]);
paths(eligible,3) = fullfile(folder,"patterns",ids(eligible)+".mat");
files = paths(paths~="");
signatures = zeros(numel(files),2);
for k = 1:numel(files)
    info = dir(files(k));
    assert(isscalar(info),'Missing validation input: %s',files(k));
    signatures(k,:) = [info.bytes info.datenum];
end
key = {paths,signatures,models,first,method};
if isequal(key,previousKey)
    [clean,corrupted,truth,cleanF,corruptedF] = previousData{:};
    return
end
clear memoized_sweep_background
previousKey = [];
previousData = [];
clean = cell(count,1);
corrupted = cell(count,1);
truth = cell(count,1);
cleanF = cell(numel(first),1);
corruptedF = cell(count,1);
spectrumBudget = 192*1024^2;
for k = 1:count
    clean{k} = load_image(paths(k,1));
    corrupted{k} = load_image(paths(k,2));
    if eligible(k)
        entry = load(paths(k,3),'p');
        truth{k} = entry.p;
    end
end
if strcmp(method,'vectorized')
    for k = 1:count
        [corruptedF{k},spectrumBudget] = cache_spectrum(corrupted{k},spectrumBudget);
    end
    for k = 1:numel(first)
        [cleanF{k},spectrumBudget] = cache_spectrum(clean{first(k)},spectrumBudget);
    end
end
info = whos('clean','corrupted','truth','cleanF','corruptedF');
if sum([info.bytes]) <= 384*1024^2
    previousKey = key;
    previousData = {clean,corrupted,truth,cleanF,corruptedF};
end
end

function [F,budget] = cache_spectrum(I,budget)
F = [];
bytes = 16*2^(nextpow2(size(I,1))+nextpow2(size(I,2)))*size(I,3);
if bytes <= budget
    F = custom_fftshift2(custom_image_fft(I,'vectorized'));
    budget = budget-bytes;
end
end
