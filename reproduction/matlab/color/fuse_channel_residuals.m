function score = fuse_channel_residuals(scores,method)
switch method
    case 'mean'
        score = mean(scores,3);
    case 'maximum'
        score = max(scores,[],3);
    case 'consensus'
        score = median(scores,3);
    case 'confidence'
        weights = max(scores,0)+eps;
        score = sum(scores.*weights,3)./sum(weights,3);
    otherwise
        error('Unknown channel fusion: %s',method);
end
end
