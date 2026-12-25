function [R,W] = fuse_global_local_results(globalImage,localImage,globalConfidence,localConfidence)
% Share one spatial weight across all channels.
W = min(1,max(0,localConfidence./max(localConfidence+globalConfidence,eps)));
R = W.*localImage + (1-W).*globalImage;
end
