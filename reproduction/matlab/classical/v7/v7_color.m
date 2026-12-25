function Y=v7_color(X,inverse)
% Centered normalized BT.601, without offset or intermediate clipping.
persistent forward backward
if isempty(forward)
    forward=[.299 .587 .114;-.168736 -.331264 .5;.5 -.418688 -.081312];
    backward=inv(forward);
end
M=forward;
if inverse, M=backward; end
Y=reshape(reshape(X,[],3)*M.',size(X));
end
