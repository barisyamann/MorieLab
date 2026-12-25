function [dx,dy,initial,final]=v8_estimate_shift(X,Y)
% Evaluation-only bounded translation. The objective uses blurred luma gradients.
A=v7_color(X,false); A=v7_smooth(A(:,:,1),2);
B=v7_color(Y,false); B=v7_smooth(B(:,:,1),2);
C=B(6:end-5,6:end-5);
target=gradient_vector(C);
dx=0; dy=0;
initial=cost(0,0);
final=initial;
for step=[1 .25 .0625]
    center=[dx dy];
    offsets=(-3:3)*step;
    for y=center(2)+offsets
        for x=center(1)+offsets
            if abs(x)>3 || abs(y)>3, continue, end
            v=cost(x,y);
            if v<final-1e-12, dx=x; dy=y; final=v; end
        end
    end
end

    function v=cost(x,y)
        % Interpolate only the common interior during the search.
        persistent xx yy shape
        if isempty(shape) || ~isequal(shape,size(A))
            shape=size(A);
            [xx,yy]=meshgrid(6:shape(2)-5,6:shape(1)-5);
        end
        P=interp2(A,xx-x,yy-y,'cubic');
        gen=gradient_vector(P);
        v=1-dot(gen,target)/(norm(gen)*norm(target)+eps);
    end
end

function g=gradient_vector(X)
u=diff(X,1,1); v=diff(X,1,2);
g=[u(:);v(:)];
end
