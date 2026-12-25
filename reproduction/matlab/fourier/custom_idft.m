function x = custom_idft(X)
    if isempty(X) || ~isvector(X)
        error("X empty or not empty");
    end

    isColumn = iscolumn(X);

    X = double(X(:).');
    N = length(X);
    x = complex(zeros(1,N));

    for n = 0:N-1
        total = 0;
        for k =0:N-1
            theta = 2*pi*k*n/N;
            reference = cos(theta) + 1i*sin(theta);
            total = total + X(k+1)*reference;
        end
        x(n+1) = total/N;
    end
    if isColumn
        x = x.';
    end
end
