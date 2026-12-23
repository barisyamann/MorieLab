function X = custom_dft(x)
    
    
    % CUSTOM_DFT
    % Computes the Discrete Fourier Transform
    % using the direct mathematical definition.
    %
    % Complexity: O(N^2)

    if isempty(x) || ~isvector(x)
        error('Input must be a non-empty vector.');
    end

    isColumn = iscolumn(x);

    % Convert input to a double precision row vector
    x = double(x(:).');

    N = length(x);

    X = complex(zeros(1,N));

    for k = 0:N-1
        total = 0;

        for n=0:N-1

            theta = 2*pi*k*n/N;
            reference = cos(theta) - 1i*sin(theta);
            total = total + x(n+1) *reference;
        end
        X(k+1) = total;
    end
    if isColumn
        X = X.';
    end
end


    

