function value = custom_mse(A, B)

if ~isequal(size(A), size(B))
    error('Inputs must have identical dimensions.');
end

if isempty(A)
    error('Inputs cannot be empty.');
end

A = double(A);
B = double(B);

difference = A - B;

squaredError = abs(difference).^2;

value = sum(squaredError(:))/numel(A);

end