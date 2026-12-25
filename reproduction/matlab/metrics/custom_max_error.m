function value = custom_max_error(A, B)

if ~isequal(size(A), size(B))
    error('Inputs must have identical dimensions.');
end

if isempty(A)
    error('Inputs cannot be empty.');
end

difference = abs(double(A) - double(B));

value = max(difference(:));

end