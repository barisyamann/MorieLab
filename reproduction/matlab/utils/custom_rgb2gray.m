
function gray = custom_rgb2gray(I)

    I = double(I);

    if isempty(I)
        error('Input cannot be empty.');
    end

    if size(I, 3) == 1

        gray = I;
        return;
    
    end

    if size(I, 3) ~= 3
        error('Input must be grayscale or RGB.');
    end

    R = I(:, :, 1);
    G = I(:, :, 2);
    B = I(:, :, 3);

    gray = 0.299*R + ...
        0.587*G + ...
        0.114*B;

end
