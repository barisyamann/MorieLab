function A = custom_magnitude(X)
    X = double(X);

    realPart = real(X);
    imagPart = imag(X);

    A = sqrt(realPart.^2 + imagPart.^2);

end
