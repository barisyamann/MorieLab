function P = custom_phase(X)
    X = double(X);
    P = atan2(imag(X),real(X));
    A = custom_magnitude(X);
    tolerance = 1e-10;
    P(A < tolerance) = NaN;
end
