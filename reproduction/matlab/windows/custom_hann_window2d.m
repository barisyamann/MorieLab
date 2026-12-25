function W = custom_hann_window2d(M,N)
W = custom_hann_window(M)*custom_hann_window(N).';
end
