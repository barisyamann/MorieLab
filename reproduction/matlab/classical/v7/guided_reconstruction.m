function Q=guided_reconstruction(C,G,r)
mu=v7_smooth(G,r); mc=v7_smooth(C,r);
variance=max(0,v7_smooth(G.^2,r)-mu.^2);
a=(v7_smooth(C.*G,r)-mc.*mu)./(variance+.0025);
b=mc-a.*mu;
Q=v7_smooth(a,r).*G+v7_smooth(b,r);
end
