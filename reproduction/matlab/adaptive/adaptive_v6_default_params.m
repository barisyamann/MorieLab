function p = adaptive_v6_default_params()
p = advanced_moire_params();
p.statisticalWeight = 0.5;
p.reconstructionStrength = 0.8;
p.reconstructionRadius = 3;
p.reconstructionSupport = 0.15;
end
