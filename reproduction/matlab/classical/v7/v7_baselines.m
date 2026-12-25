function configs = v7_baselines(root)
F=load(fullfile(root,'outputs','classical_v6','final_v6_Jrt3tR','configuration.mat'),'finalMethods');
methods=F.finalMethods;
configs={methods([methods.Name]=="fast_v1").Config,methods([methods.Name]=="v6_statistical_reconstruction").Config};
end
