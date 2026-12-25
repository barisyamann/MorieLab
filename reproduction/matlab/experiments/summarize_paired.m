function S = summarize_paired(T,by)
[group,labels] = findgroups(T(:,by));
S = labels;
S.N = splitapply(@numel,T.DeltaPSNR,group);
S.SourceCount = splitapply(@(x)numel(unique(x)),T.SourceID,group);
metrics = ["BeforeMSE","AfterMSE","BeforePSNR","AfterPSNR","BeforeSSIM","AfterSSIM", ...
    "DeltaPSNR","DeltaSSIM","MSEReduction","Runtime_ms","Fourier_ms","Detection_ms", ...
    "Mask_ms","Reconstruction_ms","PeakCount","EdgeRMSE","MoireProjectionRemaining","WorkingDetailBytes"];
for field = metrics
    values = T.(field);
    S.("Mean"+field) = splitapply(@(x)mean(x,'omitnan'),values,group);
    if any(field==["DeltaPSNR","DeltaSSIM","Runtime_ms"])
        S.("Median"+field) = splitapply(@(x)median(x,'omitnan'),values,group);
        S.("Std"+field) = splitapply(@(x)std(x,'omitnan'),values,group);
        S.("Min"+field) = splitapply(@(x)min(x,[],'omitnan'),values,group);
        S.("Max"+field) = splitapply(@(x)max(x,[],'omitnan'),values,group);
    end
end
S.ImprovementRate = splitapply(@(x)100*mean(x),T.Improved,group);
S.UnchangedRate = splitapply(@(x)100*mean(x),T.Unchanged,group);
S.DegradationRate = splitapply(@(x)100*mean(x),T.Degraded,group);
S.TP = splitapply(@sum_known,T.TP,group);
S.FP = splitapply(@sum_known,T.FP,group);
S.FN = splitapply(@sum_known,T.FN,group);
S.Precision = S.TP./(S.TP+S.FP);
S.Recall = S.TP./(S.TP+S.FN);
S.F1 = 2*S.TP./(2*S.TP+S.FN+S.FP);
S.MeanLocalizationBins = splitapply(@(x)mean(x,'omitnan'),T.MeanLocalizationBins,group);
S.MaxLocalizationBins = splitapply(@(x)max(x,[],'omitnan'),T.MaxLocalizationBins,group);
end

function n = sum_known(values)
n = NaN;
if any(~isnan(values)), n = sum(values,'omitnan'); end
end
