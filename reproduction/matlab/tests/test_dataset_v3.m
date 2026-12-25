function tests = test_dataset_v3
tests = functiontests(localfunctions);
end

function testRejectSourceCopiesAcrossSplits(t)
root = tempname;
mkdir(root);
cleanup = onCleanup(@()rmdir(root,'s'));
I = uint8(repmat(0:255,256,1));
for k = 1:3
    imwrite(I,fullfile(root,k+".png"));
end
SourceID = ["a";"b";"c"];
Source_Image = ["1.png";"2.png";"3.png"];
Source_Path = fullfile(root,Source_Image);
Split = ["train";"validation";"test"];
SceneID = SourceID;
manifest = table(SourceID,Source_Image,Source_Path,Split,SceneID);
caught = false;
try
    validate_dataset_v3(manifest);
catch errorInfo
    caught = contains(errorInfo.message,'Possible duplicate scenes');
end
verifyTrue(t,caught);
end
