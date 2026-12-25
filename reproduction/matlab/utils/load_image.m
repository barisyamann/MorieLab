function I = load_image(filePath)

    if ~isfile(filePath)
        error('image file does not exist');
    end
    
    [raw,colorMap] = imread(filePath);

    if ~isempty(colorMap)
        raw = ind2rgb(raw, colorMap);
    end

    if isinteger(raw)
        
        maxValue = double(intmax(class(raw)));
        I = double(raw)/maxValue;

    elseif islogical(raw) || isfloat(raw)
        I = double(raw);
    else
        error('unsupported image data type');
    end
    
    if any(~isfinite(I(:))) || ...
            any(I(:) < 0) || any(I(:) > 1)

        error('Image values must be in [0, 1].');

    end

    channels = size(I,3);
    if channels ~= 1 && channels ~=3
        error('only grayscales and rgb supported')
    end
end
