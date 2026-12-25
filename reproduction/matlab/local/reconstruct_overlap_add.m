function R = reconstruct_overlap_add(accumulator,denominator,layout)
% Normalize the weighted sum in the supported output rectangle.
weights = denominator(layout.Rows,layout.Columns);
assert(all(weights(:)>0),'Overlap-add does not cover the output.');
R = accumulator(layout.Rows,layout.Columns,:)./weights;
end
