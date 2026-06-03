function [matA] = ComputeMat_CSRF(maps_SENSE,img_masks,nC_cs)

% Implementation: Array Compression for MRI With Large Coil Arrays, MRM, 2007
% 2D input, 2D output

[~,~,nC] = size(maps_SENSE);

ind_fg = find(img_masks==1);
len_front = length(ind_fg);

maps_SENSE = reshape(maps_SENSE,[],nC);
maps_SENSE = maps_SENSE(ind_fg,:);
maps_SENSE = permute(maps_SENSE,[2 1]);

coeff = reshape(sum(maps_SENSE.*conj(maps_SENSE),1),[1 len_front]);
matP = (maps_SENSE./coeff)*(maps_SENSE');

[U,S,V] = svd(matP,'econ');

VH = V';

matA = VH(1:nC_cs,:);



end