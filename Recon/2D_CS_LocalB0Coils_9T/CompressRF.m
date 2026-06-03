function [dat_cs,SENSE_maps_cs] = CompressRF(dat_uncs,SENSE_maps_uncs,matA)

% Implementation: Array Compression for MRI With Large Coil Arrays, MRM, 2007
% 2D input, 2D output

% Compress the data
dat_uncs = permute(dat_uncs,[3,4,1,2]);
dat_cs = pagemtimes(matA,dat_uncs);
dat_cs = permute(dat_cs,[3,4,1,2]);

% Compress the SENSE map, which may have different dimension than data
SENSE_maps_uncs = permute(SENSE_maps_uncs,[3,4,1,2]);
SENSE_maps_cs = pagemtimes(matA,SENSE_maps_uncs);
SENSE_maps_cs = permute(SENSE_maps_cs,[3,4,1,2]);

end

