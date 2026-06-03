%% Descriptions

% This script is a basic demo of the joint compression technique
% for 3D GRE data (2025-08-08, in-vivo, 3T human scanner with Wave-CAIPI using scanner gradient modulations)
% with rapid B0 field modulation (readout oversampling),
% and 44 RF receivers,
% using least squares L2 reconstruction (lsqr).

% This implementation only stores readout encoding matrix across one B0
% wave modulation period, which is optimized compared to the older version used
% in the paper (explicitly storing the entire composite readout encoding matrix).
% But the benefits of the joint compression over RF array compression are basically the same.

% Please cite the paper:
% R.Tian, K.Scheffler, "Group-Patch Joint Compression: Compressing Dynamic B0 and Static RF Spatial Modulations Across k-Space Subregion Groups for Highly Accelerated MRI," Magnetic Resonance in Medicine, (2026), https://doi.org/10.1002/mrm.70439.
% See Figure 9 in the main manuscript for this dataset.

% For questions, please contact Rui Tian
% (rui.tian@tuebingen.mpg.de/ruitianwater@outlook.com)

%% Environment

% Add ToolBox to the path, for FFT, Wavelet((c) Michael Lustig 2007), and
% TV((c) Michael Lustig 2007) functions. 
% Note, Wavelet&TV are not used for this L2 recon.
addpath(genpath('./'))

%% Load data and parameters

fprintf('\n');
disp('Warning: Please run this script/dataset with available RAM min. 100G.')
disp('Otherwise, you may have to optimize the script to be more memory efficient.')
disp('Note: RF array compression using this implementation may incur even more memory, and thus, is not provided in the demo.')

fprintf('\n');

disp('Data loading...... This may take some time......')

load('data_params_WaveCAIPI.mat')

disp('Data loaded.')

% Fully-sampled k-space data: dat_exp[oversampled readout,phase-encoding x,phase-encoding z,1,RF receivers]
% Auto-calibrated B0 modulation maps: maps_B0Evo[oversampled readout(1 wave modulation period),read pixel,phase pixel x, phase pixel z]
% maps_SENSE[read pixel,phase pixel x,phase pixel z,1,RF receivers].
% img_fg: mask[read pixel,phase pixel x,phase pixel z]
% para: parameters

% The SENSE maps/mask' pixel size is reduced to match the grid size for specific undersampling pattern.

%% Retrospective undersampling of the data (acknolwedgement: Dr. Felix Breuer for discussions)

% SENSE recon trick: 
% Truncate k-space data to ensure dimensions are perfect multiples 
% of the undersampling factors for the CAIPI periodic pattern. 
% This guarantees regular aliasing pattern in image-space, 
% as a few equal dirac peaks in the FFT domain of the k-space sampling pattern.

% The grid size adjusted for SENSE recon
para.ntx = floor(para.ntx/(para.nxUS*para.nzUS))*(para.nxUS*para.nzUS);
para.ntz3D = floor(para.ntz3D/(para.nxUS*para.nzUS))*(para.nxUS*para.nzUS);
dat_exp = dat_exp(:,1:para.ntx,1:para.ntz3D, :, :, :, :, :, :);

% Initialize the mask
mask_kxz = zeros(para.ntx, para.ntz3D);

% Define the CAIPI shift
if para.bCAIPI == 0
    d = 0;
else
    d = round(para.nzUS/2);
end

% Find the exact center of k-space
cx = floor(para.ntx/2) + 1;
cz = floor(para.ntz3D/2) + 1;

% Generate the perfectly centered CAIPI lattice
for ix = 1:para.ntx
    % Only sample every nxUS lines (e.g., if cx=128, nxUS=4, sample 128, 132, 124...)
    if mod(ix - cx, para.nxUS) == 0

        % Calculate how many discrete steps away from the center line we are
        m = (ix - cx) / para.nxUS;

        % Calculate the z-shift for this specific line
        shift_z = m * d;

        % Find the first z-index (between 1 and nzUS) that aligns with this shift
        iz_start = mod(cz + shift_z - 1, para.nzUS) + 1;

        % Apply the sampling pattern along the z-direction
        mask_kxz(ix, iz_start:para.nzUS:para.ntz3D) = 1;
    end
end

% Extract phase-encoding steps Lin/Par coordinates for the reconstruction update
[para.Lin, para.Par] = find(mask_kxz);
para.Lin = para.Lin';
para.Par = para.Par';
Lin = para.Lin;
Par = para.Par;
Pi_xz = abs(SymFft(mask_kxz, [1 2]));
[ind_x, ind_z] = find(Pi_xz > (0.7 * max(abs(Pi_xz(:)))));

% Apply retrospective undersampling to k-space data
dat_exp = dat_exp .* permute(mask_kxz, [3, 1, 2]);

%% Specify some local parameters

% In this script, you may not need to tune these below
nRO = para.nty_unOS; % readout k-space point number without oversampling
nC = para.nC; % RF receiver channel number
nOS = para.nyOS_flash; % readout oversampling factor
idx_us_x = para.nxUS; % undersampling factor along phase encoding, x
idx_us_z = para.nzUS; % undersampling factor along phase encoding, z
nRecoPix_y = para.nRecoPix_yx; % in-plane pixel number in recon grid, readout y
nRecoPix_x = para.nRecoPix_xx; % in-plane pixel number in recon grid, phase-encoding x
nRecoPix_z = para.nRecoPix_z; % in-plane pixel number in recon grid, phase-encoding z
nMR = nRO * nOS; % For data acquisition, readout k-space point with oversampling
nGridMR = nRecoPix_y * nOS; % For recon grid, readout k-space point with oversampling
nxShot_intp = para.nxShot_intp; % recon grid size adjusted for SENSE recon, x
nzShot_intp = para.nzShot_intp; % recon grid size adjusted for SENSE recon, z
bSENSE = para.bSENSE; % 1: using multiple RF receivers for joint sampling acceleration with SENSE
bNgAcc = para.bNgAcc; % 1: rapid B0 field modulation ON

% You might tune the following for different joint compression parameters. If so, note,
% the joint compression codes may require additional debugging and tests.
bJointComp = (para.bCompRF == 2); % 1: Joint compression ON, 0: Joint compression OFF
% Joint compression specific parameters
if bJointComp == 1
    ptsPerGroup = para.ntSeg_cs; % the readout k-space point number for one compression group, in a B0 modulation period.
    nJointCs = para.nJointCs; % the joint compression factor
    ptsPerCycle = para.kperiod; % Number of readout points in one B0 modulation cycle
end

% Max absolute value of the sensetivity maps
max_SENSE = max(abs(maps_SENSE(:)));

fprintf('\n');
disp(['The undersampling factor: ', num2str(para.nxUS),' x ',num2str(para.nzUS)])

%% Reorganize dimension for k-space data

dat_exp = permute(dat_exp,[1, 2, 3, 5, 4]);

%% Indices for undersampling, in SENSE-like recon

ind_k = find(mask_kxz == 1);
ind_fg = find(img_fg == 1);
ind_bg = find(img_fg ~= 1);

% Keep data only on reduced FOV in phase encoding direction
rFOV_x = nxShot_intp / idx_us_x;
rFOV_z = nzShot_intp / idx_us_z;
cen_x = floor(nxShot_intp / 2) + 1;
cen_z = floor(nzShot_intp / 2) + 1;
start_x = cen_x - floor(rFOV_x / 2);
end_x = cen_x + floor(rFOV_x / 2) - mod(rFOV_x + 1, 2);
start_z = cen_z - floor(rFOV_z / 2);
end_z = cen_z + floor(rFOV_z / 2) - mod(rFOV_z + 1, 2);

% Crop the aliased FOV
dat_us_ky_xz = SymFft(dat_exp,[2, 3]);
dat_us_ky_xz = dat_us_ky_xz(:, start_x:end_x, start_z:end_z, :, :);

% Reorganize undersampled, cropped data for SENSE-like recon
if bSENSE == 1
    dat_us_ky_xz = permute(dat_us_ky_xz,[1 4 2 3 5]);
    dat_us_ky_xz = reshape(dat_us_ky_xz,[nMR * nC, rFOV_x, rFOV_z]);
end

%% Construct encoding matrix

% Initialize the encoding matrix
ERead = single(1);

% Include B0 wave modulation matrix (1 sinusoidal period)
if bNgAcc == 1
    ERead = ERead .* maps_AutoB0Evo;
    clear maps_B0Evo;
end
ERead = permute(ERead,[1, 5, 2, 3, 4]);

% Include oversampled frequency-encoding
EFe = dftmtx(nGridMR);
EFe = circshift(conj(EFe),[floor(nGridMR/2) floor(nGridMR/2)]);
cen_PE = floor(nGridMR / 2) + 1;
min_PE = cen_PE - floor(nRecoPix_y / 2);
max_PE = cen_PE + ceil(nRecoPix_y / 2) - 1;
EFe = EFe(:, min_PE:max_PE);
EFe = permute(EFe,[1 3 2]);

% Define a wave modulation period (here, the central one) for compression
target_index = nGridMR / 2 + 1;
group_number = ceil(target_index / para.kperiod);
start_idx = (group_number - 1) * para.kperiod + 1;
end_idx = group_number * para.kperiod;
central_group_vector = start_idx : end_idx;
EFe_center = EFe(central_group_vector, :, :);

% Reorganize RF sensitivity maps 
sense_maps_reshape = reshape(maps_SENSE, 1, nRecoPix_y, nxShot_intp, nzShot_intp,[]);
sense_maps_reshape = permute(sense_maps_reshape, [1 5 2 3 4]); 

%% Joint B0-RF Compression

if bJointComp == 1 % if using joint compression

    % Reduce memory of k-space data, eliminating zero-filled phase-encoded
    % steps
    dat_exp = dat_exp .* reshape(mask_kxz,[1, nxShot_intp, nzShot_intp, 1, 1]);
    dat_exp = reshape(dat_exp,[size(dat_exp, 1), size(dat_exp, 2) * size(dat_exp, 3), size(dat_exp, 4)]);
    dat_exp = dat_exp(:, ind_k, :);

    if bSENSE == 1
        dat_exp = permute(dat_exp,[1 3 2]); 
    end

    % Calculate compression target numbers
    % Ensure ptsPerGroup perfectly divides the wave period (ptsPerCycle)

    % In each compression group, within a B0 modulation period, the
    % number of virtual points after joint compression
    compPtsPerGroup = round(ptsPerGroup * nC / nJointCs);

    % Number of compression groups within a B0 modulation period
    numGroupsPerCycle = ptsPerCycle / ptsPerGroup;

    % Reorganize RF sensitivity maps
    maps_SENSE_flat = reshape(permute(maps_SENSE,[5, 1, 2, 3, 4]),[1, nC, nRecoPix_y * nxShot_intp * nzShot_intp]);
    maps_SENSE_flat = single(maps_SENSE_flat(:, :, ind_fg));
    
    % Initialize compression matrix
    matA = zeros(compPtsPerGroup, ptsPerGroup * nC, numGroupsPerCycle);

    % Construct composite B0 encoding matrix (frequency encoding + B0 modulation)
    ERead_temp_SVD = ERead .* EFe_center;
    ERead_temp_SVD = reshape(ERead_temp_SVD, ptsPerCycle,[]);
    ERead_temp_SVD = ERead_temp_SVD(:, img_fg);

    fprintf('\n');
    disp('Joint compression starts......');
    tstJointCs = tic;

    for idt_seg = 1:numGroupsPerCycle % Loop over different compression groups

        t_st = 1 + (idt_seg - 1) * ptsPerGroup;
        t_end = t_st + (ptsPerGroup - 1);

        E_seg = reshape(ERead_temp_SVD(t_st:t_end, :), ptsPerGroup, 1,[]);
        E_joint_pix = bsxfun(@times, maps_SENSE_flat, E_seg); % construct composite encoding matrix
        E_joint_pix = reshape(E_joint_pix, ptsPerGroup * nC, length(ind_fg));

        E_joint_H_pix = E_joint_pix';
        coeff_scale = reshape(sum(conj(E_joint_pix) .* E_joint_pix, 1), 1, length(ind_fg));

        % construct the square matrix P
        matP = (E_joint_pix ./ coeff_scale) * E_joint_H_pix;

        % decompose the square matrix P
        [~, ~, V] = svd(matP, 'econ');

        % Fill the compression matrices
        matA(:, :, idt_seg) = V(:, 1:compPtsPerGroup)'; % Transposed V
    end

    % Handle residues
    res_pts = mod(nGridMR, ptsPerGroup); % if some residue points exist, which do not belong to any compression groups
    if res_pts ~= 0
        
        % Extract the EXACT phase of the residue within the wave cycle
        tres_st = nGridMR - res_pts + 1;
        t_st = mod(tres_st - 1, ptsPerCycle) + 1;
        t_end = t_st + res_pts - 1;

        E_seg = reshape(ERead_temp_SVD(t_st:t_end, :), length(t_st:t_end), 1,[]);
        E_joint_pix = bsxfun(@times, maps_SENSE_flat, E_seg);
        E_joint_pix = reshape(E_joint_pix, length(t_st:t_end) * nC, length(ind_fg));

        coeff_scale = reshape(sum(conj(E_joint_pix) .* E_joint_pix, 1), 1, length(ind_fg));
        matP = (E_joint_pix ./ coeff_scale) * E_joint_pix';
        [~, ~, V] = svd(matP, 'econ');

        % Scale compression points relative to the residue length
        compPtsRes = min(round(res_pts * nC / nJointCs), size(V, 2));
        matA_res = V(:, 1:compPtsRes)';

    end

    disp(['The joint compression compression matrices are calculated, for joint compression factor:', num2str(nC * ptsPerGroup / compPtsPerGroup)]);
    disp(['Time for calculating compression matrices: ', num2str(toc(tstJointCs)), ' s']);
    fprintf('\n');

    tstJointCs_apply = tic;

    numPtsToCompress = nGridMR - res_pts;
    pts_zf = ceil(nGridMR / ptsPerCycle) * ptsPerCycle - numPtsToCompress;
    padded_len = numPtsToCompress + pts_zf; % zero-filled the data for efficiently apply the compression matrices

    if res_pts ~= 0
        tres_st = nGridMR - res_pts + 1;

        mod_idx = mod((tres_st:nGridMR) - 1, ptsPerCycle) + 1;

        ERead_res = ERead(mod_idx, :, :, :, :) .* EFe(tres_st:nGridMR, :, :);
        ERead_res = reshape(ERead_res, size(ERead_res, 1),[]);
        ERead_res = ERead_res(:, img_fg);

        dat_exp_res = dat_exp(tres_st:nGridMR, :, :);
        dat_exp_res = reshape(dat_exp_res, res_pts * size(dat_exp_res, 2), 1, size(dat_exp_res, 3));
        dat_exp_res = pagemtimes(matA_res, dat_exp_res);
        dat_exp_res = reshape(dat_exp_res, size(dat_exp_res, 1),[]);

        ERead_res = reshape(ERead_res, res_pts, 1, 1, size(ERead_res, 2));
        ERead_res = ERead_res .* reshape(maps_SENSE_flat,[1, nC, 1, length(ind_fg)]);
        ERead_res = reshape(ERead_res, res_pts * nC, 1, length(ind_fg));
        ERead_res = pagemtimes(matA_res, ERead_res);
        ERead_res = reshape(ERead_res, size(ERead_res, 1),[]);

        dat_exp = dat_exp(1:numPtsToCompress, :, :);
        dat_exp = padarray(dat_exp,[pts_zf, 0, 0], 0, 'post');
    else
        dat_exp = padarray(dat_exp,[pts_zf, 0, 0], 0, 'post');
    end

    % Apply compression to experimental data
    numCycles = padded_len / ptsPerCycle;
    dat_exp = reshape(dat_exp, ptsPerGroup, numGroupsPerCycle, numCycles, nC, length(ind_k));
    dat_exp = permute(dat_exp,[1, 4, 2, 3, 5]); % ->[ptsPerGroup, nC, numGroupsPerCycle, numCycles, PEx]
    dat_exp = reshape(dat_exp, ptsPerGroup * nC, 1, numGroupsPerCycle, numCycles, length(ind_k));

    % Compress the data
    dat_exp = pagemtimes(matA, dat_exp);
   
    dat_exp = reshape(dat_exp,[], size(dat_exp, 5));
    
    % Crop the zero-filled readout points
    valid_comp_pts = (numPtsToCompress / ptsPerGroup) * compPtsPerGroup;
    dat_exp = dat_exp(1:valid_comp_pts, :);
    
    if res_pts ~= 0
        dat_exp = cat(1, dat_exp, dat_exp_res);
    end
    dat_exp = reshape(dat_exp, size(dat_exp, 1), 1, 1, 1, size(dat_exp, 2));

    disp(['Time for applying compression matrix to k-space data: ', num2str(toc(tstJointCs_apply)), ' s']);
    disp(['(Compression of encoding matrix will be performed during recon)']);
    fprintf('\n');

     % virtual receiver channel = 1, no multiple receivers
    nMR = size(dat_exp, 1);
    nC = 1;
    bSENSE = 0;

    if res_pts ~= 0
        ERead_res_full = zeros(size(ERead_res, 1), size(img_fg, 1) * size(img_fg, 2) * size(img_fg, 3), 'single');
        ERead_res_full(:, ind_fg) = ERead_res;

        % Generate exact background orthogonality for the residues as well
        noise_matrix = exp(1i .* 1e12 .* rand(size(ERead_res_full(:, ind_bg)), 'single')) ...
            .* rand(size(ERead_res_full(:, ind_bg)), 'single') .* max_SENSE;
        ERead_res_full(:, ind_bg) = noise_matrix;

        ERead_res = reshape(ERead_res_full, size(ERead_res, 1), 1, size(img_fg, 1), size(img_fg, 2), size(img_fg, 3));
    else
        ERead_res =[];
    end

    % Map the compressed data into the data variables for recon
    dat_exp = reshape(dat_exp,[], length(ind_k));
    dat_exp_full = zeros(size(dat_exp, 1), nxShot_intp * nzShot_intp);
    dat_exp_full(:, ind_k) = dat_exp;
    dat_exp_full = reshape(dat_exp_full, size(dat_exp_full, 1), nxShot_intp, nzShot_intp);
    dat_exp = dat_exp_full .* reshape(mask_kxz,[1, nxShot_intp, nzShot_intp]);
    dat_us_ky_xz = SymFft(dat_exp, [2, 3]);
    dat_us_ky_xz = dat_us_ky_xz(:, start_x:end_x, start_z:end_z, :, :);
   
    numCycles = padded_len / ptsPerCycle;
    nC_orig = para.nC;

    % Reshape and permute matA to decouple Coil (nC) and Time (ptsPerGroup)
    matA_reshaped = reshape(matA, compPtsPerGroup, ptsPerGroup, nC_orig, numGroupsPerCycle);
    matA_perm = permute(matA_reshaped,[1, 2, 4, 3]); 
    matA_mat = reshape(matA_perm, compPtsPerGroup * ptsPerGroup * numGroupsPerCycle, nC_orig);
else

    % avoid errors caused by joint compression variables
    ERead_res =[];
    numPtsToCompress = nGridMR;
    ptsPerGroup =[];
    matA =[];    
    
    % initiate the variable below to avoid parfor errors
    matA_mat = [];
    compPtsPerGroup= [];
    ptsPerGroup = [];
    numGroupsPerCycle = [];
    numCycles = [];
    padded_len = [];
    numPtsToCompress = [];
end

%% SENSE-like recon

% Pre-generate noise pool for background in the encoding matrix
noise_pool_size = 50000000;
noise_pool = exp(1i .* 1e12 .* rand(noise_pool_size, 1, 'single')) .* rand(noise_pool_size, 1, 'single');
if bJointComp == 1
    noise_pool = noise_pool.*max_SENSE;
end

if bSENSE ~= 1
    recon_temp = single(zeros(rFOV_x * rFOV_z, nRecoPix_y, idx_us_z * idx_us_x, nC));
else
    recon_temp = single(zeros(rFOV_x * rFOV_z, nRecoPix_y, idx_us_z * idx_us_x));
end
dat_us_ky_xz = single(dat_us_ky_xz);

disp('L2 recon starts');
t_reco = tic;

% Parallel reconstruction over reduced FOV phase encoding pixels
parfor idx_pe_rFOV = 1:(rFOV_x * rFOV_z)

    iz_rFOV = ceil(idx_pe_rFOV / rFOV_x);
    ix_rFOV = mod(idx_pe_rFOV, rFOV_x);
    ix_rFOV(ix_rFOV == 0) = rFOV_x;

    % Initialize encoding matrix
    if bSENSE == 1
        enc_aliased_PEs = single(zeros(nMR * nC, nRecoPix_y * idx_us_x * idx_us_z));
    else
        enc_aliased_PEs = single(zeros(nMR, nRecoPix_y * idx_us_x * idx_us_z));
    end

    for idx_pe_overlap = 1:idx_us_z * idx_us_x

        idx_ystart = 1 + (idx_pe_overlap - 1) * nRecoPix_y;
        idx_yend = idx_pe_overlap * nRecoPix_y;

        x_fFOV_dis = -ind_x(idx_pe_overlap) + (floor(nxShot_intp / 2) + 1);
        z_fFOV_dis = -ind_z(idx_pe_overlap) + (floor(nzShot_intp / 2) + 1);

        ix_fFOV = ix_rFOV + (start_x - 1) + x_fFOV_dis;
        iz_fFOV = iz_rFOV + (start_z - 1) + z_fFOV_dis;

        % Handle circular bounds
        if (ix_fFOV <= 0), ix_fFOV = ix_fFOV + nxShot_intp; elseif (ix_fFOV > nxShot_intp), ix_fFOV = ix_fFOV - nxShot_intp; end
        if (iz_fFOV <= 0), iz_fFOV = iz_fFOV + nzShot_intp; elseif (iz_fFOV > nzShot_intp), iz_fFOV = iz_fFOV - nzShot_intp; end

        if bSENSE == 0 % no multiple receivers. single-coil or after joint compression

            % Fetch 1 cycle of the B0 encoding matrix
            ERead_1cycle = ERead(:, :, :, ix_fFOV, iz_fFOV);

            if bJointComp == 0
                ERead_temp = repmat(ERead_1cycle, ceil(nMR / size(ERead_1cycle, 1)), 1, 1, 1, 1);
                ERead_temp = reshape(ERead_temp(1:nMR, :) .* squeeze(EFe(:, 1, :)), nMR, nRecoPix_y);
            else
                
                % Efficient construction of composite readout matrix with
                % joint compression

                % 1. Multiply Compression Matrix (matA) with SENSE maps FIRST
                num_C_orig = size(sense_maps_reshape, 2);
                sense_slice = reshape(sense_maps_reshape(1, :, :, ix_fFOV, iz_fFOV), num_C_orig, nRecoPix_y);

                % matA_mat:[compPts * pts * numGroups, nC] x [nC, Ny]
                matA_S = matA_mat * sense_slice;
                matA_S = reshape(matA_S, compPtsPerGroup, ptsPerGroup, numGroupsPerCycle, nRecoPix_y);

                % 2. Prepare Time-Domain Encoding (B0 * Fourier)
                ERead_full = repmat(ERead_1cycle, numCycles, 1); % [padded_len, 1]

                EFe_main = EFe(1:numPtsToCompress, 1, :);
                if padded_len > numPtsToCompress
                    EFe_main = cat(1, EFe_main, zeros(padded_len - numPtsToCompress, 1, nRecoPix_y, 'like', EFe_main));
                end

                % Combine Time signals:[padded_len, 1, nRecoPix_y]
                E_time = ERead_full .* EFe_main;
                E_time = reshape(E_time, ptsPerGroup, numGroupsPerCycle, numCycles, nRecoPix_y);

                % 3. Fast Tensor Contraction
                B_page = permute(E_time,[1, 3, 2, 4]);

                % pagemtimes directly operates on:[compPts, pts] x [pts, numCycles]
                ERead_comp = pagemtimes(matA_S, B_page);

                % 4. Restore original temporal chronology
                ERead_comp = permute(ERead_comp, [1, 3, 2, 4]);
                numCompPtsTotal = compPtsPerGroup * numGroupsPerCycle * numCycles;
                ERead_temp = reshape(ERead_comp, numCompPtsTotal, nRecoPix_y);

                % 5. Truncate zero-padded tail and append residual points
                valid_comp_pts = (numPtsToCompress / ptsPerGroup) * compPtsPerGroup;
                ERead_temp = ERead_temp(1:valid_comp_pts, :);

                if ~isempty(ERead_res)
                    ERead_res_temp = squeeze(ERead_res(:, 1, :, ix_fFOV, iz_fFOV)); %[compPtsRes, Ny]
                    ERead_temp = cat(1, ERead_temp, ERead_res_temp);
                end
            end

            % 1D SHIFT-RESHAPE EXACT ORTHOGONAL NOISE GENERATION
            fg_mask = reshape(img_fg(:, ix_fFOV, iz_fFOV), 1, nRecoPix_y);
            noise_mask = ~fg_mask;
            num_noise_pixels = sum(noise_mask);
            if num_noise_pixels > 0
                N_r = size(ERead_temp, 1);
                req_elements = N_r * num_noise_pixels;

                start_idx = randi(noise_pool_size - req_elements + 1);

                noise_matrix = reshape(noise_pool(start_idx : start_idx + req_elements - 1), N_r, num_noise_pixels);
                ERead_temp(:, noise_mask) = ERead_temp(:, noise_mask) + noise_matrix;
            end

            enc_aliased_PEs(:, idx_ystart:idx_yend) = ERead_temp;

        else % conventional multiple receiver channels

            % bSENSE == 1 logic
            ERead_temp = ERead(:, :, :, ix_fFOV, iz_fFOV);
            ERead_temp = repmat(ERead_temp, ceil(nMR / size(ERead_temp, 1)), 1);
            ERead_temp = ERead_temp(1:nMR, :,:) .* EFe(:, 1, :);

            fg_mask = reshape(img_fg(:, ix_fFOV, iz_fFOV), 1, nRecoPix_y);
            noise_mask = ~fg_mask;
            num_noise_pixels = sum(noise_mask);

            if num_noise_pixels > 0
                N_r = size(ERead_temp, 1);
                req_elements = N_r * num_noise_pixels;

                start_idx = randi(noise_pool_size - req_elements + 1);

                noise_matrix = reshape(noise_pool(start_idx : start_idx + req_elements - 1), N_r, 1, num_noise_pixels);
                ERead_temp(:, 1, noise_mask) = ERead_temp(:, 1, noise_mask) + noise_matrix;
            end

            enc_aliased_PEs(:, idx_ystart:idx_yend) = reshape(ERead_temp(:, 1, :) .* sense_maps_reshape(1, :, :, ix_fFOV, iz_fFOV),[], nRecoPix_y);
        end
    end

    dat_kx_yz_temp = squeeze(dat_us_ky_xz(:, ix_rFOV, iz_rFOV, :));

    % LSQR solver
    if bSENSE == 0
        recon_unfolded_PEs = single(zeros(size(enc_aliased_PEs, 2), size(dat_kx_yz_temp, 2)));

        for idx_sepRf = 1:size(dat_kx_yz_temp, 2)
            [x,~,~,~,~,~] = lsqr(enc_aliased_PEs, dat_kx_yz_temp(:, idx_sepRf));
            recon_unfolded_PEs(:, idx_sepRf) = x;
        end
    else
        [x,~,~,~,~,~] = lsqr(enc_aliased_PEs, dat_kx_yz_temp);
        recon_unfolded_PEs = x;
    end

    recon_temp(idx_pe_rFOV, :, :, :) = reshape(recon_unfolded_PEs,[1, nRecoPix_y, idx_us_x * idx_us_z, size(recon_unfolded_PEs, 2)]);
end

% Map back to image grid
if bSENSE ~= 1
    recon = single(zeros(nRecoPix_y, nxShot_intp, nzShot_intp, nC));
else
    recon = single(zeros(nRecoPix_y, nxShot_intp, nzShot_intp));
end

for idx_pe_rFOV = 1:(rFOV_x * rFOV_z)
    iz_rFOV = ceil(idx_pe_rFOV / rFOV_x);
    ix_rFOV = mod(idx_pe_rFOV, rFOV_x);
    ix_rFOV(ix_rFOV == 0) = rFOV_x;

    for idx_pe_overlap = 1:idx_us_z * idx_us_x
        recon_unfolded_PEs = reshape(recon_temp(idx_pe_rFOV, :, idx_pe_overlap, :),[nRecoPix_y, 1, 1, size(recon_temp, 4)]);

        x_fFOV_dis = -ind_x(idx_pe_overlap) + (floor(nxShot_intp / 2) + 1);
        z_fFOV_dis = -ind_z(idx_pe_overlap) + (floor(nzShot_intp / 2) + 1);

        ix_fFOV = ix_rFOV + (start_x - 1) + x_fFOV_dis;
        iz_fFOV = iz_rFOV + (start_z - 1) + z_fFOV_dis;

        if (ix_fFOV <= 0), ix_fFOV = ix_fFOV + nxShot_intp; elseif (ix_fFOV > nxShot_intp), ix_fFOV = ix_fFOV - nxShot_intp; end
        if (iz_fFOV <= 0), iz_fFOV = iz_fFOV + nzShot_intp; elseif (iz_fFOV > nzShot_intp), iz_fFOV = iz_fFOV - nzShot_intp; end

        recon(:, ix_fFOV, iz_fFOV, :) = recon_unfolded_PEs;
    end
end

tdur_reco = toc(t_reco);
disp(['L2 recon takes total time: ', num2str(tdur_reco), ' s']);
fprintf('\n');

para.tdur_reco = tdur_reco;

recon = sqrt(sum(recon .* conj(recon) ./ size(recon, 4), 4));

% Map to the image grid for the original matrix size
recon = imresize(recon, [nRecoPix_y nRecoPix_x]);
recon = imresize(permute(recon, [1 3 2]),[nRecoPix_y nRecoPix_z]);
recon = permute(recon, [1 3 2]);

%% Display the recon.

figure
imagesc(abs(rot90(recon(:,:,73),1)))
colormap(gray)
if bJointComp==1
    title(['3D CS recon, joint compression, ', 'recon ',num2str(round(para.tdur_reco,1)), ' s'])
end

fprintf('\n');
disp('This script only provides you a basic demo about the benefits of the joint compression technique.')
disp('The implementation can be further optimized.')

