%% Descriptions

% This script is a basic demo of the joint compression technique
% for 3D GRE data (2025-07-02, in-vivo, 9.4T human scanner with Wave-CAIPI using scanner gradient modulations)
% with rapid B0 field modulation (readout oversampling),
% and 32 RF receivers,
% using compressed sensing reconstruction (FISTA).

% With this implementation of CS recon, RF array compression cannot run,
% because the peak memory still exceed our server's limit. So, we only
% provide joint compression followed by CS recon.

% In this implementation, the 3D readout encoding matrix is explicitly
% written. This can be optimized by e.g., only writing readout encoding matrix
% across a B0 modulation period, and reusing it for different periods, to
% save memory. Please run this demo script with RAM > GB, for testing in
% the sense of proof-of-concept.

% Please cite the paper:
% R.Tian, K.Scheffler, "Group-Patch Joint Compression: Compressing Dynamic B0 and Static RF Spatial Modulations Across k-Space Subregion Groups for Highly Accelerated MRI," Magnetic Resonance in Medicine, (2026), https://doi.org/10.1002/mrm.70439.
% See Figure 8 in the main manuscript for this dataset.

% For questions, please contact Rui Tian
% (rui.tian@tuebingen.mpg.de/ruitianwater@outlook.com)

%% Environment

% Add ToolBox to the path, for FFT, Wavelet((c) Michael Lustig 2007), and TV((c) Michael Lustig 2007) functions
addpath(genpath('./'))

%% Load data and parameters

fprintf('\n');
disp('Warning: This script was tested with a compute node with RAM 1T, for proof-of-concept CS recon.')
disp('If your compute node does not support high RAM, you may have to optimize the CS implementation to be more memory efficient, or check the other examples first.')
fprintf('\n');

disp('Data loading, may take some time......')

load('data_param_CSWave.mat')

disp('Data loaded.')

% Fully-sampled k-space data: dat_exp[oversampled readout,phase-encoding x,phase-encoding z,1,RF receivers]
% Auto-calibrated B0 modulation maps: maps_B0Evo[oversampled readout(1 wave modulation period),read pixel,phase pixel x, phase pixel z]
% maps_SENSE[read pixel,phase pixel x,phase pixel z,1,RF receivers]
% img_fg: mask[read pixel,phase pixel x,phase pixel z]
% para: parameters

%% Specify some local parameters

% In this script, you may not need to tune these below
nRO = para.nty_unOS; % readout k-space point number without oversampling
nx = para.ntx; % phase encoding k-space point number, along x
nz = para.ntz3D; % phase encoding k-space point number, along z
nC = para.nC; % RF receiver channel number
nOS = para.nyOS_flash;  % readout oversampling factor
idx_us_x = para.idx_usx; % undersampling factor along phase encoding, x, not used in CS here.
idx_us_z = para.idx_usz; % undersampling factor along phase encoding, z, not used in CS here.
nRecoPix_y = para.nRecoPix_yx; % in-plane pixel number in recon grid, readout y
nRecoPix_x = para.nRecoPix_xx; % in-plane pixel number in recon grid, phase-encoding x
nRecoPix_z = para.nRecoPix_z;  % in-plane pixel number in recon grid, phase-encoding z
nGridMR = nRecoPix_y*nOS;  % For recon grid, readout k-space point with oversampling
nMR = nRO*nOS; % For data acquisition, readout k-space point with oversampling
bSENSE = para.bSENSE;  % 1: using multiple RF receivers for joint sampling acceleration with SENSE
bNgAcc = para.bNgAcc; % 1: rapid B0 field modulation ON
bJointComp = para.bCompRF==2;  % 1: Joint compression ON, 0: Joint compression OFF
bRegSample=para.bRegSample; % 1: Compressed-sensing with L1 regularization is ON, as this script
bNLReco = para.bNLReco; % 1: Compressed-sensing with L1 regularization is ON, as this script

% You might tune the following to change regularization strengths
lambda_TV = para.lambda_TV; % coefficient for TV regularization term. higher->stronger
lambda_walet = para.lambda_walet; % coefficient for wavelet regularization term. higher->stronger
bWaThres = para.bWaThres; % 1: global wavelet threshold, 2: level-dependent wavelet threshold
para.kperiod; % This is the sinusoidal period (45 oversampled readout points) of rapid B0 modulation for this dataset.
if bJointComp==1 % if joint compression is ON
    % This dataset has B0 modulation with period of 45 readout k-space points (including 8x oversampling)
    ntSeg_cs = para.ntSeg_cs; % the readout k-space point number for one compression group, in a B0 modulation period.
    nJointCs = para.nJointCs; % the joint compression factor
end

%% Explicitly synthesize the entire readout wave modulation matrix, from a segment across one B0 wave modulation period only.

fprintf('\n');
disp('Explicitly synthesizing the entire readout wave modulation matrix.')
disp('Current implementation can be optimized, by reusing the smaller matrix across only one B0 wave modulation.')

% Explicitly generate the readout encoding model. Repeat B0 wave modulation across readout.
ERead = repmat(maps_AutoB0Evo,[ceil(nMR/size(maps_AutoB0Evo,1)),1,1,1]); clear maps_AutoB0Evo;
ERead = ERead(1:nMR,:,:,:);
nNull=14; ERead(1:nNull,:,:,:) = 1; % Null the first 14 points to account for gradient idle time. Can be removed depending on sequence implementations.

mem_GB = prod(size(ERead),'all')*8*1e-9;
X = ['Readout B0 wave modulation matrix : ',num2str(mem_GB),'GB, is ready'];
disp(X)

fprintf('\n');
mem_GB = nC*prod(size(ERead),'all')*8*1e-9;
X = ['Composite readout encoding matrix without compression will be: ',num2str(mem_GB),'GB'];
disp(X)

%% Reorganize dimension for raw k-space data

% dat_exp[ny_OS,nx,nz3D,nz2D->1,nC] -> [ny_OS,nPEx_intlp,nPEz_intlp,nC,nz2D->1]
dat_exp = permute(dat_exp,[1,2,3,5,4]);

%% Load and apply retrospective undersampling mask

% Load from saved variable
if  bRegSample==3
    load('mask_kxz_Y230X112y3z2C10.mat'); % variable density poisson disc mask, generated from BART
    fprintf('\n');
    disp(['The 3D undersampling factor: ', num2str(prod(size(mask_kxz))/sum(mask_kxz(:)))])
end

% mask index
mask_kxz = single(mask_kxz); para.mask_kxz = mask_kxz;
img_fg = single(img_fg);
[ind_kx,ind_kz] = find(mask_kxz==1);
ind_k = find(mask_kxz==1);
[ind_y,ind_x,ind_z] = find(img_fg==1);
ind_fg = find(img_fg==1);
sz_kmask = size(mask_kxz);
sz_fg = size(img_fg);

% Apply undersampling mask
dat_exp = dat_exp.*reshape(mask_kxz,1,nRecoPix_x,nRecoPix_z);

% Keep the undersampling data in image domain
img_exp_us = SymFft(dat_exp,[1 2 3]);
img_exp_us_sos = sqrt(sum(img_exp_us.*conj(img_exp_us),4)); % Aliased image from FFT recon, for optional check

% Reduce memory by keeping only sampled phase-encoded steps
dat_exp = reshape(dat_exp,[size(dat_exp,1),size(dat_exp,2)*size(dat_exp,3),size(dat_exp,4)]);
dat_exp = dat_exp(:,ind_k,:);

% Reorganize data dimension given multiple receiver channels.
if bSENSE == 1
    dat_exp = permute(dat_exp,[1 3 2]);
end

%% Composite readout encoding matrix

% Construct frequency-encoding matrix for Cartesian sampling by linear gradient
EFe = dftmtx(nGridMR);
EFe = circshift(conj(EFe),[floor(nGridMR/2) floor(nGridMR/2)]);
cen_PE = floor(nGridMR/2)+1;
min_PE = cen_PE - floor(nRecoPix_y/2);
max_PE = cen_PE + ceil(nRecoPix_y/2)-1;
EFe = EFe(:,min_PE:max_PE);

% Include frequency-encoding due to scanner gradient projection
ERead = ERead.*EFe;
ERead = reshape(ERead,nMR,[]);
ERead = single(ERead(:,ind_fg));

% Include sensitivity encoding due to RF receiver channels
sense_maps_reshape=0;
if bSENSE == 1
    para.recnC = size(maps_SENSE,5);
    if bJointComp == 0 % without joint compression
        sense_maps_reshape = reshape(maps_SENSE,[1,nRecoPix_y*nRecoPix_x*nRecoPix_z,para.recnC]);
        ERead = ERead.*sense_maps_reshape(:,ind_fg,:); clear sense_maps_reshape;
        ERead = permute(ERead,[1 3 2]);
        ERead = reshape(ERead,[],length(ind_fg));
    end
else
    para.recnC=1; % virtual RF channel -> 1, due to joint compression
end

%% Joint compression

if bJointComp == 1 % Joint compression is mandatory for the current CS implementation to run.

    % ntSeg_cs: the number of readout points in a segment for compression
    ntnC_cs = ntSeg_cs*nC/nJointCs; % The targer (after) compressed number for RF chs and readout time points, in a compression group

    % prepare variables
    maps_SENSE = reshape(permute(maps_SENSE,[5,1,2,3,4]),[1,nC,nRecoPix_y*nRecoPix_x*nRecoPix_z]);
    maps_SENSE = single(maps_SENSE(:,:,ind_fg));
    matA = single(zeros(ntnC_cs,ntSeg_cs*nC,para.kperiod/ntSeg_cs));

    disp(['Joint compression starts......'])
    tstJointCs = tic;

    % Calculating compression matrices in different compression groups
    for idt_seg = 1:(para.kperiod/ntSeg_cs)

        % index for readout segment, a compression group
        t_st = 1+(idt_seg-1)*ntSeg_cs;
        t_end = t_st +(ntSeg_cs-1);

        % select and reshape parts of ERead, a compression group
        E_seg = reshape(ERead(t_st:t_end,:),ntSeg_cs,1,[]);

        E_joint_pix = bsxfun(@times,maps_SENSE,E_seg);

        E_joint_pix = reshape(E_joint_pix,ntSeg_cs*nC,length(ind_fg));
        E_joint_H_pix = E_joint_pix';

        coeff_scale = reshape(sum(conj(E_joint_pix) .* E_joint_pix, 1),1,length(ind_fg)); % [1 x p]

        matP = (E_joint_pix./coeff_scale)*E_joint_H_pix;

        [U,S,V] = svd(matP,'econ');

        VH = V';

        matA(:,:,idt_seg)= VH(1:ntnC_cs,:);

    end

    % There there a few residue data points not belonging to
    % sets of every ntSeg_cs readout points (not from any compression groups)
    if mod(nGridMR,ntSeg_cs)~=0

        % index for readout segment
        t_end = nGridMR;
        t_st = t_end - (mod(nGridMR,ntSeg_cs)) +1;

        % select and reshape parts of ERead
        E_seg = reshape(ERead(t_st:t_end,:),length(t_st:t_end),1,[]);

        E_joint_pix = bsxfun(@times,maps_SENSE,E_seg);

        E_joint_pix = reshape(E_joint_pix,length(t_st:t_end)*nC,length(ind_fg));
        E_joint_H_pix = E_joint_pix';

        coeff_scale = reshape(sum(conj(E_joint_pix) .* E_joint_pix, 1),1,length(ind_fg)); % [1 x p]

        matP = (E_joint_pix./coeff_scale)*E_joint_H_pix;

        [U,S,V] = svd(matP,'econ');

        VH = V';

        ntnC_cs_last = round(ntSeg_cs*nC/nJointCs); % compress to the same number of points

        matA_res= VH(1:ntnC_cs_last,:);

    end

    fprintf('\n')
    X = (['The joint compression compression matrices are calculated, for joint compression factor:',num2str(nC*ntSeg_cs/ntnC_cs)]);
    disp(X)
    fprintf('\n')

    para.tcs_transformation = toc(tstJointCs);
    disp(['Time for calculating compression matrices: ',num2str(para.tcs_transformation),' s'])
    fprintf('\n')

    tstJointCs_apply = tic;

    if mod(nGridMR,ntSeg_cs)~=0 % If remaining points

        % for remaining points only
        tres_ed = nGridMR;
        tres_st = tres_ed - mod(nGridMR,ntSeg_cs) +1;

        % Save the additional remained points for ERead and data
        ERead_res = ERead(tres_st:tres_ed,:);
        dat_exp_res = dat_exp(tres_st:tres_ed,:,:);

        % periodic sets of compression
        tsegs_st = 1;
        tsegs_ed_nzf = tres_st-1;% readout point number wo. zero-filled
        tsegs_zf = ceil(nGridMR/para.kperiod)*para.kperiod-tsegs_ed_nzf;
        tsegs_ed = tsegs_ed_nzf+tsegs_zf;

        % Truncate the original data and ERead
        dat_exp = dat_exp(tsegs_st:tsegs_ed_nzf,:,:);
        ERead = ERead(tsegs_st:tsegs_ed_nzf,:);

        dat_exp = padarray(dat_exp,[tsegs_zf,0,0],0,'post');
        ERead = padarray(ERead,[tsegs_zf,0],0,'post');

    else % periodic sets of compression
        tsegs_st = 1;
        tsegs_ed = nGridMR;
    end

    % zero filled the readout points to compensate remaining points,
    % re-used in wave caipi
    if round(length(tsegs_st:tsegs_ed)/para.kperiod)~=(length(tsegs_st:tsegs_ed)/para.kperiod)
        if mod(para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod),ntSeg_cs)~=0
            error('Error! Requires reprogramming of compressed groups. The remained readout pts cannot be compressed by given compression matrices.')
        end
        dat_exp = padarray(dat_exp,[para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod),0,0],0,'post');
        ERead = padarray(ERead,[para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod),0],0,'post');
        tsegs_ed = tsegs_ed+para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod);
    end

    % Apply compression to the data with periodic sets
    dat_exp = reshape(dat_exp,...
        ntSeg_cs,...
        para.kperiod/ntSeg_cs,...
        length(tsegs_st:tsegs_ed)/para.kperiod,...
        nC,...
        length(ind_k));
    dat_exp = permute(dat_exp,[1,4,2,3,5]);
    dat_exp = reshape(dat_exp,...
        ntSeg_cs*nC,...
        1,...
        para.kperiod/ntSeg_cs,...
        length(tsegs_st:tsegs_ed)/para.kperiod,...
        length(ind_k)); % [nToBeComps,1,sets of comp. matrix,different mod. periods,phase encoding]
    dat_exp_cs = pagemtimes(matA,dat_exp);

    % Apply compression to the readout encoding matrix with periodic sets
    ERead = reshape(ERead,ntSeg_cs,para.kperiod/ntSeg_cs,length(tsegs_st:tsegs_ed)/para.kperiod,length(ind_fg));
    ERead = permute(ERead,[1,3,4,2]); % ->[ntSeg_cs,length(tsegs_st:tsegs_ed)/para.kperiod,length(ind_fg),para.kperiod/ntSeg_cs]
    ERead_cs = single(zeros(ntnC_cs,1,length(tsegs_st:tsegs_ed)/para.kperiod,length(ind_fg),para.kperiod/ntSeg_cs)); %[compressed#,comp.seg.,yxz_mask]
    for idx_mod = 1:(para.kperiod/ntSeg_cs)
        E_seg = ERead(:,:,:,idx_mod);
        E_seg = reshape(E_seg,...
            ntSeg_cs,...
            1,...
            length(tsegs_st:tsegs_ed)/para.kperiod,...
            length(ind_fg));
        E_seg = E_seg.*reshape(maps_SENSE,[1,nC,1,length(ind_fg)]);
        E_seg = reshape(E_seg,ntSeg_cs*nC,...
            1,...
            length(tsegs_st:tsegs_ed)/para.kperiod,...
            length(ind_fg)); % [nToBeComps,1,sets of comp. matrix,different mod. periods,phase encoding]
        ERead_cs(:,:,:,:,idx_mod) = pagemtimes(matA(:,:,idx_mod),E_seg);
    end
    ERead_cs = permute(ERead_cs,[1,5,3,4,2]);
    ERead_cs = reshape(ERead_cs,ntnC_cs/ntSeg_cs*length(tsegs_st:tsegs_ed),length(ind_fg));

    % Compress the ERead or data with remained readout points
    if mod(nGridMR,ntSeg_cs)~=0

        ERead_res = reshape(ERead_res,length(tres_st:tres_ed),1,1,size(ERead_res,2));
        ERead_res = ERead_res.*reshape(maps_SENSE,[1,nC,1,length(ind_fg)]);
        ERead_res = reshape(ERead_res,length(tres_st:tres_ed)*nC,1,length(ind_fg));
        dat_exp_res = reshape(dat_exp_res,length(tres_st:tres_ed)*size(dat_exp_res,2),1,size(dat_exp_res,3));

        ERead_res = pagemtimes(matA_res,ERead_res);
        dat_exp_res = pagemtimes(matA_res,dat_exp_res);

        ERead_res = reshape(ERead_res,size(ERead_res,1),[]);
        ERead_cs = cat(1,ERead_cs,ERead_res);

        dat_exp_res = reshape(dat_exp_res,size(dat_exp_res,1),[]);
        dat_exp_cs = reshape(dat_exp_cs,[],size(dat_exp_cs,5));
        dat_exp_cs = cat(1,dat_exp_cs,dat_exp_res);

        % compatible with the other cases
        dat_exp_cs = reshape(dat_exp_cs,size(dat_exp_cs,1),1,1,1,size(dat_exp_cs,2));
    end

    % remove the zero-filled points. nreused for wave caipi
    if nGridMR~=length(tsegs_st:tsegs_ed)
        nRes_temp = (length(tsegs_st:tsegs_ed)-nGridMR)*nC/nJointCs;
        ERead_cs = ERead_cs(1:(end-nRes_temp),:);
        dat_exp_cs = reshape(dat_exp_cs,[],size(dat_exp_cs,5));
        dat_exp_cs = dat_exp_cs(1:(end-nRes_temp),:);
    end

    para.tcs_apply = toc(tstJointCs_apply);
    disp(['Time for applying compression matrix: ',num2str(para.tcs_apply),' s'])
    fprintf('\n')

    clear ERead ; % save memory
    clear dat_exp;
    clear E_seg;

    nMR = size(ERead_cs,1);nC=1;

else
    ERead_cs = ERead;clear ERead;
    dat_exp_cs = dat_exp; clear dat_exp;
end

%% Reorganize data dimensions for compressed sensing recon. The implementation may be further optimized to save memory. 

disp('Reorganizes data dimensions for CS recon......, current implementation can be further optimized to save memory.')

% Map compressed encoding matrix with only sampled phase encoded steps back
% to the matrix that include the zero-zilled phase encoded steps
ERead_full = single(zeros(size(ERead_cs,1),size(img_fg,1)*size(img_fg,2)*size(img_fg,3)));
ERead_full(:,ind_fg) = ERead_cs;
ERead_full = reshape(ERead_full,size(ERead_cs,1),size(img_fg,1),size(img_fg,2),size(img_fg,3));
ERead_cs  = ERead_full;clear ERead_full;

fprintf('\n');
mem_GB = size(ERead_cs,1)*size(img_fg,1)*size(img_fg,2)*size(img_fg,3)*8*1e-9;
X = ['Composite readout matrix used for recon, after joint compression: ',num2str(mem_GB),'GB'];
disp(X)

% Prepare the adjoint encoding matrix for CS recon, to avoid regenerating it during iteration. 
ERead_cs_H = reshape(ERead_cs,size(ERead_cs,1),[]);
ERead_cs_H = ERead_cs_H';
ERead_cs_H = reshape(ERead_cs_H,size(img_fg,1),size(img_fg,2),size(img_fg,3),size(ERead_cs_H,2));
ERead_cs_H = permute(ERead_cs_H,[1,4,2,3]);

%% FISTA recon of CS-Wave

% reshape data into 1D
dat_exp_cs = dat_exp_cs(:);

% Empirical normalization factor for encoding matrix
norm_A =  para.sReco;
L=1.1;
ERead_cs = ERead_cs./norm_A;
ERead_cs_H = ERead_cs_H./norm_A;

% Initialization
u0 = single(zeros(length(ind_y),1));
z0 = single(zeros(length(ind_y),1));
t0 = single(1);
nIter = 40;

disp('Iterative reconstruction (FISTA) starts')
loss_L2_history = [];
loss_L1_history = [];

if bNLReco==1
    ct_tv = 0;
    t_nl = tic;
    for idx_tv = lambda_TV
        ct_tv = ct_tv +1;
        ct_wave = 0;
        for idx_wave = lambda_walet 
            ct_wave = ct_wave+1;

            for idx_Iter=1:nIter

                % FISTA iteration
                if idx_Iter == 1 % Take initialized values
                    u_this = u0;
                    z_this = z0;
                    t_this = t0;
                else % Take updated values from the last iteration
                    u_this = u_next;
                    z_this = z_next;
                    t_this = t_next;
                end

                img0 = Afun_NGSENSE_fft(dat_exp_cs,'transp',ERead_cs_H,sz_kmask,ind_k,ind_kx,ind_kz,sz_fg,ind_fg,ind_y,ind_x,ind_z);
                data_est = Afun_NGSENSE_fft(u_this,'notransp',ERead_cs,sz_kmask,ind_k,ind_kx,ind_kz,sz_fg,ind_fg,ind_y,ind_x,ind_z);
                img_est = Afun_NGSENSE_fft(data_est,'transp',ERead_cs_H,sz_kmask,ind_k,ind_kx,ind_kz,sz_fg,ind_fg,ind_y,ind_x,ind_z);

                [deri_TV,cost_TV] = apply_TV3D(u_this,sz_fg,ind_fg,idx_tv);

                grad = (1/L).*(img0-img_est);
                z_next = u_this+grad;
                z_next = z_next-(1/L).*deri_TV(img_fg==1);

                z_next = apply_Wavelet(z_next,size(img_fg),img_fg,bWaThres,idx_wave);
                z_next = z_next(img_fg==1);

                % Update the inversion time
                t_next = 0.5*(1+sqrt(1+4*t_this^2));

                % Update the input to the next FISTA iteration
                u_next = z_next + (t_this-1)/t_next*(z_next-z_this);

            end
        end
    end

    tdur_nl = toc(t_nl);
    disp(['Nonlinear recon takes total time: ',num2str(tdur_nl), 's']);

    recon_temp = zeros([nRecoPix_y,nRecoPix_x,nRecoPix_z]);
    recon_temp(ind_fg) = u_next;
    recon(:,:,:,ct_tv,ct_wave) = recon_temp;

else

    t_nl = tic;
    for idx_Iter=1:nIter

        % FISTA iteration

        if idx_Iter == 1 % Take initialized values
            u_this = u0;
            z_this = z0;
            t_this = t0;
        else % Take updated values from the last iteration
            u_this = u_next;
            z_this = z_next;
            t_this = t_next;
        end

        img0 = Afun_NGSENSE_fft(dat_exp_cs,'transp',ERead_cs_H,sz_kmask,ind_k,ind_kx,ind_kz,sz_fg,ind_fg,ind_y,ind_x,ind_z);
        data_est = Afun_NGSENSE_fft(u_this,'notransp',ERead_cs,sz_kmask,ind_k,ind_kx,ind_kz,sz_fg,ind_fg,ind_y,ind_x,ind_z);
        img_est = Afun_NGSENSE_fft(data_est,'transp',ERead_cs_H,sz_kmask,ind_k,ind_kx,ind_kz,sz_fg,ind_fg,ind_y,ind_x,ind_z);

        cost_L2 = sqrt(sum((dat_exp_cs-data_est).*conj(dat_exp_cs-data_est),'all'));
        disp(['Iteration step:',num2str(idx_Iter),', L2 cost: ',num2str(cost_L2)])

        grad = (1/L).*(img0-img_est);
        z_next = u_this+grad;

        % Update the inversion time
        t_next = 0.5*(1+sqrt(1+4*t_this^2));

        % Update the input to the next FISTA iteration
        u_next = z_next + (t_this-1)/t_next*(z_next-z_this);

    end
    tdur_nl = toc(t_nl);
    disp(['L2 recon takes total time: ',num2str(tdur_nl), 's']);

    recon_temp = single(zeros([nRecoPix_y,nRecoPix_x,nRecoPix_z]));
    recon_temp(ind_fg) = u_next;
    recon = recon_temp;
end

para.tdur_iterAlgorithm_s = tdur_nl;


%% Display the recon.

figure
imagesc(abs(flip(recon(:,:,60),1)))
colormap(gray)
if bJointComp==1
    title(['3D CS recon, joint compress ',num2str(round(para.tcs_transformation+para.tcs_apply,1)),' s, recon ',num2str(round(tdur_nl,1)), ' s'])
end

fprintf('\n');
disp('This script only provides you a basic demo about the benefits of the joint compression technique.')
disp('The implementation can be further optimized.')

