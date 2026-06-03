%% Descriptions

% This script is a basic demo of the joint compression technique
% for 2D GRE data (2025-06-18, in-vivo, 9.4T human scanner with 8-channel local B0 coils)
% with rapid B0 field modulation (readout oversampling),
% and 32 RF receivers,
% using compressed sensing reconstruction (FISTA).

% For comparison, data with 4x RF array compression is also provided.
% Please manually change the loaded data name to compare the speed.

% In this implementation, the 2D readout encoding matrix is explicitly
% written. This can be optimized by e.g., only writing readout encoding matrix
% across a B0 modulation period, and reusing it for different periods, to
% save memory. Nevertheless, this issue is not crucial for 2D.

% Please cite the paper:
% R.Tian, K.Scheffler, "Group-Patch Joint Compression: Compressing Dynamic B0 and Static RF Spatial Modulations Across k-Space Subregion Groups for Highly Accelerated MRI," Magnetic Resonance in Medicine, (2026), https://doi.org/10.1002/mrm.70439.
% See Supporting Information Figure S3 for this dataset.

% For questions, please contact Rui Tian
% (rui.tian@tuebingen.mpg.de/ruitianwater@outlook.com)

%% Environment

% Add ToolBox to the path, for FFT, Wavelet((c) Michael Lustig 2007), and TV((c) Michael Lustig 2007) functions
addpath(genpath('./'))

%% Load data and parameters

load('data_param_2D_JCS.mat')
% load('data_param_2D_RFcompression.mat')

fprintf('\n');
disp('Data Loaded.')

% Fully-sampled k-space data: dat_exp[oversampled readout,phase-encoding,1,1,RF receivers]
% Auto-calibrated B0 modulation maps: maps_B0Evo[oversampled readout,read pixel,phase pixel]
% maps_SENSE[read pixel,phase pixel,1,1,RF receivers]
% idx_z2D: slice number for multi-slice experiments
% img_fg: mask
% para: parameters

%% Specify some local parameters

% In this script, you may not need to tune these below
nRO = para.nty_unOS; % readout k-space point number without oversampling
nx = para.ntx; % phase encoding k-space point number
nC = para.nC; % RF receiver channel number
nOS = para.nyOS_flash; % readout oversampling factor
idx_us_x = para.idx_usx; % undersampling factor along phase encoding
nRecoPix_yx = para.nRecoPix_yx; % in-plane pixel number in recon grid
nNgCh = para.nNgCh; % local B0 coil channel
nMR = nRO*nOS; % readout k-space point number with oversampling
nGridMR = nRecoPix_yx*nOS; % For recon grid, readout k-space point with oversampling
bSENSE = para.bSENSE; % 1: using multiple RF receivers for joint sampling acceleration with SENSE
bNgAcc = para.bNgAcc; % 1: rapid B0 field modulation ON
bJointComp = para.bCompRF==2; % 1: Joint compression ON, 0: Joint compression OFF
bNLReco = para.bNLReco; % 1: Compressed-sensing with L1 regularization is ON, as this script
bWaThres = para.bWaThres; % 1: global wavelet threshold, 2: level-dependent wavelet threshold
para.kperiod; % This is the sinusoidal period (45 oversampled readout points) of rapid B0 modulation for this dataset.

% You might tune the following to change regularization strengths
lambda_TV = para.lambda_TV; % coefficient for TV regularization term. higher->stronger
lambda_walet = para.lambda_walet; % coefficient for wavelet regularization term. higher->stronger
if bJointComp==1 % if joint compression is ON
    % This dataset has B0 modulation with period of 45 readout k-space points (including 8x oversampling)
    ntSeg_cs = para.ntSeg_cs; % the readout k-space point number for one compression group, in a B0 modulation period.
    nJointCs = para.nJointCs; % the joint compression factor
end

%% RF array compression

if para.bCompRF ==1

    disp('RF-only compression starts......')

    maps_SENSE_cal = squeeze(permute(maps_SENSE,[1,2,3,5,4]));%[read,phase,(3Dslice),RF,2Dslice]

    tstRFCs = tic;
    [matA] = ComputeMat_CSRF(maps_SENSE_cal,img_fg,para.nCompRF);
    para.tRFcs_transformation = toc(tstRFCs);
    fprintf('\n');
    disp(['Time for calculating RF compression matrix: ',num2str(para.tRFcs_transformation),' s'])

    dat_exp = permute(dat_exp,[1,2,5,3,4]);
    maps_SENSE = permute(maps_SENSE,[1,2,5,3,4]);

    tstRFCs = tic;
    [dat_exp,maps_SENSE] = CompressRF(dat_exp,maps_SENSE,matA);

    para.tRFcs_apply = toc(tstRFCs);
    fprintf('\n');
    disp(['Time for applying RF compression matrix: ',num2str(para.tRFcs_apply),' s'])
    fprintf('\n')

    dat_exp = permute(dat_exp,[1,2,4,5,3]);
    maps_SENSE = permute(maps_SENSE,[1,2,4,5,3]);

end

%% Swap input data dimensions for further processing

% dat_exp[ny_OS,nx,nz3D,nz2D->1,nC] -> [ny_OS,nPEx_intlp,nPEz_intlp,nC,nz2D->1]
dat_exp = permute(dat_exp,[1,2,3,5,4]);

%% Retrospective undersampling mask

% Initialize the mask (interpolated size)
mask_kxz = zeros(nRecoPix_yx,1);

disp(['The undersampling factor: ', num2str(idx_us_x)])

% Define the sampling point in the mask
mask_kxz(1:idx_us_x:end) = 1;
mask_kxz = single(mask_kxz);
img_fg = single(img_fg);

% mask index in image and k-space
[ind_kx,ind_kz] = find(mask_kxz==1);
ind_k = find(mask_kxz==1);
[ind_y,ind_x,ind_z] = ind2sub(size(img_fg),find(img_fg));
ind_fg = find(img_fg==1);
sz_kmask = size(mask_kxz);
sz_fg = size(img_fg);

% Apply undersampling mask to fully-sampled k-space data
dat_exp = dat_exp.*reshape(mask_kxz,1,nRecoPix_yx,1);

% Keep the undersampling data in image domain for optional check.
img_exp_us = SymFft(dat_exp,[1 2 3]);
img_exp_us_sos = sqrt(sum(img_exp_us.*conj(img_exp_us),4));

% Reduce memory by discarding omitted phase-encoded steps
dat_exp = reshape(dat_exp,[size(dat_exp,1),size(dat_exp,2)*size(dat_exp,3),size(dat_exp,4)]);
dat_exp = dat_exp(:,ind_k,:);

% Reorganize the data dimension for multiple receivers
if bSENSE == 1
    dat_exp = permute(dat_exp,[1 3 2]);
end

%% Prepare readout encoding matrix

ERead = single(1);

% If rapid B0 modulation ON, take the auto-calibrated B0 modulation matrix
if bNgAcc==1
    ERead = ERead.*maps_B0Evo; clear maps_B0Evo;
end

% Encoding matrix for
% Cartesian sampling by linear gradient
% - > oversampled frequency-encoding
EFe = dftmtx(nGridMR);
EFe = circshift(conj(EFe),[floor(nGridMR/2) floor(nGridMR/2)]);
cen_PE = floor(nGridMR/2)+1;
min_PE = cen_PE - floor(nRecoPix_yx/2);
max_PE = cen_PE + ceil(nRecoPix_yx/2)-1;
EFe = EFe(:,min_PE:max_PE); % [nty_RO,nRecoPix_yx]
ERead = ERead.*EFe;
ERead = reshape(ERead,nMR,[]);
ERead = single(ERead(:,ind_fg));

% Encoding matrix for RF receive sensitivity encoding
sense_maps_reshape=0;
para.recnC = size(maps_SENSE,5);
if bJointComp == 0 % if no joint compression, readout amtrix combined with sense matrix
    sense_maps_reshape = reshape(maps_SENSE,[1,nRecoPix_yx*nRecoPix_yx,para.recnC]);
    ERead = ERead.*sense_maps_reshape(:,ind_fg,:); clear sense_maps_reshape;
    ERead = permute(ERead,[1 3 2]);
    ERead = reshape(ERead,[],length(ind_fg));
end

%% Joint compression to reduce the reeadout model size

if bJointComp == 1 % Joint compression ON

    ntnC_cs = ntSeg_cs*nC/nJointCs; % the number of virtual k-space points compressed from (a reaodut segment + all receiver channels)

    if mod(nGridMR,ntSeg_cs)~=0 % Here, the total readout point number = integer x readout point number in a segment, for convenience processing
        error('Compression in readout time domain is not divided into interger number of regions')
    end

    % Reorganize sensitivity matrix
    maps_SENSE = reshape(permute(maps_SENSE,[5,1,2,3,4]),[1,nC,nRecoPix_yx*nRecoPix_yx]);
    maps_SENSE = single(maps_SENSE(:,:,ind_fg));

    % Initiate compression matrix
    matA = single(zeros(ntnC_cs,ntSeg_cs*nC,para.kperiod/ntSeg_cs));

    disp('Joint compression starts......')


    % Calculate compression matrices from composite spatial encoding
    % maps.
    tstJointCs = tic;
    for idt_seg = 1:(para.kperiod/ntSeg_cs) % loop over different compression groups in a B0 modulation period

        % index for a readout segment, for a compression group
        t_st = 1+(idt_seg-1)*ntSeg_cs;
        t_end = t_st +(ntSeg_cs-1);

        % select and reshape parts of ERead, for a compression group
        E_seg = reshape(ERead(t_st:t_end,:),ntSeg_cs,1,[]);

        % construct the composite encoding matrix, for a compression
        % group
        E_joint_pix = bsxfun(@times,maps_SENSE,E_seg);
        E_joint_pix = reshape(E_joint_pix,ntSeg_cs*nC,length(ind_fg));
        E_joint_H_pix = E_joint_pix';

        % scaling coefficient
        coeff_scale = reshape(sum(conj(E_joint_pix) .* E_joint_pix, 1),1,length(ind_fg)); % [1 x p]

        matP = (E_joint_pix./coeff_scale)*E_joint_H_pix;

        [U,S,V] = svd(matP,'econ');

        VH = V';

        matA(:,:,idt_seg)= VH(1:ntnC_cs,:);

        % There there a few residue data points not belonging to
        % sets of every ntSeg_cs readout points
        if mod(nGridMR,ntSeg_cs)~=0

            % index for readout segment
            t_end = nGridMR;
            t_st = t_end - (ntSeg_cs+mod(nGridMR,ntSeg_cs)) +1;

            % select and reshape parts of ERead
            E_seg = reshape(ERead(t_st:t_end,:),ntSeg_cs,1,[]);

            % initialize the matrix to be decomposed
            matP = zeros(nC*ntSeg_cs,nC*ntSeg_cs);

            % update the k-space compression matrix over all pixels
            E_joint_pix = bsxfun(@times,maps_SENSE,E_seg);

            E_joint_pix = reshape(E_joint_pix,ntSeg_cs*nC,length(ind_fg));
            E_joint_H_pix = E_joint_pix';

            % scaling vector, pixel dependent
            coeff_scale = reshape(sum(conj(E_joint_pix) .* E_joint_pix, 1),1,length(ind_fg)); % [1 x p]

            % square matrix P for a compression group
            matP = (E_joint_pix./coeff_scale)*E_joint_H_pix;

            % svd decompositing the square matrix P. the
            % compressibility can be checked vis S
            [U,S,V] = svd(matP,'econ');

            VH = V';

            % select the subsets of singular vectors
            ntnC_cs_last = round(length(t_st:t_end)*nC/nJointCs);
            matA_res= VH(1:ntnC_cs_last,:);
        end
    end

    fprintf('\n')
    X = (['The (joint) compression matrices are calculated, for compression factor: ',num2str(nC*ntSeg_cs/ntnC_cs)]);
    disp(X)
    fprintf('\n')

    para.tcs_transformation = toc(tstJointCs);
    disp(['Time for calculating compression matrices: ',num2str(para.tcs_transformation),' s'])
    fprintf('\n')


    % Apply the compression matrices
    tstJointCs_apply = tic;

    % If total readout points before compression ~= integer x readout
    % segment points in a compression group
    if mod(nGridMR,ntSeg_cs)~=0 % if remained readout points do not form a compression group
        tres_ed = nGridMR;
        tres_st = tres_ed - (ntSeg_cs+mod(nGridMR,ntSeg_cs)) +1;
        ERead_res = ERead(tres_st:tres_ed,:);
        dat_exp_res = dat_exp(tres_st:tres_ed,:,:);

        tsegs_st = 1;
        tsegs_ed = tres_st-1;
    else % simpler case
        tsegs_st = 1;
        tsegs_ed = nGridMR;
    end

    if round(length(tsegs_st:tsegs_ed)/para.kperiod)~=(length(tsegs_st:tsegs_ed)/para.kperiod)
        if mod(para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod),ntSeg_cs)~=0
            error('Error! Requires reprogramming of compressed groups. The remained readout pts cannot be compressed by given compression matrices.')
        end
        dat_exp = padarray(dat_exp,[para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod),0,0],0,'post');
        ERead = padarray(ERead,[para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod),0],0,'post');
        tsegs_ed = tsegs_ed+para.kperiod-mod(length(tsegs_st:tsegs_ed),para.kperiod);
    end

    %  Reorganize data to be compressed
    dat_exp = dat_exp(tsegs_st:tsegs_ed,:,:);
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

    % data is compressed
    dat_exp_cs = pagemtimes(matA,dat_exp);

    % Reorganize readout encoding matrix
    ERead = reshape(ERead,ntSeg_cs,para.kperiod/ntSeg_cs,length(tsegs_st:tsegs_ed)/para.kperiod,length(ind_fg));
    ERead = permute(ERead,[1,3,4,2]); % ->[ntSeg_cs,length(tsegs_st:tsegs_ed)/para.kperiod,length(ind_fg),para.kperiod/ntSeg_cs]
    ERead_cs = single(zeros(ntnC_cs,1,length(tsegs_st:tsegs_ed)/para.kperiod,length(ind_fg),para.kperiod/ntSeg_cs)); %[compressed#,comp.seg.,yxz_mask]

    % compress readout encoding matrix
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

    % manage if total readout points before compression ~= integer x readout
    % segment points in a compression group
    if nGridMR~=length(tsegs_st:tsegs_ed)
        nRes_temp = (length(tsegs_st:tsegs_ed)-nGridMR)*nC/nJointCs;
        ERead_cs = ERead_cs(1:(end-nRes_temp),:);
        dat_exp_cs = reshape(dat_exp_cs,[],size(dat_exp_cs,5));
        dat_exp_cs = dat_exp_cs(1:(end-nRes_temp),:);
    end

    para.tcs_apply = toc(tstJointCs_apply);
    disp(['Time for applying compression matrices: ',num2str(para.tcs_apply),' s'])
    fprintf('\n')

    X = (['The (joint) compression matrices are applied, for compression factor: ',num2str(nC*ntSeg_cs/ntnC_cs)]);
    disp(X)
    fprintf('\n')

    clear ERead ; % save memory
    clear dat_exp;
    clear E_seg;

    nMR = size(ERead_cs,1);nC=1;% para.recnC=1;

else
    % keep using ..._cs to be compatible with the joint compressed
    % variables
    ERead_cs = ERead; clear ERead;
    dat_exp_cs = dat_exp; clear dat_exp;
end

%% Reorganize data dimensions for compressed sensing recon. The implementation may be further optimized. For 2D CS, this is fine so far.

disp('Reorganizes data dimensions for CS recon......')

% Map compressed encoding matrix with only sampled phase encoded steps back
% to the matrix that include the zero-zilled phase encoded steps
ERead_full = single(zeros(size(ERead_cs,1),size(img_fg,1)*size(img_fg,2)*size(img_fg,3)));
ERead_full(:,ind_fg) = ERead_cs;
ERead_full = reshape(ERead_full,size(ERead_cs,1),size(img_fg,1),size(img_fg,2),size(img_fg,3));
ERead_cs = ERead_full;clear ERead_full;

fprintf('\n');
mem_GB = size(ERead_cs,1)*size(img_fg,1)*size(img_fg,2)*size(img_fg,3)*8*1e-9;
X = ['Composite readout matrix used for recon: ',num2str(mem_GB),'GB'];
disp(X)

% Prepare the adjoint encoding matrix for CS recon, to avoid regenerating it during iteration. 
ERead_cs_H = reshape(ERead_cs,size(ERead_cs,1),[]);
ERead_cs_H = ERead_cs_H';
ERead_cs_H = reshape(ERead_cs_H,size(img_fg,1),size(img_fg,2),size(img_fg,3),size(ERead_cs_H,2));
ERead_cs_H = permute(ERead_cs_H,[1,4,2,3]);

%% FISTA recon of joint encoding of rapid B0 modulation & SENSE

% reshape data into 1D
dat_exp_cs = dat_exp_cs(:);

% Extract the max. eigenvalue for normalization. You may need to calculate
% or empirically get one value for your dataset.
norm_A =  para.sReco;

% normalization of readout encoding matrix
L=1.1;
ERead_cs = ERead_cs./norm_A;
ERead_cs_H = ERead_cs_H./norm_A;

% initialize variable
u0 = single(zeros(length(ind_y),1));
z0 = single(zeros(length(ind_y),1));
t0 = single(1);

% iteration step 40. empirical. you can tune it.
nIter = 40;

% Recon starts
fprintf('\n');
disp('Iterative FISTA reconstruction starts......')
if bNLReco==1 % nonlinear regularization is applied
    ct_tv = 0;
    t_nl = tic;
    for idx_tv = lambda_TV
        ct_tv = ct_tv +1;
        ct_wave = 0;
        for idx_wave = lambda_walet % 2e-4 for level dependent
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
    fprintf('\n');
    disp(['Nonlinear recon takes total time: ',num2str(tdur_nl), 's']);

    recon_temp = single(zeros([nRecoPix_yx,nRecoPix_yx]));
    recon_temp(ind_fg) = u_next;
    recon = recon_temp;

else % no nonlinear regularization is applied
   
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

        grad = (1/L).*(img0-img_est);
        z_next = u_this+grad;

        % Update the inversion time
        t_next = 0.5*(1+sqrt(1+4*t_this^2));

        %Update the input to the next FISTA iteration
        u_next = z_next + (t_this-1)/t_next*(z_next-z_this);

    end

    tdur_nl = toc(t_nl);
    fprintf('\n');
    disp(['L2 recon takes total time: ',num2str(tdur_nl), 's']);

    recon_temp = single(zeros([nRecoPix_yx,nRecoPix_yx]));
    recon_temp(ind_fg) = u_next;
    recon = recon_temp;
end


% Display the recon.
figure
imagesc(abs(rot90(recon,1)))
colormap(gray)
if bJointComp==1
    title(['2D CS recon, joint compress ',num2str(round(para.tcs_transformation+para.tcs_apply,1)),' s, recon ',num2str(round(tdur_nl,1)), ' s'])
else
    title(['2D CS recon, RF compress ',num2str(round(para.tRFcs_transformation+para.tRFcs_apply,1)),' s, recon ',num2str(round(tdur_nl,1)), ' s'])
end

fprintf('\n');
disp('This script only provides you a basic demo about the benefits of the joint compression technique.')
disp('The implementation can be further optimized.')



