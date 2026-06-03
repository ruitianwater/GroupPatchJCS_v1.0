%% Environment

% add subfolders
addpath(genpath('./'))

% adapted from Pulseq demo sequence: writeGradientEcho3D.m

%% Readme

% This folder provides a Pulseq script that can generate Wave-CAIPI sequences. They were used to acquire dataset for testing the Group-patch joint compression technique. 
% You may need to check the user input, produce your own wave sequence, and
% adjust the corresponding recon parameters.

% Note: The wave modulation period is set as integer multiple of the dwell time
% (including readout oversampling). 
% You may set the entire readout duration as integer multiple of the wave modulation period,
% to ensure the wave modulation waveform starts and ends at zero, for simplicity.  

% Note, warning can happen during gradSpectrum_pulseq_fct_MPITUB if
% gradient is not ramped down "strictly". You may optimize this on your own.

% To check k-space trajectory, set bDisp=1, and use very small matrix size
% in phase-encoding dimensions (Ny, Nz)

% To auto-calibrate the wave modulation, you can run the same wave sequence
% with bWave=0 (wave modulation disabled). From the same FLASH dataset with
% and without wave modulation, you can extract wave modulation based on B0
% kernel model. Please check and cite (or its incoming peer-review paper):
% Tian R, Uecker M, Holder O, Povolni P, Steffen T, Scheffler K. 
% Group-kernel auto-calibration and group-patch k-space reconstruction: 
% Fast MRI with time-variant B0 kernels partitioned into time-invariant subsets. 
% arXiv. Preprint posted online January 9, 2026:arXiv:2601.05469. doi:10.48550/arXiv.2601.05469.

% Recon of Wave-CAIPI (MATLAB) and CS-Wave without the joint compression
% technique could be very slow. If applying the joint compression for the sequence/dataset generated, 
% please cite:
% R.Tian, K.Scheffler, "Group-Patch Joint Compression: 
% Compressing Dynamic B0 and Static RF Spatial Modulations Across k-Space Subregion Groups for Highly Accelerated MRI," 
% Magnetic Resonance in Medicine, (2026), https://doi.org/10.1002/mrm.70439.

%% Notice

disp ('This sequence is only a basic demo to acquire data for testing of the joint compression technique.')
disp ('It can be optimized in the future.')
disp ('3D Wave-CAIPI sequence generation may take some time......')

%% User input

bDisp = 0; % 1: show plots, 0: fast compiling

% wave
bWave = 1; % 1: wave ON, 0: wave OFF. Use this option for dual ACS generation also, for auto-calibrating wave modulation.
wave_scale = 3; % scaling of the wave radius (wave gradients current strength)
bCAIPI = 0; % fully-sampled data, use bCAIPI=0; prospective undersampling, use bCAIPI=1;

% basics
fov=[230e-3 230e-3 114e-3]; % Define FOV [m]
Nx=230; Ny=Nx; Nz=114; % Define matrix size, phase encoding: Nx, Nz
Ry_Tar=4; % target acceleration along y, scaling factor for wave modulation radius in k-space
Rz_Tar=3; % target acceleration along z, scaling factor for wave modulation radius in k-space
Ry_Scan=1; % actual acceleration along y. 1: fully-sampled dataset for retrospective undersampling
Rz_Scan=1; % actual acceleration along z. 1: fully-sampled dataset for retrospective undersampling

% oversampling
OS_x= 8; % readout oversampling factor, depends on modulation 
OS_z = 144/114; % slice oversampling factor

% TE/TR, [s]
TE=20e-3;
TR=35e-3;

% time
Tadc = 3e-6; % oversampled dwell time [s]
Tpre = 1e-3; % pre-phase time [s]
Tsp = 3e-3; % spoiler time [s]
N_adc1w = 100; % how many oversampled readout points are within one B0 wave modulation. 

% uncomment the line below, for test seq plotting with small matrix size 
% Ny=12; Nz=9;OS_z=1;N_adc1w=110;

% some follow-up calculations below

Ndummy=8; % dummy scan number
t_buff = 0.5e-3; % buffer time after wave, before spoiler. [s]
alpha=13; % RF flip angle, degree
sliceThickness = fov(3); % z slab size

nky_w = (bWave==1)*Ry_Tar/4*wave_scale; % k-space wave scale,y 
nkz_w = (bWave==1)*Rz_Tar/4*wave_scale; % k-space wave scale,z 

Nz = Nz.*OS_z; % apply slice oversampling
f_Wave = 1/(N_adc1w*Tadc); % wave in Hz
Tread = Nx*OS_x*Tadc; % duration of oversampled readout

%% define system properties

% sequence limit for gradients (excluding wave gradients)
sys=mr.opts('MaxGrad',40,'GradUnit','mT/m',...
    'MaxSlew',140,'SlewUnit','T/m/s',...
            'rfRingdownTime', 30e-6,...
            'rfDeadTime', 100e-6, 'B0', 2.89);
seq=mr.Sequence(sys);           % Create a new sequence object

% Create alpha-degree slice selection pulse and gradient
[rf, gz_exc] = mr.makeSincPulse(alpha*pi/180,'Duration',2e-3,...
    'SliceThickness',sliceThickness,'apodization',0.42,'timeBwProduct',15,'system',sys);
gzReph_exc = mr.makeTrapezoid('z','Area',-gz_exc.area/2,'Duration',1e-3,'system',sys);

% Define other gradients and ADC events
deltak=1./fov; deltak(3) = deltak(3)./OS_z; 
gx = mr.makeTrapezoid('x',sys,'FlatArea',Nx*deltak(1),'FlatTime',Tread);
adc = mr.makeAdc(Nx*OS_x,'Duration',gx.flatTime,'Delay',gx.riseTime);
gxPre = mr.makeTrapezoid('x',sys,'Area',-gx.area/2,'Duration',Tpre);
gxSpoil = mr.makeTrapezoid('x',sys,'Area',2.*gx.area,'Duration',Tsp);

% Initialize y,z k-space locations
areaY = ((0:Ny-1)-Ny/2)*deltak(2);
areaZ = ((0:Nz-1)-Nz/2)*deltak(3);
area_off_y = -1.1*nky_w*deltak(2);
area_off_z = -1.2*nkz_w*deltak(3);

% some wave calculations.
N_Wave = ceil((gx.flatTime+gx.riseTime)*f_Wave);
Twave = N_Wave/f_Wave+Tadc;
disp(['Number of wave cycles: ',num2str(N_Wave)])
tw = 0:sys.gradRasterTime:Twave;
signal_wavey = nky_w.*(cos(2*pi*f_Wave.*tw));
signal_wavez = nkz_w.*(cos(2*pi*f_Wave.*tw));
k_wy = deltak(2).*mr.traj2grad(signal_wavey); k_wy=[0,k_wy,0]; % force ramp down 
k_wz = deltak(3).*mr.traj2grad(signal_wavez); k_wz=[0,k_wz,0];% force ramp down 
grad_wy = mr.makeArbitraryGrad('y',k_wy,'first',0,'last',0); % note, the setting of first/last to 0 doesn't seem to work properly
grad_wz = mr.makeArbitraryGrad('z',k_wz,'Delay',round((1/f_Wave/4)/sys.gradRasterTime)*sys.gradRasterTime,'first',0,'last',0); % note, the setting of first/last to 0 doesn't seem to work properly
max_wy_mTpm = max(grad_wy.waveform)/1000/42.58;
max_wz_mTpm = max(grad_wz.waveform)/1000/42.58;
disp(['Wave gradients(y&z): ',num2str(f_Wave/1e3),'kHz, ',num2str(max_wy_mTpm),'&',num2str(max_wz_mTpm),'mT/m'])
disp(['Number of k-space samples within one wave: ',num2str(1/f_Wave/Tadc)])
if abs((1/f_Wave/Tadc)-round(1/f_Wave/Tadc)) > 1e-10
    error('ADC & wave are not synchronized (non-integer #ADC in one wave)')
end

% TE TR calculations
delayTE = ceil((TE - mr.calcDuration(rf) + mr.calcRfCenter(rf) + rf.delay - mr.calcDuration(gzReph_exc) - mr.calcDuration(gxPre)  ...
    - mr.calcDuration(gx)/2)/seq.gradRasterTime)*seq.gradRasterTime;
delayTR = ceil((TR - mr.calcDuration(rf) - mr.calcDuration(gxPre) - mr.calcDuration(gzReph_exc)...
    - mr.calcDuration(gx) - mr.calcDuration(gxSpoil) - delayTE - t_buff)/seq.gradRasterTime)*seq.gradRasterTime;
dTE=mr.makeDelay(delayTE);
dTR=mr.makeDelay(delayTR);

% Make trapezoids for inner loop to save computation
clear gyPre gyReph
for iY=1:Ny
    gyPre(iY) = mr.makeTrapezoid('y','Area',areaY(iY)-area_off_y,'Duration',Tpre);
    gyReph(iY) = mr.makeTrapezoid('y','Area',-areaY(iY)+area_off_y,'Duration',Tpre);
end

% preregister constant objects
gxPre.id=seq.registerGradEvent(gxPre);
gx.id=seq.registerGradEvent(gx);
gxSpoil.id=seq.registerGradEvent(gxSpoil);
[~, rf.shapeIDs]=seq.registerRfEvent(rf); % the phase of the RF object will change, therefore we only per-register the shapes

for iY=1:Ny
    gyPre(iY).id = seq.registerGradEvent(gyPre(iY));
    gyReph(iY).id = seq.registerGradEvent(gyReph(iY));
end

%% Dummy scan 

% Drive magnetization to the steady state
for iZ=Ndummy:-1:1
    gzPre = mr.makeTrapezoid('z','Area',areaZ(iZ)-area_off_z,'Duration',Tpre);
    gzReph = mr.makeTrapezoid('z','Area',-areaZ(iZ)+area_off_z,'Duration',Tpre);

    for iY=1:Ndummy
        
        % RF spoiling
        rf.phaseOffset = mod(117*(iY^2+iY+2)*pi/180,2*pi);

        % Excitation
        seq.addBlock(rf,gz_exc);
        seq.addBlock(gzReph_exc);

        % Encoding
        seq.addBlock(gxPre,gyPre(iY),gzPre);
        seq.addBlock(dTE);
        seq.addBlock(gx,grad_wy,grad_wz); % wave modulation
        seq.addBlock(mr.makeDelay(t_buff));
        seq.addBlock(gyReph(iY),gzReph,gxSpoil);
        seq.addBlock(dTR)

    end
end

%% Imaging scan

% phase encoding steps, z
for iZ=(Nz:-Rz_Scan:1)
    
    gzPre = mr.makeTrapezoid('z','Area',areaZ(iZ)-area_off_z,'Duration',Tpre);
    gzReph = mr.makeTrapezoid('z','Area',-areaZ(iZ)+area_off_z,'Duration',Tpre);
   
    % optional pre-registration 
    gzPre.id = seq.registerGradEvent(gzPre);
    gzReph.id = seq.registerGradEvent(gzReph);

    yst = 1;
    
    % caipi, used in prospective undersampling
    if bCAIPI==1
        if mod(floor(iZ/Rz_Scan),2)==1
            yst = yst+floor(Ry_Scan/2);
        end
    end

    % phase encoding steps, y
    for iY=yst:Ry_Scan:Ny

        % RF spoiling
        rf.phaseOffset = mod(117*(iY^2+iY+2)*pi/180,2*pi);
        adc.phaseOffset = rf.phaseOffset;

        % Excitation
        seq.addBlock(rf,gz_exc);
        seq.addBlock(gzReph_exc);

        % Encoding
        seq.addBlock(gxPre,gyPre(iY),gzPre);
        seq.addBlock(dTE);
        seq.addBlock(gx,grad_wy,grad_wz,adc); % wave modulation
        seq.addBlock(mr.makeDelay(t_buff));
        seq.addBlock(gyReph(iY),gzReph,gxSpoil);
        seq.addBlock(dTR)

    end
end

fprintf('Sequence ready\n');

%% 

% check whether the timing of the sequence is correct
[ok, error_report]=seq.checkTiming;

if (ok)
    fprintf('Timing check passed successfully\n');
else
    fprintf('Timing check failed! Error listing follows:\n');
    fprintf([error_report{:}]);
    fprintf('\n');
end

%% Compiling sequences

seq.setDefinition('FOV', fov);
seq.setDefinition('Name', 'WaveCAIPI');
seq.write('WaveCAIPI.seq',false);

%% Acoustic resonance, for gradient safety. You are responsible for your own scanner.

% warning may pop out, if there is marginal gradient non-zero points at the
% beginning or the end.
gradSpectrum_pulseq_fct_MPITUB

%% Visualization

if bDisp ==0
    return;
end

% plot sequence
seq.plot('TimeRange',[Ndummy+1 Ndummy+3]*TR)

% visualize the 3D k-space (only makes sense for low-res, otherwise one sees nothing)
if (Ny+Nz)<=50 % for small phase-encoding steps only, 
    tic;
    [kfa,ta,kf]=seq.calculateKspacePP();
    toc
    figure;plot3(kf(1,:),kf(2,:),kf(3,:));
    hold on;plot3(kfa(1,:),kfa(2,:),kfa(3,:),'r.');
end

