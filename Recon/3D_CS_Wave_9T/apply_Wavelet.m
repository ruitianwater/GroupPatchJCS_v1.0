function [x_output] = apply_Wavelet(x_1D,sz_x,img_mask,bTypeThres,lambda)

soft_thresh = @(x, T) x./(abs(x)+1e-10).* max(abs(x) - T, 0);

% Transfer image vector into 2D or 3D
temp = single(zeros(prod(sz_x),1));
temp(img_mask(:)==1) = x_1D;
x_mD = reshape(temp,sz_x);

% Define wavelet type
waveletType = 'db4';
waveletScale = 3;
waveletMode = 'per';

% Apply wavelet threshold
if size(x_mD,3)==1 % 2D input

    %  waveletType = 'db1';
    % [C_real,S_real]=wavedec2(real(x_mD),3,waveletType);
    % [C_imag,S_imag]=wavedec2(imag(x_mD),3,waveletType);
    % 
    % ind_nz = abs(C_real+1i.*C_imag)>1e-12;
    % C_thresh_real = zeros(size(C_real));
    % C_thresh_real(ind_nz) = soft_thresh(C_real(ind_nz), max(abs(C_real(ind_nz)))*lambda_wavelet);
    % C_thresh_imag = zeros(size(C_imag));
    % C_thresh_imag(ind_nz) = soft_thresh(C_imag(ind_nz), max(abs(C_imag(ind_nz)))*lambda_wavelet);
    % 
    % x_output_real = waverec2(C_thresh_real,S_real,waveletType);
    % x_output_imag = waverec2(C_thresh_imag,S_imag,waveletType);
    % x_output = x_output_real + 1i.*x_output_imag;

 
    [C_abs,S_abs]=wavedec2(abs(x_mD),5,waveletType);
    phase_x=angle(x_mD);
    
    ind_nz = abs(C_abs)>1e-12;
    C_thresh_abs = zeros(size(C_abs));
    C_thresh_abs(ind_nz) = soft_thresh(C_abs(ind_nz), max(abs(C_abs(ind_nz)))*lambda_wavelet);
    x_output_abs = waverec2(C_thresh_abs,S_abs,waveletType);
    x_output = single(x_output_abs.*exp(1i.*phase_x));

else % 3D input
    dec=wavedec3(x_mD,waveletScale,waveletType,'mode',waveletMode);

    if bTypeThres == 1 % global threshold
        % Find the global maximum of all detail coefficients
        global_max = cellfun(@(x) max(abs(x(:))), dec.dec);
        global_max = max(global_max);

        % apply global threshold
        dec.dec(2:end) = cellfun(@(x) soft_thresh(x,global_max*lambda), dec.dec(2:end) ,'UniformOutput', false);

    else % level dependent threshold

        % Apply soft thresholding to each sub-band detail coefficient
        for i_scale = 1:waveletScale  % Start from 2 to skip the approximation coefficients
            st_lev = 2+(i_scale-1)*7;
            ed_lev = st_lev+6;
            level_max = cellfun(@(x) max(abs(x(:))), dec.dec(st_lev:ed_lev));
            level_max = max(level_max);

            dec.dec(st_lev:ed_lev) = cellfun(@(x) soft_thresh(x,level_max*lambda), dec.dec(st_lev:ed_lev) ,'UniformOutput', false);
        end
    end

    x_output = single(waverec3(dec));
end

% Check the difference
% difference = imabsdiff(abs(x_mD), abs(x_output));
% disp(['Max difference: ', num2str(max(difference(:)))]);
% disp(['THe L1 norm of wavelet: ',num2str(sum(abs(C))),' thresholded: ',num2str(sum(abs(C_thresh)))])

end

