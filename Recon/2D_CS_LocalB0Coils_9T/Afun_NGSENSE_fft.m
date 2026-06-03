function [y] = Afun_NGSENSE_fft(x,tflag,ERead,sz_kmask,ind_k,ind_kx,ind_kz,sz_fg,ind_fg,ind_y,ind_x,ind_z)
if strcmp(tflag,'notransp')
    
    % img(y*x*z)
    % mask_kxz(kx,kz)
    % ERead(nt*nC(jointly compressed),ny nx nz mask)
    % EPx(kx,x)
    % EPz(kz,z)
    
    % t_for = tic; 

    x_full = single(zeros(prod(sz_fg),1));

    % Map x_compressed back to RRead_full using linear indexing
    x_full(ind_fg) = x;
    x_full = reshape(x_full,sz_fg(1),1,sz_fg(2),[]);
    y=pagemtimes(ERead,x_full);
    y=squeeze(y);
    y=SymIfft(y,[2 3]).*size(y,2).*size(y,3);
    y = reshape(y,size(ERead,1),[]);
    y=y(:,ind_k);
    y=y(:);

    % tdur_for = toc(t_for);
    % disp(['forward operator time: ',num2str(tdur_for), 's']);
else
    
    % dat(nt*nC(jointly compressed),phase_y*phase_z)
    % ERead(nt*nC(jointly compressed),ny,nx,nz)
    % EPx(kx,x)
    % EPz(kz,z)
    
    % t_adj = tic;

    x_full = single(zeros(size(ERead,2),sz_kmask(1)*sz_kmask(2)));
    x_full(:,ind_k) = reshape(x,size(ERead,2),[]);

    x_full = reshape(x_full,size(ERead,2),1,sz_kmask(1),sz_kmask(2));

    x_full = SymFft(x_full,[3 4]);
    
    y = pagemtimes(ERead,x_full);
    
    y = y(:);
    y = y(ind_fg);

    % tdur_adj = toc(t_adj);
    % disp(['adjoint operator time: ',num2str(tdur_adj), 's']);
end
end

