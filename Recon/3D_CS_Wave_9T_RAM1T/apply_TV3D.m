function [deri,cost] = apply_TV3D(x_1D,sz_x,ind_fg,lambda_TV)
        
        temp = single(zeros(prod(sz_x),1));
        temp(ind_fg) = x_1D;
        x_mD = reshape(temp,sz_x);
        
        if size(x_mD,3)==1
            x_mD = repmat(x_mD,[1,1,2]);
        end
        
        p = 1;
        TV = TV3D;
        Dx = TV*(x_mD);
        deri = p*Dx.*(Dx.*conj(Dx) + 1e-15).^(p/2-1);
        deri = TV3D'*deri;
        
        %deri = sum(deri,4);
        
        if size(x_mD,3)==2
            x_mD = x_mD(:,:,1);
        end
        cost = sum(abs(Dx(:)));
        
        deri = deri.*lambda_TV;
        cost = cost.*lambda_TV;
end

