function acc = stage2_accumulate(acc, Z, P, role)
%STAGE2_ACCUMULATE Add one token to the sums used by stage2_fisher.
%   Z (channels, bins, perturbations): spectra of the pooled channel rates in the window, perturbations ordered
%   centre, az+, az-, el+, el-, gain+, gain- (centre only for a covariance token). P (channels, perturbations):
%   expected counts in the window. role 1 or 2: covariance token of that half; 3 or 4: derivative token of half
%   1 or 2. acc from stage2_init.

nb = acc.nb;
nband = size(acc.Cs{1}, 3);
if role <= 2
    h = role;
    Z0 = Z(:, :, 1);
    for b = 1:nband
        k = (b - 1) * nb + (1:nb);
        acc.Cs{h}(:, :, b) = acc.Cs{h}(:, :, b) + Z0(:, k) * Z0(:, k)';
    end
    acc.Zs{h} = acc.Zs{h} + Z0;
    acc.Ps{h} = acc.Ps{h} + P(:, 1);
    acc.nc(h) = acc.nc(h) + 1;
    return
end
h = role - 2;
Z0 = Z(:, :, 1);
pairs = [2 3; 4 5; 6 7];
for a = 1:3
    dZ = (Z(:, :, pairs(a, 1)) - Z(:, :, pairs(a, 2))) / acc.step(a);
    for b = 1:nband
        k = (b - 1) * nb + (1:nb);
        X = dZ(:, k) * Z0(:, k)';
        acc.G{h}(:, :, b, a) = acc.G{h}(:, :, b, a) + X + X';
    end
    acc.dZs{h}(:, :, a) = acc.dZs{h}(:, :, a) + dZ;
    acc.dP{h}(:, a) = acc.dP{h}(:, a) + (P(:, pairs(a, 1)) - P(:, pairs(a, 2))) / acc.step(a);
end
acc.Z0s{h} = acc.Z0s{h} + Z0;
acc.nd(h) = acc.nd(h) + 1;
end
