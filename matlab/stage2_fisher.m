function [Jx, J1, J2] = stage2_fisher(acc, sel, cov_halves)
%STAGE2_FISHER Fisher information (bands, 3, 3) of the channel spike trains from the sums of stage2_accumulate.
%   Per frequency bin the spectra of the channels sel are circular complex Gaussian with covariance
%   C = cov over tokens of the rate spectra + diag(expected counts) (Poisson), constant within a band. Its
%   derivative is estimated from each half of the derivative tokens as cov(dZ, Z0) + cov(Z0, dZ) + diag(dP).
%   Jx = nb tr(C^-1 dC_1 C^-1 dC_2), the two halves independent, so noise in the derivatives adds no bias;
%   J1 and J2 use one half twice. cov_halves: covariance tokens used (1, 2 or [1 2]).

nb = acc.nb;
nband = size(acc.Cs{1}, 3);
nc = sum(acc.nc(cov_halves));
S = zeros(numel(sel), numel(sel), nband);
Zs = zeros(numel(sel), nband * nb);
Ps = zeros(numel(sel), 1);
for h = cov_halves
    S = S + acc.Cs{h}(sel, sel, :);
    Zs = Zs + acc.Zs{h}(sel, :);
    Ps = Ps + acc.Ps{h}(sel);
end
mu = Zs / nc;
Jx = zeros(nband, 3, 3); J1 = Jx; J2 = Jx;
for b = 1:nband
    k = (b - 1) * nb + (1:nb);
    C = (S(:, :, b) - nc * (mu(:, k) * mu(:, k)')) / ((nc - 1) * nb) + diag(Ps / nc);
    M = cell(2, 3);
    for h = 1:2
        n = acc.nd(h);
        m0 = acc.Z0s{h}(sel, k) / n;
        for a = 1:3
            md = acc.dZs{h}(sel, k, a) / n;
            X = md * m0';
            D = (acc.G{h}(sel, sel, b, a) - n * (X + X')) / ((n - 1) * nb) + diag(acc.dP{h}(sel, a) / n);
            M{h, a} = C \ D;
        end
    end
    for i = 1:3
        for j = 1:3
            Jx(b, i, j) = nb * real(trace(M{1, i} * M{2, j}) + trace(M{1, j} * M{2, i})) / 2;
            J1(b, i, j) = nb * real(trace(M{1, i} * M{1, j}));
            J2(b, i, j) = nb * real(trace(M{2, i} * M{2, j}));
        end
    end
end
end
