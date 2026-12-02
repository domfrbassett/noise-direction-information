function stage2_part(irfile, k, partfile, ntok, nder, toks)
%STAGE2_PART The tokens toks of stage2_direction, saving its sums (acc, counts, dcounts) for stage2_merge.

warning('off', 'MATLAB:RandStream:ActivatingLegacyGenerators');
warning('off', 'MATLAB:RandStream:ReadingInactiveLegacyGeneratorState');
t0 = tic;
S = load(irfile);
ir = double(S.ir(k, :, :, :));
ir = reshape(ir, size(ir, 2), size(ir, 3), size(ir, 4));
cf = S.cf(:); nfib = S.nfib;
ncfg = size(ir, 1); ncf = numel(cf); p = 2 * ncf;
fsm = 100e3; tdres = 1 / fsm;
[pr, qr] = rat(fsm / S.fs);
win = round(0.06 * fsm) + 1:round(0.30 * fsm);
nw = numel(win);
df = fsm / nw;
nb = 16;
b0 = ceil(16 / df);
nband = floor((6000 / df - b0) / nb);
bins = b0 + (0:nband * nb - 1) + 1;
freq_lo = (b0 + (0:nband - 1) * nb) * df;
s = 2 * deg2rad(S.delta);
g = S.cfg_gain_db(:);
acc = stage2_init(p, nband * nb, nb, [s s (g(6) - g(7)) * log(10) / 10]);

counts = zeros(ntok, 2, ncf, 3);
dcounts = zeros(nder, ncfg - 1, 2, ncf, 3);
for t = toks(:)'
    x = make_token(t, S);
    if t <= nder, cfgs = 1:ncfg; else, cfgs = 1; end
    Z = complex(zeros(p, numel(bins), numel(cfgs)));
    P = zeros(p, numel(cfgs));
    for c = cfgs
        R = zeros(p, nw);
        for e = 1:2
            y = conv(x, squeeze(ir(c, e, :)));
            stim = resample(y(1:numel(x)), pr, qr)';
            reptime = (numel(stim) + 0.25) * tdres;
            for i = 1:ncf
                v = zilany2014_innerhaircells(stim, cf(i), 1, tdres, reptime, 1, 1, 2);
                for sr = 1:3
                    r = zilany2014_synapse(v, cf(i), 1, tdres, sr, 0, 0);
                    rw = r(win);
                    m = sum(rw) * tdres;
                    if c == 1, counts(t, e, i, sr) = m; else, dcounts(t, c - 1, e, i, sr) = m; end
                    R((e - 1) * ncf + i, :) = R((e - 1) * ncf + i, :) + nfib(i, sr) * rw(:)';
                end
            end
        end
        P(:, c) = sum(R, 2) * tdres;
        F = fft(R - mean(R, 2), [], 2) * tdres;
        Z(:, :, c) = F(:, bins);
    end
    if t <= nder
        role = 3 + (t > nder / 2);
    else
        role = 1 + (t > nder + (ntok - nder) / 2);
    end
    acc = stage2_accumulate(acc, Z, P, role);
end
save(partfile, 'acc', 'counts', 'dcounts', 'cf', 'nfib', 'freq_lo', 'nb', 'df', 'nw', 'tdres', 'p', 'ncf', 'S', 'k', ...
     'toks');
end


function x = make_token(seed, S)
n = round(S.dur * S.fs);
rng(seed, 'twister');
X = fft(randn(n, 1));
f = (0:n - 1)' * S.fs / n;
f = min(f, S.fs - f);
X(f < S.f_lo | f > S.f_hi) = 0;
x = real(ifft(X));
r = round(S.ramp * S.fs);
w = ones(n, 1);
w(1:r) = 0.5 - 0.5 * cos(pi * (0:r - 1)' / r);
w(end - r + 1:end) = flipud(w(1:r));
x = x .* w;
x = x * 20e-6 * 10 ^ (S.level_db / 20) / sqrt(mean(x .^ 2));
x = [zeros(round(S.pre * S.fs), 1); x; zeros(round(S.post * S.fs), 1)];
end
