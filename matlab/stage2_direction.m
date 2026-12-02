function stage2_direction(irfile, k, outfile, ntok, nder)
%STAGE2_DIRECTION Information in the timing of the auditory-nerve response for many noise tokens, one direction.
%   Zilany et al. (2014) model of AMT 1.6, human tuning (Shera et al., 2002), normal hearing, fixed fractional
%   Gaussian noise, approximate power-law adaptation, 100-kHz sampling. Token t is Gaussian noise drawn with seed t,
%   band-limited, ramped and scaled as written in irfile (stages/stage2_filters.py), the same for every head and
%   direction; each ear signal is the token convolved with the ear filter. In the steady part of the response
%   (60-300 ms) each channel's fibres are pooled across spontaneous-rate classes into one spike train per ear and
%   CF, treated as a stationary process: per frequency bin from 16 Hz to 6 kHz, in bands of 16 bins, its spectrum
%   across channels and ears is circular complex Gaussian (stage2_fisher). Tokens nder+1..ntok give the covariance, in two halves; tokens
%   1..nder, also perturbed, give its derivatives, in two halves.
%   Output: Jx_<ears>_<cov>, J1_..., J2_... (bands, 3, 3), ears both, left or right, covariance from all
%   covariance tokens or from half h1 or h2; counts (ntok, ear, cf, sr) and dcounts (nder, perturbation, ear, cf,
%   sr), expected counts per fibre in the window. Parameter order: azimuth, elevation, log gain.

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
for t = 1:ntok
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
sets = {1:p, 1:ncf, ncf + 1:p};
ears = {'both', 'left', 'right'};
covs = {[1 2], 1, 2};
cname = {'all', 'h1', 'h2'};
out = struct();
for a = 1:3
    for c = 1:3
        [Jx, J1, J2] = stage2_fisher(acc, sets{a}, covs{c});
        out.(sprintf('Jx_%s_%s', ears{a}, cname{c})) = Jx;
        out.(sprintf('J1_%s_%s', ears{a}, cname{c})) = J1;
        out.(sprintf('J2_%s_%s', ears{a}, cname{c})) = J2;
    end
end
out.counts = counts; out.dcounts = dcounts; out.cf = cf; out.nfib = nfib;
out.az = S.az(k); out.el = S.el(k); out.delta = S.delta; out.cfg_gain_db = S.cfg_gain_db;
out.freq_lo = freq_lo; out.nb = nb; out.df = df; out.nc = acc.nc; out.nd = acc.nd; out.T = nw * tdres;
out.elapsed = toc(t0);
save(outfile, '-struct', 'out');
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
