function out = check_heinz2001(amt_root, outfile)
%CHECK_HEINZ2001 Frequency and level discrimination of tones (Heinz, Colburn and Carney, 2001) with the nerve model.
%   Zilany et al. (2014), human tuning, fixed fractional Gaussian noise, high-spontaneous-rate fibres only, 60 CFs
%   from 125 Hz (the model's lower limit; 100 Hz in Heinz et al.) to 10 kHz uniform on the human cochlear map
%   (Greenwood, 1990), 12,200 fibres shared equally, 7 spikes/s added to every rate, window from onset to 25 ms
%   after offset, 100-kHz sampling. JNDs at d' = 1 from all-information (r(t)) and rate-place (mean rate) Fisher
%   information. Frequency: 40 dB SPL, 200 ms, tones at model CFs. Level: 970 Hz, 500 ms, 20 to 40 dB SPL; at higher
%   levels the rates of channels tuned far below the tone change in steps with level. 20-ms ramps. Central
%   differences of 0.1 Hz and 0.01 dB.

if ~isempty(amt_root)
    addpath(fullfile(amt_root, 'modelstages'), fullfile(amt_root, 'mex'));
end
warning('off', 'MATLAB:RandStream:ActivatingLegacyGenerators');
warning('off', 'MATLAB:RandStream:ReadingInactiveLegacyGeneratorState');
fs = 100e3;
x = linspace(log10(125 / 165.4 + 0.88), log10(10000 / 165.4 + 0.88), 60);
cf = 165.4 * (10 .^ x - 0.88);
nfib = 12200 / numel(cf);
targets = [250 487 970 1951 3000 4000 6803 10000];
levels = [20 30 40];
out.cf = cf;
out.freq = zeros(numel(targets), 3);
for k = 1:numel(targets)
    [~, i] = min(abs(cf - targets(k)));
    f = cf(i);
    [ai, rp] = jnd(@(ff) tone(ff, 40, 0.2, fs), f, 0.1, cf, nfib, fs);
    out.freq(k, :) = [f ai rp];
    fprintf('f %.0f Hz: AI %.3g Hz, RP %.3g Hz\n', f, ai, rp);
end
[~, i] = min(abs(cf - 970));
out.level = zeros(numel(levels), 3);
for k = 1:numel(levels)
    [ai, rp] = jnd(@(ll) tone(cf(i), ll, 0.5, fs), levels(k), 0.01, cf, nfib, fs);
    out.level(k, :) = [levels(k) ai rp];
    fprintf('L %d dB: AI %.3g dB, RP %.3g dB\n', levels(k), ai, rp);
end
save(outfile, '-struct', 'out');
end


function [ai, rp] = jnd(make, a, da, cf, nfib, fs)
r0 = rates(make(a), cf, fs);
dr = (rates(make(a + da), cf, fs) - rates(make(a - da), cf, fs)) / (2 * da);
r0 = r0 + 7;
T = size(r0, 2) / fs;
ai = (nfib * sum(sum(dr .^ 2 ./ r0)) / fs) ^ -0.5;
rp = (nfib * T * sum(mean(dr, 2) .^ 2 ./ mean(r0, 2))) ^ -0.5;
end


function R = rates(x, cf, fs)
tdres = 1 / fs;
reptime = (numel(x) + 0.25) * tdres;
R = zeros(numel(cf), numel(x));
for i = 1:numel(cf)
    v = zilany2014_innerhaircells(x, cf(i), 1, tdres, reptime, 1, 1, 2);
    R(i, :) = zilany2014_synapse(v, cf(i), 1, tdres, 3, 0, 0)';
end
end


function x = tone(f, level, dur, fs)
ramp = 0.02;
n = round((dur + ramp) * fs);
t = (0:n - 1) / fs;
x = sqrt(2) * 20e-6 * 10 ^ (level / 20) * sin(2 * pi * f * t);
r = round(ramp * fs);
w = ones(1, n);
w(1:r) = 0.5 - 0.5 * cos(pi * (0:r - 1) / r);
w(end - r + 1:end) = fliplr(w(1:r));
x = [x .* w, zeros(1, round(0.025 * fs))];
end
