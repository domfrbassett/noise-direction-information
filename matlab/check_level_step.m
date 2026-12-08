function out = check_level_step(amt_root, irfile, tokfile, outfile)
%CHECK_LEVEL_STEP Derivative of the nerve-stage response with respect to source level at steps of 0.1 and 1 dB.
%   Zilany et al. (2014) model and channels of stage2_direction.m, front direction of the head in irfile, token 1 of
%   tokfile (stage2_tokens.m). The channel spike-train spectra (60-300 ms, 16 Hz to 6 kHz) and expected counts are
%   computed at source gains of 0, +-0.1 and +-1 dB, and differentiated by central differences at each step.
%   Output (JSON): relative rms difference between the two derivatives over all channels and bins, and its largest
%   value over channels, for the spectra and for the counts.

here = fileparts(mfilename('fullpath'));
addpath(here, fullfile(amt_root, 'modelstages'), fullfile(amt_root, 'mex'));
warning('off', 'MATLAB:RandStream:ActivatingLegacyGenerators');
warning('off', 'MATLAB:RandStream:ReadingInactiveLegacyGeneratorState');
S = load(irfile);
T = load(tokfile);
x = T.tokens(1, :)';
ir = double(squeeze(S.ir(1, 1, :, :)));
cf = S.cf(:); nfib = S.nfib; ncf = numel(cf); p = 2 * ncf;
fsm = 100e3; tdres = 1 / fsm;
[pr, qr] = rat(fsm / S.fs);
win = round(0.06 * fsm) + 1:round(0.30 * fsm);
nw = numel(win);
df = fsm / nw;
nb = 16;
b0 = ceil(16 / df);
nband = floor((6000 / df - b0) / nb);
bins = b0 + (0:nband * nb - 1) + 1;
gains = [0.1 -0.1 1 -1];
Z = complex(zeros(p, numel(bins), 4));
P = zeros(p, 4);
for c = 1:4
    R = zeros(p, nw);
    for e = 1:2
        y = conv(x * 10 ^ (gains(c) / 20), ir(e, :)');
        stim = resample(y(1:numel(x)), pr, qr)';
        reptime = (numel(stim) + 0.25) * tdres;
        for i = 1:ncf
            v = zilany2014_innerhaircells(stim, cf(i), 1, tdres, reptime, 1, 1, 2);
            for sr = 1:3
                r = zilany2014_synapse(v, cf(i), 1, tdres, sr, 0, 0);
                R((e - 1) * ncf + i, :) = R((e - 1) * ncf + i, :) + nfib(i, sr) * r(win)';
            end
        end
    end
    P(:, c) = sum(R, 2) * tdres;
    F = fft(R - mean(R, 2), [], 2) * tdres;
    Z(:, :, c) = F(:, bins);
end
dZ = {(Z(:, :, 1) - Z(:, :, 2)) / 0.2, (Z(:, :, 3) - Z(:, :, 4)) / 2};
dP = {(P(:, 1) - P(:, 2)) / 0.2, (P(:, 3) - P(:, 4)) / 2};
out.spectra_rel_all = norm(dZ{1} - dZ{2}, 'fro') / norm(dZ{2}, 'fro');
out.spectra_rel_max_channel = max(sqrt(sum(abs(dZ{1} - dZ{2}) .^ 2, 2) ./ sum(abs(dZ{2}) .^ 2, 2)));
out.counts_rel_all = norm(dP{1} - dP{2}) / norm(dP{2});
out.counts_rel_max_channel = max(abs(dP{1} - dP{2}) ./ abs(dP{2}));
fid = fopen(outfile, 'w');
fprintf(fid, '%s\n', jsonencode(out));
fclose(fid);
disp(out);
end
