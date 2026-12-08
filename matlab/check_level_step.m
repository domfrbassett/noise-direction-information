function out = check_level_step(amt_root, irfile, tokfile, outfile)
%CHECK_LEVEL_STEP Derivative of the nerve-stage response with respect to source level at steps of 0.01, 0.1 and 1 dB.
%   Zilany et al. (2014) model and channels of stage2_direction.m, front direction of the head in irfile, token 1 of
%   tokfile (stage2_tokens.m). The channel spike-train spectra (60-300 ms, 16 Hz to 6 kHz) and expected counts are
%   computed at source gains of +-0.01, +-0.1 and +-1 dB and differentiated by central differences at each step.
%   Output (JSON), for the spectra and the counts and for the step pairs 0.1/1 dB and 0.01/0.1 dB: relative rms
%   difference between the two derivatives over all channels and bins (rel), its largest value over channels
%   (rel_max_channel), and the relative rms difference after the best common real scaling of one derivative
%   (shape), the part that the Schur complement over level does not remove.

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
gains = [0.01 -0.01 0.1 -0.1 1 -1];
Z = complex(zeros(p, numel(bins), 6));
P = zeros(p, 6);
for c = 1:6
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
steps = gains(1:2:end);
for k = 1:3
    dZ{k} = (Z(:, :, 2 * k - 1) - Z(:, :, 2 * k)) / (2 * steps(k));
    dP{k} = (P(:, 2 * k - 1) - P(:, 2 * k)) / (2 * steps(k));
end
pairs = {[2 3], 'step_01_1'; [1 2], 'step_001_01'};
for i = 1:2
    a = pairs{i, 1}; tag = pairs{i, 2};
    out.(tag) = struct('spectra', compare(dZ{a(1)}, dZ{a(2)}), 'counts', compare(dP{a(1)}, dP{a(2)}));
end
fid = fopen(outfile, 'w');
fprintf(fid, '%s\n', jsonencode(out));
fclose(fid);
disp(out);
end


function c = compare(a, b)
d = a - b;
c.rel = norm(d(:)) / norm(b(:));
c.rel_max_channel = max(sqrt(sum(abs(d) .^ 2, 2) ./ sum(abs(b) .^ 2, 2)));
s = real(b(:)' * a(:)) / real(b(:)' * b(:));
c.shape = norm(a(:) - s * b(:)) / norm(a(:));
end
