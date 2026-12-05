function stage2_tokens(irfile, n, outfile)
%STAGE2_TOKENS Write noise tokens 1..n of the nerve stage (as stage2_direction.m generates them) for
%   stages/stage2_verhulst.py, so that both nerve models receive the same tokens. Output: tokens (n, samples).

S = load(irfile);
x = make_token(1, S);
tokens = zeros(n, numel(x));
for t = 1:n
    tokens(t, :) = make_token(t, S)';
end
save('-v7', outfile, 'tokens');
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
