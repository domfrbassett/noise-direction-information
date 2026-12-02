function stage2_merge(partfiles, outfile)
%STAGE2_MERGE Output of stage2_direction from the sums of stage2_part runs over disjoint token sets.

P = load(partfiles{1});
acc = P.acc; counts = P.counts; dcounts = P.dcounts;
for f = 2:numel(partfiles)
    Q = load(partfiles{f});
    for fld = {'Cs', 'Zs', 'Ps', 'G', 'dZs', 'Z0s', 'dP'}
        for h = 1:2, acc.(fld{1}){h} = acc.(fld{1}){h} + Q.acc.(fld{1}){h}; end
    end
    acc.nc = acc.nc + Q.acc.nc; acc.nd = acc.nd + Q.acc.nd;
    counts = counts + Q.counts; dcounts = dcounts + Q.dcounts;
end
cf = P.cf; nfib = P.nfib; freq_lo = P.freq_lo; nb = P.nb; df = P.df; nw = P.nw; tdres = P.tdres; p = P.p;
ncf = P.ncf; S = P.S; k = P.k; t0 = tic;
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
out.elapsed = NaN;
save(outfile, '-struct', 'out');
end
