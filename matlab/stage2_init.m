function acc = stage2_init(p, nbins, nb, step)
%STAGE2_INIT Empty sums for stage2_accumulate: p channels, nbins frequency bins in bands of nb, steps of the
%   three parameters (azimuth and elevation in radians, log gain).

nband = nbins / nb;
acc.nb = nb;
acc.step = step;
acc.nc = [0 0];
acc.nd = [0 0];
for h = 1:2
    acc.Cs{h} = complex(zeros(p, p, nband));
    acc.Zs{h} = complex(zeros(p, nbins));
    acc.Ps{h} = zeros(p, 1);
    acc.G{h} = complex(zeros(p, p, nband, 3));
    acc.dZs{h} = complex(zeros(p, nbins, 3));
    acc.Z0s{h} = complex(zeros(p, nbins));
    acc.dP{h} = zeros(p, 3);
end
end
