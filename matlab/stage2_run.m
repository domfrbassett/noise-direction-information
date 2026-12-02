function stage2_run(amt_root, workers, field, nder, mode, dirs, hours)
%STAGE2_RUN The auditory-nerve stage in MATLAB with a parallel pool (run_stage2.sh does the same in Octave).
%   stage2_run(amt_root, workers, field, nder)   ear filters in results/stage2<field>/filters, nder derivative
%       tokens and 160 covariance tokens, every direction of every head; jobs already written are skipped
%   stage2_run(amt_root, 1, field, nder, 'test') first direction of the first head, 4 + 8 tokens, no pool
%   stage2_run(amt_root, workers, field, nder, 'all', dirs) only the directions dirs (rows [az el], deg);
%       dirs = [] for all
%   stage2_run(..., hours) no job is started after hours; jobs running then are completed
%   field: '_sh' (spherical-harmonic field) or '' (barycentric).
%   Output: results/stage2<field>/spectra_nder<nder>/<sid>_<k>.mat (test: <sid>_<k>_test.mat).

if nargin < 5, mode = 'all'; end
if nargin < 6, dirs = []; end
if nargin < 7, hours = Inf; end
here = fileparts(mfilename('fullpath'));
addpath(here, fullfile(amt_root, 'modelstages'), fullfile(amt_root, 'mex'));
res = getenv('RESULTS_DIR');
if isempty(res), res = fullfile(fileparts(here), 'results'); end
irdir = fullfile(res, ['stage2' field], 'filters');
outdir = fullfile(res, ['stage2' field], sprintf('spectra_nder%d', nder));
if ~exist(outdir, 'dir'), mkdir(outdir); end
if strcmp(mode, 'test'), ntok = 12; nd = 4; suffix = '_test'; else, ntok = nder + 160; nd = nder; suffix = ''; end

files = dir(fullfile(irdir, '*.mat'));
jobs = cell(0, 3);
for f = 1:numel(files)
    irfile = fullfile(irdir, files(f).name);
    [~, sid] = fileparts(files(f).name);
    meta = load(irfile, 'az', 'el');
    for k = 1:numel(meta.az)
        hit = abs(dirs(:, 1) - meta.az(k)) < 1e-6 & abs(dirs(:, 2) - meta.el(k)) < 1e-6;
        if ~isempty(dirs) && ~any(hit), continue, end
        out = fullfile(outdir, sprintf('%s_%02d%s.mat', sid, k, suffix));
        if ~exist(out, 'file'), jobs(end + 1, :) = {irfile, k, out}; end %#ok<AGROW>
    end
end
if strcmp(mode, 'test')
    stage2_direction(jobs{1, :}, ntok, nd);
    r = load(jobs{1, 3});
    fprintf('%s: %.0f s\n', jobs{1, 3}, r.elapsed);
    return
end
fprintf('%d jobs\n', size(jobs, 1));
if isempty(jobs), return, end
if isempty(gcp('nocreate'))
    c = parcluster('Processes');
    c.NumWorkers = max(c.NumWorkers, workers);
    parpool(c, workers);
end
t0 = tic;
F = parallel.FevalFuture.empty;
next = 1;
while next <= min(workers, size(jobs, 1)) && toc(t0) < hours * 3600
    F(end + 1) = parfeval(@stage2_direction, 0, jobs{next, :}, ntok, nd); %#ok<AGROW>
    next = next + 1;
end
while ~isempty(F)
    i = fetchNext(F);
    fprintf('%s  (%.2f h)\n', F(i).InputArguments{3}, toc(t0) / 3600);
    F(i) = [];
    if next <= size(jobs, 1) && toc(t0) < hours * 3600
        F(end + 1) = parfeval(@stage2_direction, 0, jobs{next, :}, ntok, nd); %#ok<AGROW>
        next = next + 1;
    end
end
fprintf('%d of %d jobs left\n', size(jobs, 1) - next + 1, size(jobs, 1));
end
