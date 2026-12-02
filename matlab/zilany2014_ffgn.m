function y = zilany2014_ffgn(varargin)
%ZILANY2014_FFGN Fractional Gaussian noise of AMT 1.6 with the fixed noise (noiseType 0) cached by its arguments.
%   Shadows the AMT function of the same name, which must also be on the path. The fixed noise is the same for the
%   same arguments, so it is generated once per process; all other calls are passed through. The AMT function is
%   called through a renamed copy written to a temporary folder on first use.

persistent cache
if isempty(cache)
    cache = containers.Map();
    load_amt_ffgn();
end
if nargin >= 4 && varargin{4} == 0
    key = sprintf('%.17g,', varargin{:});
    if ~isKey(cache, key)
        cache(key) = zilany2014_ffgn_amt(varargin{:});
    end
    y = cache(key);
else
    y = zilany2014_ffgn_amt(varargin{:});
end
end


function load_amt_ffgn()
here = fileparts(mfilename('fullpath'));
dirs = strsplit(path, pathsep);
src = '';
for i = 1:numel(dirs)
    f = fullfile(dirs{i}, 'zilany2014_ffgn.m');
    if ~strcmp(fullfile(dirs{i}), fullfile(here)) && exist(f, 'file')
        src = f;
        break
    end
end
if isempty(src)
    error('zilany2014_ffgn:amt', 'zilany2014_ffgn of the AMT is not on the path.');
end
txt = regexprep(fileread(src), 'function\s+y\s*=\s*zilany2014_ffgn\s*\(', 'function y = zilany2014_ffgn_amt(', 'once');
out = tempname();
mkdir(out);
fid = fopen(fullfile(out, 'zilany2014_ffgn_amt.m'), 'w');
fwrite(fid, txt);
fclose(fid);
addpath(out);
end
