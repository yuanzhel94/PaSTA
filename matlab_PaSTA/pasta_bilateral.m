function pasta_fit = pasta_bilateral(x, y, hemi, coord, varargin)
%pasta_fit = pasta_bilateral(x, y, hemi, coord)
% Pasta evaluation considering bilateral symmetry of hemispheres
% Correlations are tested within each hemisphere and combined to derive a
% global result using a meta-analysis way of combination while accounting
% for symmetry dependence.
% 
% Additional input compared to pasta:
% hemi: same shape as x and y
%       bool vector with true for one hemisphere and false for the other
%       or 0s for one hemisphere and non-zero for the other (convert to bool internally)
% All other input arguments remain unchanged.

hemi = logical(hemi(:));
x0 = double(x(:));
y0 = double(y(:));
x1 = x0;
y1 = y0;
x0(~hemi) = NaN;
y0(~hemi) = NaN;
x1(hemi) = NaN;
y1(hemi) = NaN;

fit0 = pasta(x0, y0, coord, varargin{:});
fit1 = pasta(x1, y1, coord, varargin{:});
assert(fit0.nef > 3 && fit1.nef > 3, 'Insufficient dof in single hemisphere: Each hemisphere must have an effective sample size greater than 3');

z0 = atanh(fit0.rX);
z1 = atanh(fit1.rX);
w0 = fit0.nef - 3;
w1 = fit1.nef - 3;
z = (z0 * w0 + z1 * w1) / (w0 + w1);
k = 1;
zvar = (w0 + w1 + 2 * k * sqrt(w0 * w1)) / (w0 + w1)^2;

pasta_fit = struct();
pasta_fit.pef = erfc(abs(z) / sqrt(2 * zvar)); 
pasta_fit.rX = tanh(z); % meta-analysis effect size
pasta_fit.nef = 3 + 1 / zvar;
pasta_fit.run_status = true;
pasta_fit.pef_hemi = [fit0.pef, fit1.pef];
pasta_fit.fit_hemi = [fit0, fit1];

end
