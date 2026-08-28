function [mode_fields, longitudinal_wavenumber, mode_index, ...
    transverse_wavenumber, effective_mode_width] = build_hard_boundary_modes( ...
    x, width, wavelength, effective_index, cladding_index, precision)
%BUILD_HARD_BOUNDARY_MODES Construct the reference-model hard-wall modes.
% The transverse fields use Dirichlet boundaries at x = -W/2 and x = W/2.
% Mode count and longitudinal propagation constants follow the supplied
% reference implementation:
%   We = W + lambda/pi/sqrt(n_eff^2-n_clad^2)
%   mode_num = floor(2*We*n_eff/lambda - 1)
%   retained mode indices = 1:(mode_num+1)
%   beta_m = sqrt((k0*n_eff)^2 - (m*pi/We)^2)

assert(isvector(x) && ~isempty(x), 'x must be a nonempty vector.');
assert(width > 0, 'The hard-boundary width must be positive.');
assert(wavelength > 0, 'The wavelength must be positive.');
assert(effective_index > 0, 'The effective index must be positive.');
assert(cladding_index >= 0 && cladding_index < effective_index, ...
    'The cladding index must be nonnegative and smaller than n_eff.');
assert(any(strcmpi(precision, {'single', 'double'})), ...
    'precision must be single or double.');

x = cast(x(:), precision);
num_x = numel(x);
in_plane_wavenumber = 2*pi * effective_index / wavelength;

% calculate_beta.m in the reference code fixes sigma to zero. Keep the
% apparently redundant refractive-index ratio so the implemented equation
% remains directly traceable to that source.
reference_sigma = 0;
effective_mode_width = width + (wavelength/pi) .* ...
    (cladding_index/effective_index).^(2*reference_sigma) .* ...
    (effective_index.^2 - cladding_index.^2).^(-0.5);
reference_mode_num = floor(effective_mode_width * 2 * ...
    effective_index / wavelength - 1);
maximum_mode_count = reference_mode_num + 1;
assert(maximum_mode_count >= 1, ...
    'The reference mode-count formula retained no modes.');
assert(maximum_mode_count <= num_x, ...
    ['The transverse grid has fewer degrees of freedom than the requested ' ...
    'reference-mode count. Increase cfg.num_x.']);

mode_index = 1:maximum_mode_count;
transverse_wavenumber = mode_index .* pi ./ effective_mode_width;

longitudinal_wavenumber = sqrt(in_plane_wavenumber.^2 - ...
    transverse_wavenumber.^2);
assert(isreal(longitudinal_wavenumber) && ...
    all(longitudinal_wavenumber >= 0), ...
    ['The reference mode-count formula selected a mode with a non-real ' ...
    'propagation constant.']);

% The reference calculate_mode_distribution.m uses a phase-cycled cosine.
% It is exactly equivalent to sin[m*pi*(x+W/2)/W], including its alternating
% signs. Notice that the field shape uses W, while beta above uses We; this
% intentionally preserves the reference implementation's convention.
sampled_transverse_wavenumber = cast(mode_index .* pi ./ width, precision);
mode_fields = cast(sqrt(2 / width), precision) .* sin( ...
    (x + cast(width/2, precision)) .* sampled_transverse_wavenumber);
dx = cast(width / (num_x + 1), precision);
discrete_norm = sqrt(sum(abs(mode_fields).^2, 1) .* dx);
mode_fields = mode_fields ./ discrete_norm;
end
