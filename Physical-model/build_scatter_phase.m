function [phase_profile, element_phase, phase_increment] = ...
    build_scatter_phase(x, cfg)
%BUILD_SCATTER_PHASE Build an unwrapped random-walk staircase phase profile.
% A Gaussian spatial response smooths the complete staircase, so consecutive
% same-direction steps naturally merge into a smooth monotonic trend.

num_elements = max(1, round(cfg.effective_width / cfg.scatter.period));
cell_width = cfg.effective_width / num_elements;
left_edge = -cfg.effective_width / 2;
right_edge = cfg.effective_width / 2;

validate_scatter_config(cfg.scatter, cell_width);

if ~cfg.scatter.enable
    phase_profile = zeros(size(x));
    element_phase = zeros(num_elements, 1);
    phase_increment = zeros(num_elements, 1);
    return;
end

element_phase = zeros(num_elements, 1);
phase_increment = zeros(num_elements, 1);
% Start the unwrapped random walk from the zero-phase left background. The
% first element is therefore the first bounded random increment from zero.
for element = 1:num_elements
    phase_increment(element) = (2 .* rand - 1) .* ...
        cfg.scatter.delta_phase_max;
    if element == 1
        element_phase(element) = phase_increment(element);
    else
        element_phase(element) = element_phase(element-1) + ...
            phase_increment(element);
    end
end

% The right background must remain optically identical to zero phase. Choose
% the 2*pi multiple nearest to the last plateau so the unwrapped edge change
% is no larger than pi.
right_background_phase = 2*pi .* round(element_phase(end) ./ (2*pi));

% First construct the exact piecewise-constant staircase. The rightmost edge
% is included explicitly so that numerical roundoff cannot leave a small gap.
phase_profile = zeros(size(x));
phase_profile(x > right_edge) = right_background_phase;
inside = x >= left_edge & x <= right_edge;
element_index = floor((x(inside) - left_edge) ./ cell_width) + 1;
element_index = min(element_index, num_elements);
phase_profile(inside) = element_phase(element_index);

% Smooth the entire unwrapped staircase rather than treating each boundary
% independently. Constant-value padding preserves the zero left background
% and nearest-2*pi right background at the simulation-window edges.
phase_profile = gaussian_smooth_unwrapped_phase(x, phase_profile, ...
    cfg.scatter.gaussian_smoothing_sigma, ...
    cfg.scatter.gaussian_truncation_sigma);
end

function validate_scatter_config(scatter, cell_width)
assert(islogical(scatter.enable) || ...
    (isnumeric(scatter.enable) && isscalar(scatter.enable)), ...
    'cfg.scatter.enable must be a scalar logical value.');
assert(isscalar(scatter.delta_phase_max) && ...
    scatter.delta_phase_max >= 0 && scatter.delta_phase_max <= pi, ...
    'cfg.scatter.delta_phase_max must lie in [0, pi].');
assert(isscalar(scatter.gaussian_smoothing_sigma) && ...
    scatter.gaussian_smoothing_sigma >= 0, ...
    'cfg.scatter.gaussian_smoothing_sigma must be nonnegative.');
assert(isscalar(scatter.gaussian_truncation_sigma) && ...
    scatter.gaussian_truncation_sigma >= 1, ...
    'cfg.scatter.gaussian_truncation_sigma must be at least one.');
if scatter.gaussian_smoothing_sigma > 0
    assert(scatter.gaussian_smoothing_sigma < cell_width, ...
        ['cfg.scatter.gaussian_smoothing_sigma must be smaller than one ' ...
        'scatter-element width.']);
end
end

function smoothed_phase = gaussian_smooth_unwrapped_phase( ...
        x, phase_profile, sigma, truncation_sigma)
if sigma == 0
    smoothed_phase = phase_profile;
    return;
end

x_row = x(:).';
phase_row = phase_profile(:).';
dx_values = diff(x_row);
dx = mean(dx_values);
assert(dx > 0 && max(abs(dx_values - dx)) <= ...
    max(1e-9 * dx, 32 * eps(max(abs(x_row)))), ...
    'The transverse grid must be increasing and uniformly spaced.');

half_kernel_samples = max(1, ceil(truncation_sigma .* sigma ./ dx));
kernel_x = (-half_kernel_samples:half_kernel_samples) .* dx;
kernel = exp(-0.5 .* (kernel_x ./ sigma).^2);
kernel = kernel ./ sum(kernel);

padded_phase = [repmat(phase_row(1), 1, half_kernel_samples), ...
    phase_row, repmat(phase_row(end), 1, half_kernel_samples)];
smoothed_row = conv(padded_phase, kernel, 'valid');

if iscolumn(phase_profile)
    smoothed_phase = smoothed_row.';
else
    smoothed_phase = smoothed_row;
end
end
